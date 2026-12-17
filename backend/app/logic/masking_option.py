#This file explores a possible method of card hand bouning box masking.
#The idea is to create a mask for the image in order to isolate the cards from 
# the background. This is done by creating a mask that is the same size as the 
# image, and then drawing the bounding boxes of the cards onto the mask.
# The mask can then be used to isolate the cards from the background. The output is
# the image after the mask is applied, and an image of the bounding boxes.

#Ultimately, this method was no used in the final implementation of the system due
# to its lack of generalizability over different background and lighting conditions.
# However, it is still a useful tool for exploring the problem space and understanding
# the challenges involved in card detection and classification.


import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from dotenv import load_dotenv
from inference import get_model
from .game_classifier import classify_game
from backend.app.logic.adaptive_clustering import cluster_cards_hierarchical

from .card import read_card

# Image preprocessing settings
MAX_IMAGE_DIMENSION = 1280

# Tile settings. The tile must be larger than a card: at 200x160 most tiles
# held only a fragment of a card, which the model then had to identify.
# Measured on the labeled dev set: 480x384 raised detection F1 from 0.910 to
# 0.941 while cutting 77 tiles per image to 12.
TILE_WIDTH = 480
TILE_HEIGHT = 384
TILE_OVERLAP = 0.20

# One pass per tile. Scales 2.0 and 3.0 cropped the same region and only
# enlarged it before the model's own resize, so they produced no change in
# the final detections on any of the nine labeled photos. Dropping them took
# the pipeline from 232 model calls per image to 13, and 1.16s to 0.08s.
SCALES = (1.0,)

# Images larger than this (on their longest side) are downscaled before
# tiling so the tile parameters stay consistent across all image sizes.
MAX_INFERENCE_DIM = 1280

IMAGE_CANDIDATES = (
    "data/raw/Pai-Gow-Poker/IMG_0224.JPG",
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

def resolve_image():
    """Find the input image from the command line or default filenames."""
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if not path.is_file():
            raise SystemExit(f"Image not found: {path}")
        return path

    for name in IMAGE_CANDIDATES:
        path = PROJECT_ROOT / name
        if path.is_file():
            return path

    raise SystemExit("No input image found.")


def standardize_image(image):
    """
    Resize large images to a consistent maximum dimension.

    Preserve the original aspect ratio and avoid enlarging
    smaller images. The original image file is not modified.
    """
    height, width = image.shape[:2]

    scale = min(
        1.0,
        MAX_IMAGE_DIMENSION / max(width, height),
    )

    if scale == 1.0:
        return image

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def segment_cards(image):
    """
    Separate white playing cards from the green table.
    Returns a binary mask of potential card regions.
    """

    # Convert image to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Extract saturation and brightness
    saturation = hsv[:, :, 1]
    brightness = hsv[:, :, 2]

    # White cards generally have low saturation and high brightness
    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 220]),
        np.array([180, 65, 255])
    )

    # Remove small isolated noise
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    return mask


def detect_card_regions(card_mask):
    """
    Find connected white regions that may represent
    physical playing cards.
    """

    contours, _ = cv2.findContours(
        card_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    regions = []

    for contour in contours:

        area = cv2.contourArea(contour)

        # Ignore tiny white regions
        if area < 500:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        regions.append({
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "area": area
        })

    return regions


def assign_detections_to_regions(predictions, regions):
    """
    Associate each rank/suit detection with a physical card region
    based on whether its center falls inside the region.
    """

    for region in regions:
        region["predictions"] = []

    for p in predictions:

        for region in regions:

            x = region["x"]
            y = region["y"]
            w = region["width"]
            h = region["height"]

            if (x <= p.x <= x + w and
                y <= p.y <= y + h):

                region["predictions"].append(p)
                break

    return regions


def visualize_card_regions(image, regions):
    """
    Draw bounding boxes around detected physical regions.
    """

    output = image.copy()

    for i, region in enumerate(regions):

        x = region["x"]
        y = region["y"]
        w = region["width"]
        h = region["height"]

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        cv2.putText(
            output,
            str(i + 1),
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    return output


def main():
    """Load the image, detect cards, and save the results."""
    image_path = resolve_image()
    image = cv2.imread(str(image_path))

    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")

    # Record the original dimensions before preprocessing.
    original_height, original_width = image.shape[:2]

    # Standardize large images before running inference.
    image = standardize_image(image)

    height, width = image.shape[:2]

    print(f"Image: {image_path}")
    print(f"Original resolution: {original_width}x{original_height}")
    print(f"Processing resolution: {width}x{height}")
    print(f"Tile size: {TILE_WIDTH}x{TILE_HEIGHT}")

    # Segment potential card surfaces
    card_mask = segment_cards(image)

    regions = detect_card_regions(card_mask)

    print("\nPhysical card regions found:", len(regions))

    for i, region in enumerate(regions):
        print(f"Region {i + 1}: {region}")

    region_image = visualize_card_regions(image, regions)

    cv2.imwrite("card_regions2.jpg", region_image)

    print("Saved card_regions2.jpg")

    # Save segmentation result
    cv2.imwrite("card_mask2.jpg", card_mask)

    print("Saved card segmentation to card_mask2.jpg")

if __name__ == "__main__":
    main()
