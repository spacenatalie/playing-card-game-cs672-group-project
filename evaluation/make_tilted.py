# Generates rotated and perspective-warped copies of the labeled photos, so
# the pipeline can be measured against viewing angle.
#     ./.venv/bin/python -m evaluation.make_tilted
#     ./.venv/bin/python -m evaluation.make_tilted --split test
#
# Writes images to data/derived/ and labels to evaluation/ground_truth/.
# data/ is gitignored, so teammates re-run this rather than pulling the images.

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GT_DIR = ROOT / "evaluation" / "ground_truth"
OUT_DIR = ROOT / "data" / "derived"

# in-plane rotations, in degrees
ROTATIONS = [15, 30, 45]

# perspective warps: the fraction of the image width each top corner is
# pulled in by, which simulates the camera dropping from overhead toward the
# plane of the table. 0
PERSPECTIVES = [0.12, 0.25]

DERIVED_MARK = "angle_study"


def rotate(image, degrees):
    # rotate about the centre on a canvas grown to fit, so no card is cropped
    height, width = image.shape[:2]
    centre = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(centre, degrees, 1.0)

    radians = math.radians(degrees)
    cos = abs(math.cos(radians))
    sin = abs(math.sin(radians))
    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)

    matrix[0, 2] += new_width / 2 - centre[0]
    matrix[1, 2] += new_height / 2 - centre[1]

    return cv2.warpAffine(
        image, matrix, (new_width, new_height),
        flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0),
    )


def perspective(image, strength):
    height, width = image.shape[:2]
    inset = width * strength

    source = np.float32([
        [0, 0], [width, 0], [width, height], [0, height],
    ])
    target = np.float32([
        [inset, 0], [width - inset, 0], [width, height], [0, height],
    ])

    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(
        image, matrix, (width, height),
        flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0),
    )


def load_source_labels(split):
    docs = []
    for path in sorted(GT_DIR.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8-sig"))

        if split and doc.get("split") != split:
            continue
        if doc.get("notes", "").startswith(DERIVED_MARK):
            continue
        if not doc.get("hands"):
            continue

        image = ROOT / doc["image"]
        if not image.is_file():
            print(f"  skipping {doc['image']} (not on disk)")
            continue

        docs.append((image, doc))
    return docs


def write_variant(image, source_image, doc, suffix, angle_label):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stem = source_image.stem + "_" + suffix
    out_image = OUT_DIR / (stem + ".JPG")
    cv2.imwrite(str(out_image), image, [cv2.IMWRITE_JPEG_QUALITY, 95])

    variant = dict(doc)
    variant["image"] = out_image.relative_to(ROOT).as_posix()
    variant["angle"] = angle_label
    variant["notes"] = (
        f"{DERIVED_MARK}: {angle_label} of {source_image.name}. "
        "Synthetic warp, ground truth carried over unchanged."
    )

    out_label = GT_DIR / (stem + ".json")
    out_label.write_text(json.dumps(variant, indent=2) + "\n", encoding="utf-8")
    return stem


def main():
    parser = argparse.ArgumentParser(description="make an angle robustness set")
    parser.add_argument("--split", default="dev",
                        help="which split to derive from (default: dev)")
    args = parser.parse_args()

    sources = load_source_labels(args.split)
    if not sources:
        raise SystemExit(f"No labeled images on split {args.split!r}.")

    print(f"{len(sources)} source image(s) on split {args.split!r}")

    made = 0
    for source_image, doc in sources:
        image = cv2.imread(str(source_image))
        if image is None:
            print(f"  could not read {source_image}, skipping")
            continue

        for degrees in ROTATIONS:
            name = write_variant(
                rotate(image, degrees), source_image, doc,
                "rot%02d" % degrees, "rot_%02d" % degrees,
            )
            made += 1
            print(f"  {name}")

        for strength in PERSPECTIVES:
            percent = int(strength * 100)
            name = write_variant(
                perspective(image, strength), source_image, doc,
                "persp%02d" % percent, "persp_%02d" % percent,
            )
            made += 1
            print(f"  {name}")

    print(f"\nWrote {made} variants to {OUT_DIR}")
    print("\nMeasure them with:")
    print(f"  ./.venv/bin/python -m evaluation.run_configs \\")
    print(f"    --configs big_tiles hierarchical_average_f250 \\")
    print(f"    --split {args.split} --group-by angle")


if __name__ == "__main__":
    main()
