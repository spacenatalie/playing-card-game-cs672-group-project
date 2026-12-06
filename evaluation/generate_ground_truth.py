
import json
import os
from pathlib import Path

import cv2

from evaluation.run_configs import (
    CountingModel,
    run_once,
    apply_config,
    CONFIGS,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
GT_DIR = ROOT / "evaluation" / "ground_truth"
DRAFT_DIR = ROOT / "evaluation" / "ground_truth_drafts"

GAME_NAMES = {
    "Blackjack": "Blackjack",
    "Baccarat": "EZ Baccarat",
    "EZ-Baccarat": "EZ Baccarat",
    "Pai-Gow-Poker": "Pai Gow Poker",
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def find_unlabeled_images():
    images = []

    for path in sorted(RAW_DIR.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        if "_result" in path.stem.lower():
            continue

        if path.parent.name not in GAME_NAMES:
            continue

        if (GT_DIR / f"{path.stem}.json").exists():
            continue

        images.append(path)

    return images


def get_split(path):
    # Reserve five new images per game for testing.
    test_images = {
        "IMG_0238",
        "IMG_0240",
        "IMG_0242",
        "IMG_0244",
        "IMG_0246",
        "IMG_0248",
        "IMG_0250",
        "IMG_0252",
        "IMG_0254",
        "IMG_0256",
    }

    return "test" if path.stem in test_images else "dev"


def main():
    DRAFT_DIR.mkdir(parents=True, exist_ok=True)

    images = find_unlabeled_images()

    print(f"Found {len(images)} unlabeled images.")

    if not images:
        return

    print("Importing detection pipeline...")

    from backend.app.logic import detect_cards as pipeline

    print("Loading model...")

    model = CountingModel(
        pipeline.get_model(
            model_id=pipeline.MODEL_ID,
            api_key=os.environ["ROBOFLOW_API_KEY"],
        )
    )

    generated = 0

    with apply_config(pipeline, CONFIGS["big_tiles"]):
        for index, path in enumerate(images, start=1):

            output_path = DRAFT_DIR / f"{path.stem}.json"

            if output_path.exists():
                print(f"Skipping existing draft: {path.name}")
                continue

            print(f"[{index}/{len(images)}] {path.name}")

            image = cv2.imread(str(path))

            if image is None:
                print("  ERROR: Could not read image.")
                continue

            split = get_split(path)

            # Pre-label development images only.
            # Test images should be labeled independently.
            if split == "dev":
                result = run_once(pipeline, model, image)
                hands = result["pred_clusters"]
            else:
                hands = []

            doc = {
                "image": path.relative_to(ROOT).as_posix(),
                "game": GAME_NAMES[path.parent.name],
                "split": split,
                "deck_design": "TODO",
                "lighting": "TODO",
                "angle": "TODO",
                "occlusion": "TODO",
                "hands": hands,
                "notes": "UNVERIFIED - manually review before evaluation",
            }

            output_path.write_text(
                json.dumps(doc, indent=2) + "\n",
                encoding="utf-8",
            )

            generated += 1

            print(f"  Split: {split}")
            print(f"  Game: {doc['game']}")
            print(f"  Hands: {len(hands)}")
            print(f"  Cards: {sum(len(h) for h in hands)}")

    print(f"\nGenerated {generated} draft files.")
    print(f"Output directory: {DRAFT_DIR}")


if __name__ == "__main__":
    main()
