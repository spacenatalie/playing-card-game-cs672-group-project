# Checks the ground-truth label files before they reach the metrics

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT_DIR = Path(__file__).resolve().parent / "ground_truth"

RANKS = {"A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"}
SUITS = {"C", "D", "H", "S"}

# must match the strings classify_game() returns
GAMES = {"Blackjack", "EZ Baccarat", "Pai Gow Poker", "Unknown"}

# dev is what parameters are tuned on; test is held out
SPLITS = {"dev", "test"}

# every field a label file must have
REQUIRED = [
    "image",
    "game",
    "split",
    "deck_design",
    "lighting",
    "angle",
    "occlusion",
    "hands",
]
MUST_FILL_IN = ["deck_design"]


def valid_card(label):
    # same format the model emits and card.py parses: rank then suit, upper
    if not isinstance(label, str):
        return False
    if label == "JOKER":
        return True
    if label != label.upper():
        return False
    if label.startswith("10"):
        return label[2:] in SUITS
    if len(label) != 2:
        return False
    return label[0] in RANKS and label[1] in SUITS


def count_labels(hands):
    # how many times each card label appears across all hands
    counts = {}
    for hand in hands:
        for label in hand:
            if label not in counts:
                counts[label] = 0
            counts[label] += 1
    return counts


def check_fields(doc):
    # missing fields, bad game string, bad split, missing image
    errors = []

    for field in REQUIRED:
        if field not in doc:
            errors.append(f"missing field: {field}")
    if errors:
        return errors

    if doc["game"] not in GAMES:
        errors.append(f"game {doc['game']!r} is not one of {sorted(GAMES)}")

    if doc["split"] not in SPLITS:
        errors.append(f"split {doc['split']!r} is not one of {sorted(SPLITS)}")

    image = ROOT / doc["image"]
    if not image.is_file():
        errors.append(f"image not on disk: {doc['image']}")

    return errors


def check_hands(hands):
    # hands must be a list of lists of valid card labels
    errors = []
    warnings = []

    if not isinstance(hands, list):
        return ["hands must be a list of lists"], warnings

    for index, hand in enumerate(hands):
        if not isinstance(hand, list):
            errors.append(f"hand {index} is not a list")
            continue
        if not hand:
            warnings.append(f"hand {index} is empty")
        for label in hand:
            if not valid_card(label):
                errors.append(f"hand {index}: bad card label {label!r}")

   
    repeated = []
    counts = count_labels(hands)
    for label in sorted(counts):
        if counts[label] > 1:
            repeated.append(f"{label}x{counts[label]}")
    if repeated:
        warnings.append(
            "repeated cards (fine if multiple decks): " + ", ".join(repeated)
        )

    return errors, warnings


def check_file(path):
    # returns (errors, warnings, labeled) for one label file
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"invalid JSON: {exc}"], [], False

    errors = check_fields(doc)
    if errors:
        return errors, [], False

    warnings = []

    todo = []
    for field in MUST_FILL_IN:
        if doc[field] == "TODO":
            todo.append(field)
    if todo:
        warnings.append("still TODO: " + ", ".join(todo))

    hands = doc["hands"]
    hand_errors, hand_warnings = check_hands(hands)
    errors.extend(hand_errors)
    warnings.extend(hand_warnings)

    if not hands:
        warnings.append("hands is empty - not labeled yet")

    labeled = not todo and bool(hands) and not errors
    return errors, warnings, labeled


def main():
    files = sorted(GT_DIR.glob("*.json"))
    if not files:
        print(f"No label files found in {GT_DIR}")
        return 1

    total_errors = 0
    labeled_count = 0

    for path in files:
        errors, warnings, labeled = check_file(path)
        total_errors += len(errors)
        if labeled:
            labeled_count += 1

        if not errors and not warnings:
            print(f"OK    {path.name}")
            continue

        if errors:
            status = "ERROR"
        else:
            status = "todo"
        print(f"{status:5} {path.name}")

        for message in errors:
            print(f"        error:   {message}")
        for message in warnings:
            print(f"        warning: {message}")

    print(f"\n{labeled_count}/{len(files)} labeled, {total_errors} error(s).")

    if total_errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
