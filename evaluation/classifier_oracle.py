
import json
from pathlib import Path
from collections import Counter

from backend.app.logic.game_classifier import classify_game


correct = 0
total = 0
results = Counter()
errors = Counter()

for path in sorted(
    Path("evaluation/ground_truth").glob("*.json")
):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))

    if doc.get("split") != "dev":
        continue

    hands = doc["hands"]

    if not hands:
        continue

    clusters = {
        i: hand for i, hand in enumerate(hands)
    }

    expected = doc["game"]
    predicted = classify_game(clusters)

    match = expected == predicted

    total += 1
    correct += int(match)
    results[(expected, match)] += 1

    if not match:
        errors[(expected, predicted)] += 1

    status = "OK" if match else "MISS"

    print(
        f"{path.stem}: "
        f"{[len(h) for h in hands]} "
        f"-> {predicted} "
        f"(expected {expected}) [{status}]"
    )

print("\nOracle classification accuracy:")

if total:
    print(f"{correct}/{total} = {correct / total:.1%}")

print("\nAccuracy by game:")

for game in sorted({key[0] for key in results}):
    hits = results[(game, True)]
    misses = results[(game, False)]
    print(f"{game}: {hits}/{hits + misses}")

print("\nMisclassifications:")

for (expected, predicted), count in errors.items():
    print(f"{expected} -> {predicted}: {count}")
