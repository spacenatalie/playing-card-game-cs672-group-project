# Scoring for the card detection pipeline, against hand-labeled ground truth.
#
#   detection  precision / recall / F1 over card-label multisets
#   grouping   hand-count error, placement accuracy, exact-hand rate
#   game       exact match, plus a majority-class baseline
#
# A "clustering" is a list of lists of card labels:
#   [["AS", "10H"], ["7C", "9D", "5S"]]
# Truth and prediction have the same shape, so any grouping implementation
# can be scored by handing over its output in that form.

from collections import Counter

# Used when a metric has no defined value for the input.
UNDEFINED = None

# Every key score_image() returns, in CSV column order. This is the one place
# the metric set is written down: run_configs.py builds its CSV header from it
# and test_metrics.py checks score_image() matches it, so the three files
# cannot drift apart.
SCORE_FIELDS = [
    # detection
    "det_n_true",
    "det_n_pred",
    "det_true_positive",
    "det_false_positive",
    "det_false_negative",
    "det_precision",
    "det_recall",
    "det_f1",
    # grouping
    "n_true_hands",
    "n_pred_clusters",
    "hand_count_error",
    "grouping_accuracy",
    "exact_hand_rate",
    # game
    "true_game",
    "pred_game",
    "game_correct",
]


# --------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------

def flatten(clustering):
    # every card label in a clustering, duplicates kept
    labels = []
    for cluster in clustering:
        for label in cluster:
            labels.append(label)
    return labels


def multiset_overlap(left, right):
    # how many labels two collections share, counting duplicates
    left_counts = Counter(left)
    right_counts = Counter(right)

    shared = 0
    for label in left_counts:
        if label in right_counts:
            shared += min(left_counts[label], right_counts[label])
    return shared


def detection_scores(true_clustering, pred_clustering):
    # precision / recall / F1 over card labels, ignoring which hand they are in
    truth = flatten(true_clustering)
    pred = flatten(pred_clustering)

    true_positive = multiset_overlap(truth, pred)
    precision = true_positive / len(pred) if pred else UNDEFINED
    recall = true_positive / len(truth) if truth else UNDEFINED

    if precision is UNDEFINED or recall is UNDEFINED:
        f1 = UNDEFINED
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "det_n_true": len(truth),
        "det_n_pred": len(pred),
        "det_true_positive": true_positive,
        "det_false_positive": len(pred) - true_positive,
        "det_false_negative": len(truth) - true_positive,
        "det_precision": precision,
        "det_recall": recall,
        "det_f1": f1,
    }


# --------------------------------------------------------------------------
# grouping
# --------------------------------------------------------------------------

def match_clusters(true_clustering, pred_clustering):
    # pair each true hand with a predicted cluster, most shared cards first
    candidates = []
    for i, hand in enumerate(true_clustering):
        for j, cluster in enumerate(pred_clustering):
            overlap = multiset_overlap(hand, cluster)
            if overlap > 0:
                candidates.append((overlap, i, j))

    # biggest overlap first; ties fall back to the lower indices
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

    used_true = set()
    used_pred = set()
    pairs = []
    for overlap, i, j in candidates:
        if i in used_true or j in used_pred:
            continue
        used_true.add(i)
        used_pred.add(j)
        pairs.append((i, j, overlap))
    return pairs


def grouping_scores(true_clustering, pred_clustering):
    # how well the predicted clusters recover the true hands
    pairs = match_clusters(true_clustering, pred_clustering)
    n_true_cards = len(flatten(true_clustering))

    # cards that landed in the cluster matched to their own hand
    placed = 0
    for overlap in [p[2] for p in pairs]:
        placed += overlap

    # hands recovered exactly, no cards missing and none added
    exact = 0
    for i, j, overlap in pairs:
        if Counter(true_clustering[i]) == Counter(pred_clustering[j]):
            exact += 1

    if n_true_cards > 0:
        grouping_accuracy = placed / n_true_cards
    else:
        grouping_accuracy = UNDEFINED

    if true_clustering:
        exact_hand_rate = exact / len(true_clustering)
    else:
        exact_hand_rate = UNDEFINED

    return {
        "n_true_hands": len(true_clustering),
        "n_pred_clusters": len(pred_clustering),
        "hand_count_error": len(pred_clustering) - len(true_clustering),
        "grouping_accuracy": grouping_accuracy,
        "exact_hand_rate": exact_hand_rate,
    }


# --------------------------------------------------------------------------
# game classification
# --------------------------------------------------------------------------

def game_scores(true_game, pred_game):
    return {
        "true_game": true_game,
        "pred_game": pred_game,
        "game_correct": int(true_game == pred_game),
    }


def confusion_matrix(records):
    # {(true_game, pred_game): count}
    return Counter((r["true_game"], r["pred_game"]) for r in records)


def majority_baseline(records):
    # accuracy of always guessing the most common true game
    if not records:
        return UNDEFINED
    counts = Counter(r["true_game"] for r in records)
    most_common_count = counts.most_common(1)[0][1]
    return most_common_count / len(records)


# --------------------------------------------------------------------------
# whole-image scoring
# --------------------------------------------------------------------------

def score_image(true_clustering, true_game, pred_clustering, pred_game):
    # all three stages for one image, as one flat dict
    scores = {}
    scores.update(detection_scores(true_clustering, pred_clustering))
    scores.update(grouping_scores(true_clustering, pred_clustering))
    scores.update(game_scores(true_game, pred_game))
    return scores


def mean(values):
    # average, skipping undefined entries
    present = []
    for value in values:
        if value is not UNDEFINED:
            present.append(value)

    if not present:
        return UNDEFINED
    return sum(present) / len(present)


def aggregate(records, group_by=None):
    # average the per-image scores, optionally split by a field
    # group_by="deck_design" gives the per-deck numbers for the cross-deck result
    groups = {}
    if group_by is None:
        groups["all"] = records
    else:
        for record in records:
            key = record.get(group_by, "?")
            if key not in groups:
                groups[key] = []
            groups[key].append(record)

    summary = {}
    for key, group in groups.items():
        # detection is pooled rather than averaged per image, so a 48-card
        # photo is not outweighed by a 4-card one
        true_positive = 0
        n_pred = 0
        n_true = 0
        for record in group:
            true_positive += record["det_true_positive"]
            n_pred += record["det_n_pred"]
            n_true += record["det_n_true"]

        precision = true_positive / n_pred if n_pred else UNDEFINED
        recall = true_positive / n_true if n_true else UNDEFINED

        if precision is UNDEFINED or recall is UNDEFINED:
            f1 = UNDEFINED
        elif precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        hand_errors = []
        for record in group:
            hand_errors.append(abs(record["hand_count_error"]))

        summary[key] = {
            "n_images": len(group),
            "det_precision": precision,
            "det_recall": recall,
            "det_f1": f1,
            "grouping_accuracy": mean([r["grouping_accuracy"] for r in group]),
            "exact_hand_rate": mean([r["exact_hand_rate"] for r in group]),
            "mean_abs_hand_count_error": mean(hand_errors),
            "game_accuracy": mean([r["game_correct"] for r in group]),
            "game_majority_baseline": majority_baseline(group),
        }
    return summary


def format_cell(value, width=8, decimals=3):
    # one number in a table, or n/a when undefined
    if value is UNDEFINED:
        return "n/a".rjust(width)
    return f"{value:>{width}.{decimals}f}"


def format_summary(summary, title="summary"):
    # render aggregate() output as a table
    lines = []
    lines.append("")
    lines.append(title)
    lines.append(
        f"{'group':<18} {'imgs':>5} {'det P':>8} {'det R':>8} {'det F1':>8} "
        f"{'grp acc':>8} {'exact':>8} {'hand err':>9} {'game':>8} {'base':>8}"
    )
    lines.append("-" * 103)

    for key in sorted(summary):
        row = summary[key]
        lines.append(
            f"{str(key):<18} {row['n_images']:>5} "
            f"{format_cell(row['det_precision'])} "
            f"{format_cell(row['det_recall'])} "
            f"{format_cell(row['det_f1'])} "
            f"{format_cell(row['grouping_accuracy'])} "
            f"{format_cell(row['exact_hand_rate'])} "
            f"{format_cell(row['mean_abs_hand_count_error'], 9, 2)} "
            f"{format_cell(row['game_accuracy'])} "
            f"{format_cell(row['game_majority_baseline'])}"
        )
    return "\n".join(lines)
