# Tests for evaluation/metrics.py.
#
# Pure standard library, so this runs without the venv:
#     python3 evaluation/test_metrics.py
#
# A scoring bug is invisible: it produces plausible numbers that are simply
# wrong, and you only notice when a result makes no sense.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics as m

FAILURES = []


def check(name, got, want):
    if want is None:
        ok = got is None
    else:
        ok = got is not None and abs(got - want) <= 1e-9
    if not ok:
        FAILURES.append(f"{name}: got {got!r}, want {want!r}")


def check_equal(name, got, want):
    if got != want:
        FAILURES.append(f"{name}: got {got!r}, want {want!r}")


# -------------------------------------------------------------------------
# detection
# -------------------------------------------------------------------------

perfect = [["AS", "10H"], ["7C", "9D", "5S"]]

scores = m.detection_scores(perfect, perfect)
check("perfect precision", scores["det_precision"], 1.0)
check("perfect recall", scores["det_recall"], 1.0)
check("perfect f1", scores["det_f1"], 1.0)

# placement must not affect detection: same cards, different hands
shuffled = [["AS", "7C"], ["10H", "9D", "5S"]]
check("detection ignores placement",
      m.detection_scores(perfect, shuffled)["det_f1"], 1.0)

# one miss out of five
scores = m.detection_scores(perfect, [["AS", "10H"], ["7C", "9D"]])
check("one miss recall", scores["det_recall"], 4 / 5)
check("one miss precision", scores["det_precision"], 1.0)

# one hallucinated extra
scores = m.detection_scores(perfect, [["AS", "10H", "KD"], ["7C", "9D", "5S"]])
check("extra precision", scores["det_precision"], 5 / 6)
check("extra recall", scores["det_recall"], 1.0)

# predicting AS twice when the table holds one is a false positive
scores = m.detection_scores([["AS"]], [["AS", "AS"]])
check_equal("dup false positive", scores["det_false_positive"], 1)
check("dup precision", scores["det_precision"], 0.5)

# a genuine two-deck pair must be scorable
check("two real duplicates",
      m.detection_scores([["AS", "AS"]], [["AS", "AS"]])["det_f1"], 1.0)

# collapsing a real duplicate is a miss, not a pass. this is the failure mode
# bug B1 (dedupe eps = avg_size * 8.0) is suspected of causing
check("collapsed duplicate is a miss",
      m.detection_scores([["AS", "AS"]], [["AS"]])["det_recall"], 0.5)

# empty prediction: undefined precision, not a silent zero
scores = m.detection_scores(perfect, [])
check("empty pred precision", scores["det_precision"], None)
check("empty pred recall", scores["det_recall"], 0.0)


# -------------------------------------------------------------------------
# grouping
# -------------------------------------------------------------------------

scores = m.grouping_scores(perfect, perfect)
check("perfect grouping accuracy", scores["grouping_accuracy"], 1.0)
check("perfect exact rate", scores["exact_hand_rate"], 1.0)
check_equal("perfect hand count error", scores["hand_count_error"], 0)

# over-fragmentation: every card its own cluster. this is what the pipeline
# does to the Baccarat photos at eps=0.112
singletons = [[label] for label in m.flatten(perfect)]
scores = m.grouping_scores(perfect, singletons)
check_equal("fragmented hand count error", scores["hand_count_error"], 3)
check("fragmented exact rate", scores["exact_hand_rate"], 0.0)

# under-clustering: everything in one pile. this is what eps_025 does
scores = m.grouping_scores(perfect, [m.flatten(perfect)])
check_equal("merged hand count error", scores["hand_count_error"], -1)
check("merged accuracy", scores["grouping_accuracy"], 3 / 5)

# same partition, hands listed in another order
scores = m.grouping_scores(perfect, [["7C", "9D", "5S"], ["AS", "10H"]])
check("accuracy invariant to order", scores["grouping_accuracy"], 1.0)
check("exact rate invariant to order", scores["exact_hand_rate"], 1.0)

# one card in the wrong hand
scores = m.grouping_scores(perfect, [["AS", "10H", "7C"], ["9D", "5S"]])
check("one misplaced card", scores["grouping_accuracy"], 4 / 5)
check("one misplaced exact rate", scores["exact_hand_rate"], 0.0)

# a hand matched exactly alongside a broken one still counts
scores = m.grouping_scores(
    [["AS", "10H"], ["7C", "9D", "5S"]],
    [["AS", "10H"], ["7C", "9D"], ["5S"]],
)
check("partial exact rate", scores["exact_hand_rate"], 0.5)

# degenerate inputs must not raise
check("no clusters accuracy",
      m.grouping_scores(perfect, [])["grouping_accuracy"], 0.0)
check("single card", m.grouping_scores([["AS"]], [["AS"]])["grouping_accuracy"], 1.0)


# -------------------------------------------------------------------------
# game classification
# -------------------------------------------------------------------------

records = [
    {"true_game": "Blackjack", "pred_game": "Blackjack"},
    {"true_game": "Blackjack", "pred_game": "Unknown"},
    {"true_game": "Blackjack", "pred_game": "Unknown"},
    {"true_game": "EZ Baccarat", "pred_game": "Unknown"},
    {"true_game": "EZ Baccarat", "pred_game": "Unknown"},
    {"true_game": "EZ Baccarat", "pred_game": "Unknown"},
    {"true_game": "Pai Gow Poker", "pred_game": "Pai Gow Poker"},
    {"true_game": "Pai Gow Poker", "pred_game": "Pai Gow Poker"},
    {"true_game": "Pai Gow Poker", "pred_game": "Blackjack"},
]
check("majority baseline", m.majority_baseline(records), 1 / 3)
check_equal("confusion cell",
            m.confusion_matrix(records)[("EZ Baccarat", "Unknown")], 3)
check("empty baseline", m.majority_baseline([]), None)


# -------------------------------------------------------------------------
# aggregation
# -------------------------------------------------------------------------

# detection is pooled by card count, so a big photo is not outweighed by a
# small one
scored = [
    dict(m.score_image(perfect, "Blackjack", perfect, "Blackjack"),
         image="a", deck_design="deck_one"),
    dict(m.score_image(perfect, "Blackjack", [["AS"], ["7C"]], "Unknown"),
         image="b", deck_design="deck_two"),
]
summary = m.aggregate(scored)
check("aggregate recall", summary["all"]["det_recall"], 7 / 10)
check_equal("aggregate n", summary["all"]["n_images"], 2)

by_deck = m.aggregate(scored, group_by="deck_design")
check("per-deck split", by_deck["deck_one"]["det_f1"], 1.0)
check_equal("per-deck count", by_deck["deck_two"]["n_images"], 1)

# rendering must not raise on undefined cells
m.format_summary(m.aggregate([dict(m.score_image([], "x", [], "x"), image="e")]))


# -------------------------------------------------------------------------
# metric set
# -------------------------------------------------------------------------

# SCORE_FIELDS is what run_configs.py builds its CSV header from, so it has to
# match score_image() exactly or columns silently go missing
returned = sorted(m.score_image(perfect, "Blackjack", perfect, "Blackjack"))
check_equal("SCORE_FIELDS matches score_image", returned, sorted(m.SCORE_FIELDS))


# -------------------------------------------------------------------------

if FAILURES:
    print(f"{len(FAILURES)} failure(s):")
    for failure in FAILURES:
        print("  -", failure)
    sys.exit(1)
print("all metrics tests passed")
