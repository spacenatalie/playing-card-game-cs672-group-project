# Runs the pipeline over the labeled photos under different parameter
# settings, scores each run against ground truth, and writes one CSV row per
# run. Answers both questions a change raises: is it faster, is it worse?
#
# Does not modify detect_cards.py. Settings are applied before each run and
# put back afterwards.
#
#     ./.venv/bin/python -m evaluation.run_configs --list
#     ./.venv/bin/python -m evaluation.run_configs --all --repeats 3
#     ./.venv/bin/python -m evaluation.run_configs --group-by deck_design
#
# Writes evaluation/output/timings.csv

import argparse
import contextlib
import csv
import io
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

from . import metrics

from backend.app.logic.adaptive_clustering import (
    cluster_cards_adaptive,
    cluster_cards_hierarchical,
)

ROOT = Path(__file__).resolve().parents[1]
GT_DIR = Path(__file__).resolve().parent / "ground_truth"
OUT_DIR = Path(__file__).resolve().parent / "output"


# --------------------------------------------------------------------------
# configurations
# --------------------------------------------------------------------------
#
# Each config changes ONE thing from SINGLE_SCALE, so a result traces back to
# a single setting.
#
# UPPERCASE keys are real constants in detect_cards.py, set directly.
# lowercase keys are invented here, for values hardcoded inside functions.
# apply_config swaps the whole function instead:
#     dbscan_eps      clustering distance (eps=0.112 in cluster_cards)
#     dedupe_factor   duplicate distance (avg_size * 8.0 in deduplicate)
#     nms_per_class   compare boxes within a label only, not across labels
#     grouping        "dbscan", or "hands" for hands.py's grouping
#     gap_factor      hands.py's gap setting

# the shipped defaults
BASELINE = {
    "SCALES": (1.0, 2.0, 3.0),
    "TILE_WIDTH": 200,
    "TILE_HEIGHT": 160,
    "TILE_OVERLAP": 0.30,
    "CONFIDENCE_THRESHOLD": 0.1,
    "OVERLAP_LIMIT": 0.25,
}

# scales 2 and 3 only enlarge the same crop: 232 -> 78 calls, same detections
SINGLE_SCALE = dict(BASELINE, SCALES=(1.0,))

CONFIGS = {
    "baseline": BASELINE,
    "single_scale": SINGLE_SCALE,

    # bigger scan window. tiles were smaller than a card, so many held only
    # fragments. best detection F1 of the sweep, at 13 calls
    "big_tiles": dict(
        SINGLE_SCALE, TILE_WIDTH=480, TILE_HEIGHT=384, TILE_OVERLAP=0.20
    ),

    # lowest confidence a detection needs to be kept. shipped value is 0.1
    "conf_020": dict(SINGLE_SCALE, CONFIDENCE_THRESHOLD=0.20),
    "conf_030": dict(SINGLE_SCALE, CONFIDENCE_THRESHOLD=0.30),
    "conf_045": dict(SINGLE_SCALE, CONFIDENCE_THRESHOLD=0.45),

    # lower = less aggressive duplicate removal. costs precision but recovers
    # cards, so the shipped 8.0 is doing both jobs. unresolved
    "dedupe_05": dict(SINGLE_SCALE, dedupe_factor=0.5),
    "dedupe_10": dict(SINGLE_SCALE, dedupe_factor=1.0),
    "dedupe_20": dict(SINGLE_SCALE, dedupe_factor=2.0),

    # overlapping-box cleanup. per-class was worse, so comparing across
    # labels is catching one card read as two different cards
    "nms_045": dict(SINGLE_SCALE, OVERLAP_LIMIT=0.45),
    "nms_perclass": dict(SINGLE_SCALE, nms_per_class=True),
    "nms_perclass_045": dict(SINGLE_SCALE, nms_per_class=True, OVERLAP_LIMIT=0.45),

    # hands.py grouping instead of DBSCAN. much worse: 35 clusters for 14 hands
    "grouping_hands": dict(SINGLE_SCALE, grouping="hands"),
}

# clustering distance. bigger merges more. raising it improves game accuracy
# while making grouping worse, so read grouping accuracy, not game accuracy
for _eps in (0.15, 0.20, 0.25, 0.30, 0.40):
    _name = "eps_" + f"{_eps:.2f}".replace(".", "")
    CONFIGS[_name] = dict(SINGLE_SCALE, dbscan_eps=_eps)

# Expanded DBSCAN sweep using optimized detection settings.
for _eps in (
    0.08, 0.10, 0.112, 0.13, 0.15,
    0.18, 0.20, 0.25, 0.30, 0.35, 0.40
):
    _name = f"big_eps_{round(_eps * 1000):03d}"
    CONFIGS[_name] = dict(
        CONFIGS["big_tiles"],
        dbscan_eps=_eps
    )

# Adaptive clustering experiments.
for _factor in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
    for _quantile in (0.5, 0.75):
        _name = (
            f"adaptive_f{round(_factor * 100):03d}"
            f"_q{round(_quantile * 100):02d}"
        )

        CONFIGS[_name] = dict(
            CONFIGS["big_tiles"],
            grouping="adaptive",
            adaptive_factor=_factor,
            adaptive_quantile=_quantile,
        )


# Hierarchical clustering experiments.
for _factor in (1.5, 2.0, 2.5, 3.0, 4.0):
    for _linkage in ("complete", "average"):
        _name = (
            f"hierarchical_{_linkage}"
            f"_f{round(_factor * 100):03d}"
        )

        CONFIGS[_name] = dict(
            CONFIGS["big_tiles"],
            grouping="hierarchical",
            adaptive_factor=_factor,
            adaptive_quantile=0.75,
            hierarchical_linkage=_linkage,
        )




# what each run records, before the metric columns
RUN_FIELDS = [
    "config",
    "image",
    "repeat",
    "split",
    "deck_design",
    "angle",
    "lighting",
    "occlusion",
    "elapsed_s",
    "infer_calls",
    "raw",
    "after_nms",
    "after_dedup",
    "unreadable_labels",
]

# metrics.SCORE_FIELDS holds the metric columns, so they cannot drift
FIELDS = RUN_FIELDS + metrics.SCORE_FIELDS


# --------------------------------------------------------------------------
# ground truth
# --------------------------------------------------------------------------

def load_ground_truth(split="dev"):
    # the labeled images on one split
    items = []
    for path in sorted(GT_DIR.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))

        if doc.get("split") != split:
            continue

        image = ROOT / doc["image"]
        if not image.is_file():
            print(f"  skipping {doc['image']} (not on disk)")
            continue

        if not doc.get("hands"):
            print(f"  skipping {doc['image']} (not labeled)")
            continue

        items.append({
            "path": image,
            "hands": doc["hands"],
            "game": doc["game"],
            "deck_design": doc.get("deck_design", "?"),
            "split": doc.get("split", "?"),
            # carried so --group-by can break results down by condition
            "angle": doc.get("angle", "?"),
            "lighting": doc.get("lighting", "?"),
            "occlusion": doc.get("occlusion", "?"),
        })
    return items


# --------------------------------------------------------------------------
# instrumentation
# --------------------------------------------------------------------------

class CountingModel:
    # counts infer() calls. unlike wall-clock time, the call count does not
    # depend on the machine

    def __init__(self, model):
        self._model = model
        self.calls = 0

    def infer(self, *args, **kwargs):
        self.calls += 1
        return self._model.infer(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._model, name)


def make_cluster_cards_eps(eps):
    # cluster_cards with a different eps
    def cluster_cards(predictions, image_width, image_height):
        if not predictions:
            return []

        points = []
        for prediction in predictions:
            points.append([
                prediction.x / image_width,
                prediction.y / image_height,
            ])

        labels = DBSCAN(eps=eps, min_samples=1).fit_predict(np.array(points))
        return labels.tolist()

    return cluster_cards


def make_cluster_cards_hands(pipeline, gap_factor=1.0):
    # grouping via hands.py, returned as cluster ids
    from backend.app.logic import hands as hands_module

    def cluster_cards(predictions, image_width, image_height):
        if not predictions:
            return []

        cards = []
        position_of_card = {}
        for position, prediction in enumerate(predictions):
            try:
                card = pipeline.read_card(prediction)
            except (SystemExit, ValueError):
                # no Card to group, so fall back to singletons
                return list(range(len(predictions)))
            cards.append(card)
            position_of_card[id(card)] = position

        piles = hands_module.cluster_cards(cards, gap_factor)

        labels = [0] * len(predictions)
        for cluster_id, pile in enumerate(piles):
            for card in pile:
                labels[position_of_card[id(card)]] = cluster_id
        return labels

    return cluster_cards


def make_deduplicate(factor):
    # deduplicate with a different distance factor
    def deduplicate(predictions):
        if not predictions:
            return []

        total_size = 0
        for prediction in predictions:
            total_size += max(prediction.width, prediction.height)
        eps = (total_size / len(predictions)) * factor

        by_label = {}
        for prediction in predictions:
            label = prediction.class_name.upper()
            if label not in by_label:
                by_label[label] = []
            by_label[label].append(prediction)

        kept = []
        for group in by_label.values():
            ordered = sorted(group, key=lambda p: (p.y, -p.confidence))
            label_kept = []
            for prediction in ordered:
                too_close = False
                for other in label_kept:
                    distance = math.hypot(
                        prediction.x - other.x, prediction.y - other.y
                    )
                    if distance < eps:
                        too_close = True
                        break
                if not too_close:
                    label_kept.append(prediction)
            kept.extend(label_kept)
        return kept

    return deduplicate


def make_clean_boxes_per_class(pipeline):
    # NMS within each label only. reads OVERLAP_LIMIT at call time so it
    # picks up the active config
    def clean_boxes(predictions):
        limit = pipeline.OVERLAP_LIMIT

        by_label = {}
        for prediction in predictions:
            label = prediction.class_name.upper()
            if label not in by_label:
                by_label[label] = []
            by_label[label].append(prediction)

        kept = []
        for group in by_label.values():
            ordered = sorted(group, key=lambda p: p.confidence, reverse=True)
            label_kept = []
            for prediction in ordered:
                overlaps = False
                for other in label_kept:
                    if pipeline.intersection_over_union(prediction, other) >= limit:
                        overlaps = True
                        break
                if not overlaps:
                    label_kept.append(prediction)
            kept.extend(label_kept)
        return kept

    return clean_boxes



# Applies the settings, then puts everything back,
# even if a run raises partway through.
@contextlib.contextmanager
def apply_config(pipeline, settings):
    settings = dict(settings)
    dbscan_eps = settings.pop("dbscan_eps", None)
    dedupe_factor = settings.pop("dedupe_factor", None)
    nms_per_class = settings.pop("nms_per_class", False)
    grouping = settings.pop("grouping", "dbscan")
    gap_factor = settings.pop("gap_factor", 1.0)
    adaptive_factor = settings.pop("adaptive_factor", 1.5)
    adaptive_quantile = settings.pop("adaptive_quantile", 0.5)
    hierarchical_linkage = settings.pop(
        "hierarchical_linkage", "complete"
    )

    # Save original constants.
    saved_constants = {}
    for name in settings:
        saved_constants[name] = getattr(pipeline, name)

    # Save original functions.
    saved_functions = {
        "cluster_cards": pipeline.cluster_cards,
        "deduplicate": pipeline.deduplicate,
        "clean_boxes": pipeline.clean_boxes,
    }

    try:
        for name, value in settings.items():
            setattr(pipeline, name, value)

        if grouping == "adaptive":
            def adaptive_wrapper(
                predictions, image_width, image_height
            ):
                return cluster_cards_adaptive(
                    predictions,
                    image_width,
                    image_height,
                    factor=adaptive_factor,
                    quantile=adaptive_quantile,
                )

            pipeline.cluster_cards = adaptive_wrapper

        elif grouping == "hierarchical":
            def hierarchical_wrapper(
                predictions, image_width, image_height
            ):
                return cluster_cards_hierarchical(
                    predictions,
                    image_width,
                    image_height,
                    factor=adaptive_factor,
                    quantile=adaptive_quantile,
                    linkage=hierarchical_linkage,
                )

            pipeline.cluster_cards = hierarchical_wrapper

        elif grouping == "hands":
            pipeline.cluster_cards = make_cluster_cards_hands(
                pipeline, gap_factor
            )

        elif dbscan_eps is not None:
            pipeline.cluster_cards = make_cluster_cards_eps(
                dbscan_eps
            )

        if dedupe_factor is not None:
            pipeline.deduplicate = make_deduplicate(
                dedupe_factor
            )

        if nms_per_class:
            pipeline.clean_boxes = make_clean_boxes_per_class(
                pipeline
            )

        yield

    finally:
        for name, value in saved_constants.items():
            setattr(pipeline, name, value)

        for name, function in saved_functions.items():
            setattr(pipeline, name, function)


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------

def run_once(pipeline, model, image_bgr):
    # one pipeline run on a decoded image. same stage order as
    # analysis.analyze_image(), which is a separate copy -- keep them in step
    model.calls = 0
    started = time.perf_counter()

    image = pipeline.standardize_image(image_bgr)
    height, width = image.shape[:2]

    # detect_tiled prints per-scale counts, so swallow stdout
    with contextlib.redirect_stdout(io.StringIO()):
        raw = pipeline.detect_tiled(model, image)
        after_nms = pipeline.clean_boxes(raw)
        kept = pipeline.deduplicate(after_nms)
        cluster_ids = pipeline.cluster_cards(kept, width, height)

    elapsed = time.perf_counter() - started

    clusters = {}
    unreadable = 0
    for prediction, cluster_id in zip(kept, cluster_ids):
        try:
            card = pipeline.read_card(prediction)
        except (SystemExit, ValueError):
            # read_card raises SystemExit on an unknown label. count it rather
            # than letting one odd label kill the sweep
            unreadable += 1
            continue
        if cluster_id not in clusters:
            clusters[cluster_id] = []
        clusters[cluster_id].append(card)

    pred_clusters = []
    for cluster_id in sorted(clusters):
        labels = []
        for card in clusters[cluster_id]:
            labels.append(card.label)
        pred_clusters.append(labels)

    return {
        "elapsed_s": round(elapsed, 2),
        "infer_calls": model.calls,
        "raw": len(raw),
        "after_nms": len(after_nms),
        "after_dedup": len(kept),
        "unreadable_labels": unreadable,
        "pred_clusters": pred_clusters,
        "pred_game": pipeline.classify_game(clusters),
    }


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------

def report(rows, group_by=None, detail=None):
    # comparison table, then per-image detail for one config
    by_config = {}
    for row in rows:
        name = row["config"]
        if name not in by_config:
            by_config[name] = []
        by_config[name].append(row)

    summaries = {}
    for name, group in by_config.items():
        summaries[name] = metrics.aggregate(group)["all"]

    print("")
    print(
        f"{'config':<18} {'med s':>7} {'calls':>6} {'kept':>6} "
        f"{'det F1':>8} {'grp acc':>8} {'exact':>8} {'hand err':>9} {'game':>7}"
    )
    print("-" * 85)

    for name, group in by_config.items():
        summary = summaries[name]
        elapsed = statistics.median(r["elapsed_s"] for r in group)
        calls = statistics.median(r["infer_calls"] for r in group)
        kept = statistics.median(r["after_dedup"] for r in group)

        game = summary["game_accuracy"]
        if game is None:
            game_cell = "n/a".rjust(7)
        else:
            game_cell = f"{game:>7.0%}"

        print(
            f"{name:<18} {elapsed:>7.2f} {calls:>6.0f} {kept:>6.0f} "
            f"{metrics.format_cell(summary['det_f1'])} "
            f"{metrics.format_cell(summary['grouping_accuracy'])} "
            f"{metrics.format_cell(summary['exact_hand_rate'])} "
            f"{metrics.format_cell(summary['mean_abs_hand_count_error'], 9, 2)} "
            f"{game_cell}"
        )

    baseline_rows = by_config.get("baseline") or by_config.get("single_scale")
    if baseline_rows:
        baseline = metrics.majority_baseline(baseline_rows)
        print(f"\nmajority-class baseline for game accuracy: {baseline:.0%}")

    # No config is crowned here. Every single column is gameable: grouping
    # accuracy rises if you flood the image with detections, game accuracy
    # rises if you collapse the hands. Read det F1 and grouping accuracy
    # together, and pick with your eyes.
    if detail not in by_config:
        detail = next(iter(by_config))
    best_group = by_config[detail]
    best_name = detail

    print("\nwrong game labels:")
    matrix = metrics.confusion_matrix(best_group)
    mistakes = 0
    for pair in sorted(matrix):
        truth, predicted = pair
        if truth != predicted:
            print(f"  {truth} -> {predicted}: {matrix[pair]}")
            mistakes += matrix[pair]
    if mistakes == 0:
        print("  none")

    print(f"\nper-image detail for {best_name}")
    print(
        f"{'image':<16} {'cards':>6} {'det':>5} {'hands':>6} "
        f"{'clust':>6} {'grp':>6}  game"
    )
    for row in sorted(best_group, key=lambda r: r["image"]):
        if row["game_correct"]:
            status = "OK  "
        else:
            status = "MISS"
        print(
            f"{row['image']:<16} {row['det_n_true']:>6} "
            f"{row['det_n_pred']:>5} {row['n_true_hands']:>6} "
            f"{row['n_pred_clusters']:>6} "
            f"{row['grouping_accuracy']:>6.2f}  "
            f"{status} {row['pred_game']}"
        )

    if group_by:
        for name, group in by_config.items():
            print(metrics.format_summary(
                metrics.aggregate(group, group_by=group_by),
                title=f"{name} by {group_by}",
            ))

    print(
        "\nNo column ranks configs on its own. Game accuracy rises as grouping\n"
        "degrades, because collapsing the table into blobs fits the classifier's\n"
        "cluster-size rules. Grouping accuracy rises if a config over-detects,\n"
        "since it counts cards placed over true cards. Read det F1 and grouping\n"
        "accuracy together, and check det against cards in the detail table."
    )


# --------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="card pipeline config sweep")
    parser.add_argument(
        "--configs", nargs="+", default=["baseline", "single_scale"],
        help="configs to run (default: baseline single_scale)")
    parser.add_argument(
        "--all", action="store_true", help="run every config")
    parser.add_argument(
        "--list", action="store_true", help="list configs and exit")
    parser.add_argument(
        "--repeats", type=int, default=1,
        help="runs per image per config (default: 1)")
    parser.add_argument(
        "--split", default="dev",
        help="ground-truth split to run (default: dev)")
    parser.add_argument(
        "--group-by", default=None,
        help="also break results down by this field, e.g. deck_design")
    parser.add_argument(
        "--detail", default=None,
        help="config to show per-image detail for (default: the first one run)")
    parser.add_argument("--out", default=str(OUT_DIR / "timings.csv"))
    return parser, parser.parse_args()


def write_csv(rows, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def main():
    parser, args = parse_args()

    if args.list:
        for name in CONFIGS:
            print(name)
        return

    if args.all:
        selected = list(CONFIGS)
    else:
        selected = args.configs

    unknown = []
    for name in selected:
        if name not in CONFIGS:
            unknown.append(name)
    if unknown:
        parser.error("unknown config(s): " + ", ".join(unknown))

    if args.split != "dev":
        print(
            f"\n*** Running on the {args.split!r} split. Freeze parameters\n"
            "*** before touching a held-out split; tuning against it makes\n"
            "*** any generalization claim meaningless.\n"
        )

    print(f"Loading ground truth ({args.split})...")
    items = load_ground_truth(args.split)
    if not items:
        raise SystemExit(f"No labeled images on split {args.split!r}.")
    print(f"  {len(items)} image(s)")

    # imported here so the import cost is not charged to the first run
    print("Importing pipeline (slow: pulls in torch/onnxruntime)...")
    import os

    from backend.app.logic import detect_cards as pipeline

    print("Loading model...")
    model = CountingModel(pipeline.get_model(
        model_id=pipeline.MODEL_ID,
        api_key=os.environ["ROBOFLOW_API_KEY"],
    ))

    # decode once; file reading is not what we are measuring
    decoded = []
    for item in items:
        image = cv2.imread(str(item["path"]))
        if image is None:
            print(f"  could not read {item['path']}, skipping")
            continue
        decoded.append((item, image))

    # the first inference pays for the model download and setup. without this
    # warm-up, image one carries all of it
    print("Warming up...")
    with apply_config(pipeline, CONFIGS["single_scale"]):
        with contextlib.redirect_stdout(io.StringIO()):
            first_image = decoded[0][1]
            pipeline.detect_tiled(model, pipeline.standardize_image(first_image))

    rows = []
    for config_name in selected:
        print(f"\n=== {config_name} ===")
        with apply_config(pipeline, CONFIGS[config_name]):
            for item, image in decoded:
                for repeat in range(1, args.repeats + 1):
                    result = run_once(pipeline, model, image)

                    scored = metrics.score_image(
                        item["hands"],
                        item["game"],
                        result.pop("pred_clusters"),
                        result.pop("pred_game"),
                    )

                    row = dict(result)
                    row.update(scored)
                    row["config"] = config_name
                    row["image"] = item["path"].name
                    row["repeat"] = repeat
                    row["split"] = item["split"]
                    row["deck_design"] = item["deck_design"]
                    row["angle"] = item["angle"]
                    row["lighting"] = item["lighting"]
                    row["occlusion"] = item["occlusion"]
                    rows.append(row)

                    print(
                        f"  {row['image']:<16} {row['elapsed_s']:>6.2f}s "
                        f"{row['infer_calls']:>4} calls  "
                        f"det F1={row['det_f1']:.2f}  "
                        f"hands {row['n_pred_clusters']:>2}/{row['n_true_hands']:<2} "
                        f"grp={row['grouping_accuracy']:.2f}  "
                        f"-> {row['pred_game']}"
                    )

    out_path = write_csv(rows, args.out)
    report(rows, group_by=args.group_by, detail=args.detail)
    print(f"\nWrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
