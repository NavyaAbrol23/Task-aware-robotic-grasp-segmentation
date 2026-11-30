"""Compare BASELINE (CLIP only) with OURS (CLIP + geometry) on LabelMe annotations.

  python eval.py --init           create/extend data/annotations/tasks.csv from data/images
  python eval.py                  run the evaluation
  python eval.py --alpha-sweep    also report metrics for alpha = 0.0 ... 1.0

LabelMe labels: "grasp" = correct grasp region. Optional "grasp_pour", "grasp_clean", ...
override it for one action. Optional "object" = whole object outline.
"""
import argparse
import csv
import json
import sys

import cv2
import numpy as np

import config
import pipeline
import utils
from task_parser import parse_task

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
OUT_DIR = config.OUTPUTS_DIR / "eval"
TASKS_CSV = config.ANNOTATIONS_DIR / "tasks.csv"


# ---------- annotations ----------
def init_tasks_csv():
    """Add one row per new image; existing rows are never changed."""
    existing = read_tasks() if TASKS_CSV.exists() else []
    known = {row["image"] for row in existing}
    new = [{"image": p.name, "task": "", "subset": ""}
           for p in sorted(config.IMAGES_DIR.iterdir())
           if p.suffix.lower() in IMAGE_TYPES and p.name not in known]
    TASKS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(TASKS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "task", "subset"])
        writer.writeheader()
        writer.writerows(existing + new)
    print(f"{TASKS_CSV}: added {len(new)} rows, {len(existing)} kept.")
    print("Fill 'task' (e.g. pick up the screwdriver). 'subset' is blank, cluttered, "
          "occluded or cluttered;occluded.")


def read_tasks():
    # utf-8-sig also accepts CSV files saved by Excel
    with open(TASKS_CSV, newline="", encoding="utf-8-sig") as f:
        return [{key: (row.get(key) or "").strip() for key in ("image", "task", "subset")}
                for row in csv.DictReader(f)]


def shapes_to_mask(shapes, labels, size):
    """Union of all shapes with a matching label. Returns None if there is none."""
    mask = np.zeros(size, dtype=np.uint8)
    found = False
    for shape in shapes:
        if shape.get("label", "").strip().lower() not in labels:
            continue
        points = np.array(shape["points"], dtype=np.float64)
        kind = shape.get("shape_type") or "polygon"
        if kind == "polygon" and len(points) >= 3:
            cv2.fillPoly(mask, [points.round().astype(np.int32)], 1)
        elif kind == "rectangle" and len(points) == 2:
            (x0, y0), (x1, y1) = points.round().astype(int).tolist()
            cv2.rectangle(mask, (x0, y0), (x1, y1), 1, -1)
        elif kind == "circle" and len(points) == 2:
            radius = int(round(np.linalg.norm(points[1] - points[0])))
            cv2.circle(mask, tuple(points[0].round().astype(int).tolist()), radius, 1, -1)
        else:
            print(f"  warning: unsupported shape '{kind}' ignored")
            continue
        found = True
    return mask.astype(bool) if found else None


def load_sample(row):
    """Return (image, grasp mask, object mask or None). Raises ValueError with the reason."""
    image_path = config.IMAGES_DIR / row["image"]
    json_path = config.ANNOTATIONS_DIR / (image_path.stem + ".json")
    if not row["task"]:
        raise ValueError("no task in tasks.csv")
    if not image_path.exists():
        raise ValueError("image file not found")
    if not json_path.exists():
        raise ValueError(f"annotation {json_path.name} not found")

    full = utils.read_image(image_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    size = full.shape[:2]
    stated = (data.get("imageHeight"), data.get("imageWidth"))
    if None not in stated and stated != size:
        raise ValueError(f"annotation size {stated} does not match image size {size}")

    action = parse_task(row["task"]).action
    shapes = data.get("shapes", [])
    grasp = shapes_to_mask(shapes, {f"grasp_{action}"}, size)
    if grasp is None:
        grasp = shapes_to_mask(shapes, {"grasp"}, size)
    if grasp is None or not grasp.any():
        raise ValueError(f"no 'grasp' or 'grasp_{action}' shape")

    image = utils.resize_max(full)

    def fit(mask):
        if mask is None:
            return None
        resized = cv2.resize(mask.astype(np.uint8), (image.shape[1], image.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
        return resized.astype(bool)

    return image, fit(grasp), fit(shapes_to_mask(shapes, {"object"}, size))


# ---------- metrics ----------
def score_prediction(analysis, prediction, gt_grasp, gt_object):
    """A failed image counts as zero; it is never dropped from the averages."""
    metrics = {"iou": 0.0, "dice": 0.0, "grasp_hit": 0.0, "object_iou": np.nan}
    if gt_object is not None:
        found = analysis.object_mask is not None
        metrics["object_iou"] = utils.iou(analysis.object_mask, gt_object) if found else 0.0
    if prediction is not None:
        x, y = prediction.point
        metrics.update(iou=utils.iou(prediction.region, gt_grasp),
                       dice=utils.dice(prediction.region, gt_grasp),
                       grasp_hit=float(gt_grasp[y, x]))
    return metrics


def summarise(frame):
    """One line per (group, method). Groups: all, each task, each subset."""
    import pandas as pd

    tags = frame["subset"].map(lambda s: {t.strip().lower() for t in s.split(";") if t.strip()})
    groups = [("all", np.ones(len(frame), dtype=bool))]
    groups += [(f"task: {a}", (frame["action"] == a).to_numpy())
               for a in sorted(frame["action"].unique())]
    all_tags = sorted(set().union(*tags))
    groups += [(f"subset: {t}", tags.map(lambda s, t=t: t in s).to_numpy()) for t in all_tags]
    if all_tags:
        groups.append(("subset: untagged", tags.map(lambda s: not s).to_numpy()))

    rows = []
    for name, selected in groups:
        if not selected.any():
            continue
        for method in ("baseline", "ours"):
            part = frame[selected & (frame["method"] == method).to_numpy()]
            ran = part[part["error"] == ""]
            rows.append({
                "group": name, "method": method, "n": len(part),
                "failed": int((part["error"] != "").sum()),
                "mIoU": part["iou"].mean(), "Dice": part["dice"].mean(),
                "grasp_acc": part["grasp_hit"].mean(),
                "object_mIoU": part["object_iou"].mean(),
                "latency_ms": ran["latency_ms"].mean(),  # successful runs only
            })
    return pd.DataFrame(rows)


# ---------- outputs ----------
def plot_summary(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["mIoU", "Dice", "grasp_acc"]
    overall = summary[summary["group"] == "all"].set_index("method")
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8),
                                         gridspec_kw={"width_ratios": [1, 1.6]})
    x = np.arange(len(metrics))
    for offset, method in ((-0.2, "baseline"), (0.2, "ours")):
        bars = left.bar(x + offset, overall.loc[method, metrics].astype(float), 0.4, label=method)
        left.bar_label(bars, fmt="%.2f", fontsize=8)
    left.set_xticks(x, metrics)
    left.set_ylim(0, 1.08)
    left.set_title(f"All samples (n={int(overall.loc['ours', 'n'])})")
    left.legend()

    pivot = summary.pivot(index="group", columns="method", values="mIoU")
    counts = summary[summary["method"] == "ours"].set_index("group")["n"]
    pivot.index = [f"{g}\n(n={counts[g]})" for g in pivot.index]
    pivot[["baseline", "ours"]].plot.bar(ax=right, rot=45)
    right.set_ylim(0, 1.0)
    right.set_title("mIoU by group")
    right.set_xlabel("")
    plt.setp(right.get_xticklabels(), ha="right", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_comparison(name, image, gt, predictions):
    """Side by side: ground truth | baseline | ours."""
    panels = [utils.overlay_mask(image, gt, color=(0, 200, 0))]
    titles = ["ground truth"]
    for method, prediction in predictions.items():
        panel = image.copy()
        if prediction is not None:
            panel = utils.overlay_mask(panel, prediction.region, color=(255, 200, 0))
            panel = utils.draw_point(panel, prediction.point)
        panels.append(panel)
        titles.append(method if prediction is not None else f"{method}: failed")
    for panel, title in zip(panels, titles):
        cv2.putText(panel, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(panel, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    gap = np.full((image.shape[0], 8, 3), 255, dtype=np.uint8)
    strip = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    utils.save_image(OUT_DIR / "vis" / f"{name}.jpg", strip)


def run_sweep(cached):
    """Re-rank the cached analyses for several alphas (no extra model calls)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    rows = []
    for alpha in np.round(np.linspace(0, 1, 11), 1):
        values = [score_prediction(a, pipeline.predict(a, alpha) if a.ok else None, gt, obj)
                  for a, gt, obj in cached]
        rows.append({"alpha": alpha,
                     "mIoU": np.mean([v["iou"] for v in values]),
                     "Dice": np.mean([v["dice"] for v in values]),
                     "grasp_acc": np.mean([v["grasp_hit"] for v in values])})
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "alpha_sweep.csv", index=False)
    axes = table.plot(x="alpha", marker="o", figsize=(7, 4))
    axes.set_ylim(0, 1)
    axes.set_title("Effect of alpha (0 = geometry only, 1 = CLIP only)")
    axes.figure.tight_layout()
    axes.figure.savefig(OUT_DIR / "alpha_sweep.png", dpi=160)
    plt.close(axes.figure)
    print("\nAlpha sweep:\n" + table.to_string(index=False, float_format="%.3f"))


def evaluate(alpha, sweep):
    import pandas as pd

    if not TASKS_CSV.exists():
        sys.exit("data/annotations/tasks.csv not found. Run: python eval.py --init")
    records, cached, warmed_up = [], [], False
    for row in read_tasks():
        try:
            image, gt_grasp, gt_object = load_sample(row)
        except (ValueError, OSError, KeyError) as err:  # bad annotation, not a model failure
            print(f"SKIP {row['image']}: {err}")
            continue
        if not warmed_up:  # first call loads models and would distort latency
            print("Warming up models...")
            pipeline.analyze(image, row["task"])
            warmed_up = True

        analysis = pipeline.analyze(image, row["task"])
        cached.append((analysis, gt_grasp, gt_object))
        predictions = {}
        for method, method_alpha in (("baseline", config.BASELINE_ALPHA), ("ours", alpha)):
            prediction = pipeline.predict(analysis, method_alpha) if analysis.ok else None
            predictions[method] = prediction
            records.append({
                "image": row["image"], "task": row["task"], "action": analysis.task.action,
                "object": analysis.task.obj, "subset": row["subset"], "method": method,
                "alpha": method_alpha, "error": analysis.error,
                "latency_ms": prediction.latency_ms if prediction else np.nan,
                **score_prediction(analysis, prediction, gt_grasp, gt_object)})
        save_comparison(f"{len(cached):03d}_{analysis.task.action}_{row['image'].rsplit('.', 1)[0]}",
                        analysis.image, gt_grasp, predictions)
        status = analysis.error or (f"IoU baseline {records[-2]['iou']:.2f} "
                                    f"| ours {records[-1]['iou']:.2f}")
        print(f"[{len(cached)}] {row['image']} '{row['task']}': {status}")

    if not records:
        sys.exit("No usable samples. Check the SKIP messages above.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT_DIR / "per_image.csv", index=False)
    summary = summarise(frame)
    summary.to_csv(OUT_DIR / "results.csv", index=False)
    markdown = summary.fillna("-").to_markdown(index=False, floatfmt=".3f")
    note = (f"Samples: {len(cached)}. alpha (ours) = {alpha}. mIoU = mean IoU between the "
            "top-ranked part and the annotated grasp region. Failed runs score 0.")
    (OUT_DIR / "results.md").write_text(f"{note}\n\n{markdown}\n", encoding="utf-8")
    plot_summary(summary, OUT_DIR / "results_chart.png")
    print(f"\n{note}\n\n{markdown}")
    if sweep:
        run_sweep(cached)
    print(f"\nSaved to {OUT_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", action="store_true", help="create/extend tasks.csv")
    parser.add_argument("--alpha", type=float, default=config.DEFAULT_ALPHA)
    parser.add_argument("--alpha-sweep", action="store_true")
    args = parser.parse_args()
    if args.init:
        init_tasks_csv()
    else:
        evaluate(args.alpha, args.alpha_sweep)


if __name__ == "__main__":
    main()
