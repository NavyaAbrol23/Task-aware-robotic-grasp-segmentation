"""Post-evaluation analysis only: the frozen method is run, never changed."""
import os, sys
from pathlib import Path

project, scratch = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(project))
sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import eval as ev, pipeline, utils

per = pd.read_csv(project / "outputs" / "eval" / "per_image.csv")
wide = per.pivot(index=["image", "task"], columns="method", values=["iou", "grasp_hit"])

rows, cells = [], []
for n, row in enumerate(ev.read_tasks(), 1):
    image, gt, _ = ev.load_sample(row)
    a = pipeline.analyze(image, row["task"])
    ious = [utils.iou(p.mask, gt) for p in a.parts]
    best = int(np.argmax(ious))
    inside = (gt & a.object_mask).sum() / gt.sum()   # how much of the label the object mask covers
    ours = wide.loc[(row["image"], row["task"])][("iou", "ours")]
    rows.append({"n": n, "image": row["image"], "action": a.task.action, "det": a.detection.score,
                 "label_in_mask": inside, "oracle_iou": ious[best], "ours": ours,
                 "base": wide.loc[(row["image"], row["task"])][("iou", "baseline")]})
    view = utils.overlay_mask(a.image, a.object_mask, color=(30, 144, 255), alpha=0.45)
    view = utils.draw_box(view, a.detection.box)
    view = utils.overlay_mask(view, gt, color=(0, 255, 0), alpha=0.15)
    pic = Image.fromarray(view)
    pic.thumbnail((360, 340))
    cell = Image.new("RGB", (360, 360), "white")
    cell.paste(pic, (0, 18))
    ImageDraw.Draw(cell).text((3, 3), f"{n:02d} {row['image']} in_mask={inside:.2f} oracle={ious[best]:.2f}", fill="black")
    cells.append(cell)

table = pd.DataFrame(rows)


def stage(r):
    if r.label_in_mask < 0.5:
        return "detection/object mask"
    if r.oracle_iou < 0.5:
        return "no good candidate"
    return "ranking" if r.ours < 0.5 else "success"


table["stage_ours"] = table.apply(stage, axis=1)
table.to_csv(project / "outputs" / "eval" / "failure_analysis.csv", index=False)
print(table.to_string(index=False, float_format="%.2f"))
print("\nOurs, by stage:", table.stage_ours.value_counts().to_dict())
print("Oracle (best candidate) mIoU:", round(table.oracle_iou.mean(), 3),
      "| samples with a candidate IoU>=0.5:", int((table.oracle_iou >= 0.5).sum()))

rng = np.random.default_rng(0)
for column, label in (("iou", "mIoU"), ("grasp_hit", "grasp accuracy")):
    diff = (wide[(column, "ours")] - wide[(column, "baseline")]).to_numpy(float)
    # resample whole images, because two tasks on one image are not independent
    groups = [diff[wide.index.get_level_values("image") == i] for i in wide.index.get_level_values("image").unique()]
    boots = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(20000)]
    low, high = np.percentile(boots, [2.5, 97.5])
    print(f"{label}: ours-baseline = {diff.mean():+.3f}, 95% bootstrap CI [{low:+.3f}, {high:+.3f}] | "
          f"better {int((diff > 0.05).sum())}, worse {int((diff < -0.05).sum())}, "
          f"within 0.05: {int((np.abs(diff) <= 0.05).sum())}")

for s in range(0, len(cells), 12):
    sheet = Image.new("RGB", (4 * 366, 3 * 366), "gray")
    for k, c in enumerate(cells[s:s + 12]):
        sheet.paste(c, ((k % 4) * 366, (k // 4) * 366))
    sheet.save(scratch / f"fail{s // 12 + 1}.png")
