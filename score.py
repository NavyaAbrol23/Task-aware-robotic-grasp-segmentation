"""Score parts: CLIP semantics, geometry priors (the contribution), fusion, heatmap, grasp point."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

import models
import utils


# ---------- task-rule table ----------
@dataclass(frozen=True)
class Rule:
    parts: tuple         # part names used in CLIP prompts
    verb: str            # phrase for "used to ..."
    weights: dict        # geometry term weights (sum to 1)
    width_target: float  # preferred part width / object length


TASK_RULES = {
    # width targets were lowered to 0.10 using development photos (see REPORT.md)
    "pick": Rule(("handle", "body"), "pick it up", {"tip": 0.35, "width": 0.45, "axis": 0.20}, 0.10),
    "pour": Rule(("handle",), "pour from it", {"tip": 0.30, "width": 0.55, "axis": 0.15}, 0.10),
    "cut": Rule(("handle",), "hold it while cutting", {"tip": 0.45, "width": 0.35, "axis": 0.20}, 0.10),
    "use": Rule(("handle",), "hold it while using it", {"tip": 0.45, "width": 0.35, "axis": 0.20}, 0.10),
    "clean": Rule(("inside", "rim"), "clean it", {"top": 0.80, "tip": 0.20}, 0.18),  # width unused
}

# Objects whose working end is the WIDE end; for all others the thinner end is the tip
WIDE_WORKING_END = ("hammer", "mallet", "spoon", "ladle", "spatula", "axe", "shovel", "brush",
                    "toothbrush", "paintbrush", "pan", "saucepan", "skillet")

WIDTH_SIGMA = 0.7   # tolerance of the width preference, in log units


def get_rule(action):
    return TASK_RULES.get(action, TASK_RULES["use"])


# ---------- geometry score ----------
def find_tip_end(obj_mask, frame, obj_name):
    """0 or 1 = which end of the main axis is the tip; None if both ends look alike."""
    ys, xs = np.nonzero(obj_mask)
    t = utils.axis_position(frame, obj_mask)
    s = (np.stack([xs, ys], axis=1) - frame["centre"]) @ frame["minor"]
    widths = []
    for end in (t <= 0.15, t >= 0.85):
        widths.append(np.percentile(s[end], 95) - np.percentile(s[end], 5) if end.any() else 0.0)
    if min(widths) > 0.8 * max(widths):
        return None
    thin_end = int(widths[1] < widths[0])
    if any(word in WIDE_WORKING_END for word in obj_name.split()):  # whole words only
        return 1 - thin_end
    return thin_end


def geometry_scores(obj_mask, part_list, action, obj_name=""):
    """For each part mask return its geometry terms and weighted total, all in 0..1."""
    rule = get_rule(action)
    frame = utils.pca_frame(obj_mask)
    # 0 for compact objects (mug), 1 for clearly elongated ones (screwdriver)
    elongation = float(np.clip((frame["length"] / frame["width"] - 1.5) / 1.5, 0, 1))
    tip_end = find_tip_end(obj_mask, frame, obj_name)
    _, top, _, bottom = utils.mask_bbox(obj_mask)

    results = []
    for mask in part_list:
        t = float(utils.axis_position(frame, mask).mean())

        # (a) distance from the tip along the main axis
        if tip_end is None:
            away = 2 * min(t, 1 - t)  # unknown tip: penalise both extremes
        else:
            away = abs(t - tip_end) / 0.7
        tip = elongation * np.clip(away, 0, 1) + (1 - elongation) * 0.5

        # (b) graspable thickness from the distance transform
        inside = utils.distance_inside(mask)[mask]
        width = 2 * float(np.percentile(inside, 95))
        ratio = max(width / frame["length"], 1e-3)
        thickness = np.exp(-0.5 * (np.log(ratio / rule.width_target) / WIDTH_SIGMA) ** 2)

        # (c) prefer the middle of elongated objects
        middle = np.clip(1 - 2 * abs(t - 0.5), 0, 1)
        axis = elongation * middle + (1 - elongation) * 0.5

        # rim / opening cue, assumes the object is upright in the image
        centre_y = float(np.nonzero(mask)[0].mean())
        upper = np.clip(1 - (centre_y - top) / max(bottom - top, 1), 0, 1)

        terms = {"tip": float(tip), "width": float(thickness),
                 "axis": float(axis), "top": float(upper)}
        terms["total"] = float(sum(w * terms[name] for name, w in rule.weights.items()))
        results.append(terms)
    return results


# ---------- semantic score ----------
def build_prompts(action, obj):
    rule = get_rule(action)
    prompts = []
    for part in rule.parts:
        prompts.append(f"a photo of the {part} of a {obj}")
        prompts.append(f"the {part} of a {obj} used to {rule.verb}")
    return prompts


def part_crop(image, mask, pad=0.15):
    """Square crop around a part; pixels outside the part are faded to keep some context."""
    x0, y0, x1, y1 = utils.mask_bbox(mask)
    px, py = int(pad * (x1 - x0)) + 4, int(pad * (y1 - y0)) + 4
    x0, y0 = max(0, x0 - px), max(0, y0 - py)
    x1, y1 = min(image.shape[1], x1 + px), min(image.shape[0], y1 + py)
    crop = image[y0:y1, x0:x1].astype(np.float32)
    outside = ~mask[y0:y1, x0:x1]
    crop[outside] = 0.3 * crop[outside] + 0.7 * 255
    # Pad to a square, otherwise CLIP's centre crop cuts off long parts
    side = max(crop.shape[:2])
    square = np.full((side, side, 3), 255, dtype=np.uint8)
    top, left = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
    square[top:top + crop.shape[0], left:left + crop.shape[1]] = crop.astype(np.uint8)
    return Image.fromarray(square)


def relative_scores(similarities, temperature):
    """Softmax over parts, rescaled so the best part is 1.0."""
    logits = np.asarray(similarities, dtype=np.float64) * temperature
    weights = np.exp(logits - logits.max())
    return weights / weights.max()


def semantic_scores(image, part_list, action, obj):
    """CLIP similarity of every part crop to the task prompts, in 0..1."""
    import torch

    processor, model = models.load_clip()
    inputs = processor(text=build_prompts(action, obj),
                       images=[part_crop(image, m) for m in part_list],
                       return_tensors="pt", padding=True, truncation=True).to(model.device)
    with torch.inference_mode():
        out = model(**inputs)
        # image_embeds and text_embeds are already L2-normalised
        cosine = (out.image_embeds @ out.text_embeds.T).mean(dim=1)
        temperature = float(model.logit_scale.exp())
    return relative_scores(cosine.float().cpu().numpy(), temperature)


# ---------- fusion and outputs ----------
def fuse(semantic, geometry, alpha):
    """final = alpha * semantic + (1 - alpha) * geometry"""
    alpha = float(np.clip(alpha, 0, 1))
    total = np.array([g["total"] for g in geometry])
    return alpha * np.asarray(semantic) + (1 - alpha) * total


def make_heatmap(obj_mask, part_list, final):
    """Each pixel gets the best score of any part covering it, lightly smoothed."""
    heat = np.zeros(obj_mask.shape, dtype=np.float32)
    low, high = float(np.min(final)), float(np.max(final))
    span = high - low
    for i in np.argsort(final):  # paint best last
        value = (final[i] - low) / span if span > 1e-9 else 1.0
        heat[part_list[i]] = 0.15 + 0.85 * value
    sigma = max(1.0, max(obj_mask.shape) / 200)
    heat = cv2.GaussianBlur(heat, (0, 0), sigma)
    heat[~obj_mask] = 0
    return heat / heat.max() if heat.max() > 0 else heat


def grasp_point(region):
    """Centroid of the region; if it falls outside (ring or C shape), snap to a solid pixel."""
    ys, xs = np.nonzero(region)
    cx, cy = xs.mean(), ys.mean()
    if region[int(round(cy)), int(round(cx))]:
        return int(round(cx)), int(round(cy))
    depth = utils.distance_inside(region)[ys, xs]
    solid = depth >= 0.5 * depth.max()
    nearest = np.argmin((xs[solid] - cx) ** 2 + (ys[solid] - cy) ** 2)
    return int(xs[solid][nearest]), int(ys[solid][nearest])
