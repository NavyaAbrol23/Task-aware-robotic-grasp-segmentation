"""SAM ViT-B: object mask from the box, then candidate part masks from point prompts."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

import config
import models
import utils


@dataclass
class Part:
    mask: np.ndarray
    source: str   # "sam", "remainder", "axis_slice" or "whole"


class SamSession:
    """Runs the heavy SAM image encoder once, then answers many cheap prompts."""

    def __init__(self, image):
        import torch

        self.processor, self.model = models.load_sam()
        inputs = self.processor(images=Image.fromarray(image), return_tensors="pt")
        self.original_sizes = inputs["original_sizes"]
        self.reshaped_sizes = inputs["reshaped_input_sizes"]
        with torch.inference_mode():
            self.embeddings = self.model.get_image_embeddings(
                inputs["pixel_values"].to(self.model.device))
        (old_h, old_w), (new_h, new_w) = self.original_sizes[0].tolist(), self.reshaped_sizes[0].tolist()
        self.scale = (new_w / old_w, new_h / old_h)

    def _predict(self, **prompts):
        """Returns (masks [N,3,H,W] bool, scores [N,3]) as numpy arrays."""
        import torch

        with torch.inference_mode():
            out = self.model(image_embeddings=self.embeddings, multimask_output=True, **prompts)
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks, self.original_sizes, self.reshaped_sizes)[0]
        return masks.cpu().numpy().astype(bool), out.iou_scores[0].float().cpu().numpy()

    def from_box(self, box):
        import torch

        sx, sy = self.scale
        scaled = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
        tensor = torch.tensor([[scaled]], dtype=torch.float32, device=self.model.device)
        masks, scores = self._predict(input_boxes=tensor)
        return masks[0], scores[0]

    def from_points(self, points):
        """One independent prompt per point."""
        import torch

        all_masks, all_scores = [], []
        for start in range(0, len(points), config.POINT_BATCH):
            batch = np.asarray(points[start:start + config.POINT_BATCH], dtype=np.float32)
            batch = batch * np.asarray(self.scale, dtype=np.float32)
            tensor = torch.from_numpy(batch).to(self.model.device)[None, :, None, :]
            masks, scores = self._predict(input_points=tensor)
            all_masks.extend(masks.reshape(-1, *masks.shape[-2:]))
            all_scores.extend(scores.reshape(-1))
        return all_masks, all_scores


def object_mask(session, box):
    """Segment the whole object inside the detected box. Returns None if empty."""
    masks, scores = session.from_box(box)
    # Among near-best proposals take the largest, so we get the object and not one part
    good = [i for i in range(len(scores)) if scores[i] >= scores.max() - 0.05]
    mask = masks[max(good, key=lambda i: masks[i].sum())]

    # Clip to the box plus a 5% margin
    height, width = mask.shape
    mx, my = 0.05 * (box[2] - box[0]), 0.05 * (box[3] - box[1])
    clip = np.zeros_like(mask)
    clip[int(max(0, box[1] - my)):int(min(height, box[3] + my)) + 1,
         int(max(0, box[0] - mx)):int(min(width, box[2] + mx)) + 1] = True
    # Occlusion can split an object, so keep every reasonably large blob
    mask = utils.keep_components(mask & clip, min_ratio=0.10)
    return mask if mask.sum() >= config.MIN_OBJECT_PIXELS else None


def sample_points(mask, box):
    """Grid points inside the box that land on the object; thin objects get extra points."""
    xs = np.linspace(box[0], box[2], config.PART_GRID + 2)[1:-1]
    ys = np.linspace(box[1], box[3], config.PART_GRID + 2)[1:-1]
    points = [(x, y) for y in ys for x in xs
              if mask[min(int(y), mask.shape[0] - 1), min(int(x), mask.shape[1] - 1)]]
    if len(points) < 12:
        py, px = np.nonzero(mask)
        order = np.argsort(utils.axis_position(utils.pca_frame(mask), mask))
        picks = order[np.linspace(0, len(order) - 1, 14).astype(int)[1:-1]]
        points += [(float(px[i]), float(py[i])) for i in picks]
    if len(points) > config.MAX_POINT_PROMPTS:
        keep = np.linspace(0, len(points) - 1, config.MAX_POINT_PROMPTS).astype(int)
        points = [points[i] for i in keep]
    return points


def _add_if_new(parts, mask, source, object_area):
    fraction = mask.sum() / object_area
    if not config.PART_MIN_AREA <= fraction <= config.PART_MAX_AREA:
        return
    if all(utils.iou(mask, p.mask) < config.PART_NMS_IOU for p in parts):
        parts.append(Part(mask=mask, source=source))


def axis_slices(mask):
    """Fallback parts: three overlapping bands along the PCA main axis."""
    ys, xs = np.nonzero(mask)
    t = utils.axis_position(utils.pca_frame(mask), mask)
    slices = []
    for low, high in [(0.0, 0.40), (0.30, 0.70), (0.60, 1.0)]:
        inside = (t >= low) & (t <= high)
        band = np.zeros_like(mask)
        band[ys[inside], xs[inside]] = True
        slices.append(band)
    return slices


def build_parts(obj_mask, proposals, scores):
    """Filter raw SAM proposals into a small, non-duplicate list of parts."""
    area = obj_mask.sum()
    parts = []
    for i in np.argsort(scores)[::-1]:
        if scores[i] < config.PART_MIN_SCORE or len(parts) >= config.MAX_PARTS:
            continue
        mask = utils.keep_components(proposals[i] & obj_mask)
        _add_if_new(parts, mask, "sam", area)

    # "Object minus a part" often recovers a part SAM missed (e.g. a mug handle)
    kernel = np.ones((5, 5), np.uint8)
    for part in list(parts):
        if len(parts) >= config.MAX_PARTS:
            break
        grown = cv2.dilate(part.mask.astype(np.uint8), kernel).astype(bool)
        _add_if_new(parts, utils.keep_components(obj_mask & ~grown), "remainder", area)

    if len(parts) < config.MIN_PARTS:
        for band in axis_slices(obj_mask):
            _add_if_new(parts, utils.keep_components(band), "axis_slice", area)

    return parts or [Part(mask=obj_mask, source="whole")]


def part_masks(session, obj_mask, box):
    proposals, scores = session.from_points(sample_points(obj_mask, box))
    return build_parts(obj_mask, proposals, np.asarray(scores))
