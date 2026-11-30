"""Connect the stages. analyze() runs the models once; predict() ranks for any alpha."""
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

import config
import detect
import score
import segment
import utils
from task_parser import Task, parse_task


@dataclass
class Analysis:
    image: np.ndarray
    task: Task
    detection: object = None
    object_mask: np.ndarray = None
    parts: list = field(default_factory=list)
    semantic: np.ndarray = None
    geometry: list = None
    timings: dict = field(default_factory=dict)   # milliseconds per stage
    error: str = ""
    warnings: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.error


@dataclass
class Prediction:
    alpha: float
    ranking: list          # one dict per part, best first
    heatmap: np.ndarray
    region: np.ndarray     # mask of the top-ranked part
    point: tuple
    latency_ms: float


def _sync():
    """Wait for queued GPU work so timings are accurate."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def _timed(timings, name):
    _sync()
    start = time.perf_counter()
    yield
    _sync()
    timings[name] = (time.perf_counter() - start) * 1000


def _run_stages(result, obj):
    image, timings = result.image, result.timings

    with _timed(timings, "detect"):
        result.detection = detect.detect(image, obj)
    if result.detection is None:
        result.error = f"No '{obj}' detected. Try a simpler object name or a clearer photo."
        return
    if result.detection.low_confidence:
        result.warnings.append(f"Low detection confidence ({result.detection.score:.2f}).")

    with _timed(timings, "segment"):
        session = segment.SamSession(image)
        result.object_mask = segment.object_mask(session, result.detection.box)
        if result.object_mask is not None:
            result.parts = segment.part_masks(session, result.object_mask, result.detection.box)
    if result.object_mask is None:
        result.error = "SAM returned an empty object mask. Try another photo or object name."
        return
    if all(p.source in ("axis_slice", "whole") for p in result.parts):
        result.warnings.append("SAM found no distinct parts; using fallback regions.")

    masks = [p.mask for p in result.parts]
    with _timed(timings, "clip"):
        result.semantic = score.semantic_scores(image, masks, result.task.action, obj)
    with _timed(timings, "geometry"):
        result.geometry = score.geometry_scores(result.object_mask, masks, result.task.action, obj)


def analyze(image, task_text, object_override=""):
    """Detection, segmentation and both scores. Failures are reported in .error."""
    task = parse_task(task_text)
    if object_override and object_override.strip():
        task.obj = object_override.strip().lower()
    result = Analysis(image=utils.resize_max(image), task=task)
    if not task.obj:
        result.error = "Could not find an object in the task. Example: 'pick up the screwdriver'."
        return result
    try:
        _run_stages(result, task.obj)
    except Exception as err:  # keep the app and evaluation alive
        result.error = f"{type(err).__name__}: {err}"
        if "out of memory" in str(err).lower():
            import torch

            torch.cuda.empty_cache()
            result.error = "GPU out of memory. Close other GPU programs and try again."
    return result


def predict(analysis, alpha=config.DEFAULT_ALPHA):
    """Rank parts for one alpha. alpha = 1 is the CLIP-only baseline."""
    if not analysis.ok:
        raise ValueError(analysis.error)
    start = time.perf_counter()
    masks = [p.mask for p in analysis.parts]
    final = score.fuse(analysis.semantic, analysis.geometry, alpha)
    order = np.argsort(-final, kind="stable")
    best = int(order[0])
    heatmap = score.make_heatmap(analysis.object_mask, masks, final)
    point = score.grasp_point(masks[best])
    fusion_ms = (time.perf_counter() - start) * 1000

    ranking = [{
        "rank": rank + 1, "part": int(i), "source": analysis.parts[i].source,
        "final": float(final[i]), "semantic": float(analysis.semantic[i]),
        "geometry": analysis.geometry[i]["total"],
    } for rank, i in enumerate(order)]

    # The baseline does not pay for geometry
    stages = ["detect", "segment", "clip"] + (["geometry"] if alpha < 1 else [])
    latency = sum(analysis.timings[s] for s in stages) + fusion_ms
    return Prediction(alpha=alpha, ranking=ranking, heatmap=heatmap, region=masks[best],
                      point=point, latency_ms=latency)


def render(analysis, prediction=None):
    """Images for the UI and saved outputs; stages that failed stay None."""
    views = {"box": None, "mask": None, "heatmap": None, "grasp": None}
    image = analysis.image
    if analysis.detection is not None:
        label = f"{analysis.task.obj} {analysis.detection.score:.2f}"
        views["box"] = utils.draw_box(image, analysis.detection.box, label)
    if analysis.object_mask is not None:
        views["mask"] = utils.overlay_mask(image, analysis.object_mask)
    if prediction is not None:
        views["heatmap"] = utils.overlay_heatmap(image, prediction.heatmap, analysis.object_mask)
        grasp = utils.overlay_mask(image, prediction.region, color=(255, 200, 0))
        views["grasp"] = utils.draw_point(grasp, prediction.point)
    return views
