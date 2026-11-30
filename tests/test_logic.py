"""Checks that need no models (numpy, opencv, pillow only):  python tests/test_logic.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval as evaluation  # noqa: E402
import models  # noqa: E402
import score  # noqa: E402
import segment  # noqa: E402
import utils  # noqa: E402
from task_parser import parse_task  # noqa: E402


def screwdriver(angle=0):
    """Return (object, handle, shaft) masks; the shaft end is the tip."""
    handle = np.zeros((400, 400), np.uint8)
    shaft = np.zeros_like(handle)
    cv2.rectangle(handle, (70, 180), (180, 220), 1, -1)
    cv2.rectangle(shaft, (181, 195), (330, 205), 1, -1)
    matrix = cv2.getRotationMatrix2D((200, 200), angle, 1.0)
    handle, shaft = (cv2.warpAffine(m, matrix, (400, 400), flags=cv2.INTER_NEAREST).astype(bool)
                     for m in (handle, shaft))
    return handle | shaft, handle, shaft


def test_parser():
    cases = {
        "pick up the screwdriver": ("pick", "screwdriver"),
        "Pick up the red mug by the handle.": ("pick", "red mug"),
        "pour from the mug": ("pour", "mug"),
        "pour water from the bottle into the glass": ("pour", "bottle"),
        "pour water into the glass from the jug": ("pour", "jug"),
        "clean the inside of the bowl": ("clean", "bowl"),
        "clean the mug with a sponge": ("clean", "mug"),
        "cut the bread with the knife": ("cut", "knife"),
        "use the hammer to drive a nail": ("use", "hammer"),
        "grab the spoon from the table": ("pick", "spoon"),
        "hand me the scissors please": ("pick", "scissors"),
        "screwdriver": ("pick", "screwdriver"),
    }
    for text, expected in cases.items():
        task = parse_task(text)
        assert (task.action, task.obj) == expected, f"{text!r} -> {(task.action, task.obj)}"
    assert parse_task("").obj == ""


def test_geometry_prefers_screwdriver_handle_at_any_angle():
    for angle in (0, 45, 90, 135, 180, 270):
        obj, handle, shaft = screwdriver(angle)
        for action in ("pick", "pour", "cut", "use"):
            a, b = score.geometry_scores(obj, [handle, shaft], action, "screwdriver")
            assert a["total"] > b["total"] + 0.15, (angle, action, a, b)
            assert a["tip"] > b["tip"], (angle, action)
            assert all(0 <= v <= 1 for r in (a, b) for v in r.values())


def test_wide_working_end_flips_tip():
    obj, _, _ = screwdriver()
    frame = utils.pca_frame(obj)
    thin = score.find_tip_end(obj, frame, "screwdriver")
    assert thin in (0, 1)
    assert score.find_tip_end(obj, frame, "claw hammer") == 1 - thin


def test_pan_wide_end_is_working_end_and_names_match_whole_words():
    obj, _, _ = screwdriver()
    frame = utils.pca_frame(obj)
    thin = score.find_tip_end(obj, frame, "screwdriver")
    for name in ("frying pan", "skillet", "saucepan", "toothbrush", "hammer"):
        assert score.find_tip_end(obj, frame, name) == 1 - thin, name
    for name in ("japanese knife", "company screwdriver"):  # contain "pan" inside a word
        assert score.find_tip_end(obj, frame, name) == thin, name


def test_tuned_defaults():
    import config

    for action in ("pick", "pour", "cut", "use"):
        assert score.get_rule(action).width_target == 0.10, action
    assert config.DEFAULT_ALPHA == 0.3


def test_compact_object_has_neutral_axis_terms():
    disc = np.zeros((200, 200), np.uint8)
    cv2.circle(disc, (100, 100), 60, 1, -1)
    top_half = disc.astype(bool).copy()
    top_half[100:] = False
    result = score.geometry_scores(disc.astype(bool), [top_half], "pick", "ball")[0]
    assert abs(result["tip"] - 0.5) < 1e-6 and abs(result["axis"] - 0.5) < 1e-6


def test_clean_prefers_upper_region():
    obj = np.zeros((200, 200), bool)
    obj[40:160, 60:140] = True
    rim, base = obj.copy(), obj.copy()
    rim[70:] = False
    base[:130] = False
    upper, lower = score.geometry_scores(obj, [rim, base], "clean", "mug")
    assert upper["total"] > lower["total"]


def test_grasp_point_stays_inside_ring():
    ring = np.zeros((200, 200), np.uint8)
    cv2.circle(ring, (100, 100), 60, 1, 12)
    x, y = score.grasp_point(ring.astype(bool))
    assert ring[y, x]


def test_fusion_heatmap_and_semantic_scaling():
    obj, handle, shaft = screwdriver()
    geometry = [{"total": 0.9}, {"total": 0.1}]
    assert score.fuse([0.2, 1.0], geometry, 1.0).argmax() == 1   # baseline follows CLIP
    assert score.fuse([0.2, 1.0], geometry, 0.0).argmax() == 0   # geometry only
    heat = score.make_heatmap(obj, [handle, shaft], np.array([0.9, 0.2]))
    assert heat.max() == 1 and heat[~obj].max() == 0
    assert heat[handle].mean() > heat[shaft].mean()
    scaled = score.relative_scores([0.20, 0.25], 100)
    assert scaled[1] == 1 and 0 < scaled[0] < 0.05


def test_part_building_and_fallbacks():
    obj, handle, shaft = screwdriver()
    # one good proposal: its remainder supplies the other part, slices top up to MIN_PARTS
    parts = segment.build_parts(obj, [handle], np.array([0.9]))
    assert [p.source for p in parts[:2]] == ["sam", "remainder"]
    assert utils.iou(parts[1].mask, shaft) > 0.8
    # nothing usable from SAM -> axis slices
    empty = segment.build_parts(obj, [], np.array([]))
    assert empty and all(p.source == "axis_slice" for p in empty)
    assert all((p.mask & ~obj).sum() == 0 for p in empty)
    points = segment.sample_points(obj, utils.mask_bbox(obj))
    assert 0 < len(points) <= 32


def test_loader_downloads_when_cache_is_incomplete():
    # transformers raises AttributeError (not OSError) if config is cached but weights are not
    for error in (OSError, AttributeError):
        calls = []

        class Fake:
            @staticmethod
            def from_pretrained(name, local_files_only=False):
                calls.append(local_files_only)
                if local_files_only:
                    raise error("not in cache")
                return "downloaded"

        assert models._from_pretrained(Fake, "some/model") == "downloaded"
        assert calls == [True, False]


def test_metrics_and_labelme_shapes():
    a, b = np.zeros((10, 10), bool), np.zeros((10, 10), bool)
    a[:, :6] = True
    b[:, 3:] = True
    assert abs(utils.iou(a, b) - 0.3) < 1e-9 and abs(utils.dice(a, b) - 60 / 130) < 1e-9
    assert utils.iou(a & ~a, b & ~b) == 0.0
    shapes = [{"label": "grasp", "shape_type": "polygon",
               "points": [[1, 1], [8, 1], [8, 8], [1, 8]]},
              {"label": "object", "shape_type": "rectangle", "points": [[0, 0], [9, 9]]}]
    assert evaluation.shapes_to_mask(shapes, {"grasp"}, (10, 10)).sum() == 64
    assert evaluation.shapes_to_mask(shapes, {"object"}, (10, 10)).sum() == 100
    assert evaluation.shapes_to_mask(shapes, {"grasp_pour"}, (10, 10)) is None


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as err:
            failed += 1
            print(f"FAIL {name}: {type(err).__name__}: {err}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
