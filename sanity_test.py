"""Run the whole pipeline on one image.

  python sanity_test.py --image data/images/photo.jpg --task "pick up the screwdriver"
"""
import argparse
import sys
from pathlib import Path

import config
import models
import pipeline
import utils


def first_image():
    if not config.IMAGES_DIR.is_dir():
        return None
    for path in sorted(config.IMAGES_DIR.iterdir()):
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, help="default: first image in data/images")
    parser.add_argument("--task", default="pick up the screwdriver")
    parser.add_argument("--object", default="", help="override the parsed object name")
    args = parser.parse_args()

    path = args.image or first_image()
    if path is None or not path.exists():
        sys.exit("No image found. Put a photo in data/images or pass --image.")

    print(f"Device: {models.get_device()} | image: {path} | task: {args.task}")
    analysis = pipeline.analyze(utils.load_image(path), args.task, args.object)
    print(f"Parsed action='{analysis.task.action}', object='{analysis.task.obj}'")
    out = config.OUTPUTS_DIR / "sanity"

    if not analysis.ok:
        for name, view in pipeline.render(analysis).items():
            if view is not None:
                utils.save_image(out / f"{name}.png", view)
        sys.exit(f"PIPELINE FAILED: {analysis.error}")

    for warning in analysis.warnings:
        print(f"Warning: {warning}")
    print(f"Detection score {analysis.detection.score:.3f}, "
          f"object pixels {int(analysis.object_mask.sum())}, parts {len(analysis.parts)}")

    for name, alpha in (("baseline", config.BASELINE_ALPHA), ("ours", config.DEFAULT_ALPHA)):
        prediction = pipeline.predict(analysis, alpha)
        print(f"\n{name.upper()} (alpha={alpha}) grasp point {prediction.point}, "
              f"latency {prediction.latency_ms:.0f} ms (first run is slower)")
        for r in prediction.ranking[:3]:
            print(f"  #{r['rank']} part {r['part']:2d} [{r['source']}] final={r['final']:.3f} "
                  f"semantic={r['semantic']:.3f} geometry={r['geometry']:.3f}")
        for view_name, view in pipeline.render(analysis, prediction).items():
            utils.save_image(out / name / f"{view_name}.png", view)

    print("\nStage times (ms): " + ", ".join(f"{k} {v:.0f}" for k, v in analysis.timings.items()))
    if models.get_device() == "cuda":
        import torch

        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"\nPASSED. Open the images in {out}")


if __name__ == "__main__":
    main()
