"""Download and verify the three pretrained models into ./models. Safe to re-run."""
import sys
import time

import config
import models


def main():
    device = models.get_device()
    print(f"Device: {device}")
    if device == "cpu":
        print("WARNING: CUDA not available. Check the PyTorch install (see requirements.txt).")
    print(f"Cache folder: {config.MODELS_DIR}")

    failed = []
    for label, name, loader in [
        ("OWL-ViT", config.OWL_MODEL, models.load_owlvit),
        ("SAM ViT-B", config.SAM_MODEL, models.load_sam),
        ("CLIP", config.CLIP_MODEL, models.load_clip),
    ]:
        print(f"\n{label}: {name}")
        start = time.time()
        try:
            _, model = loader()
            params = sum(p.numel() for p in model.parameters()) / 1e6
            print(f"  OK ({params:.0f}M parameters, {time.time() - start:.1f}s)")
        except Exception as err:  # report all failures, not only the first
            print(f"  FAILED: {type(err).__name__}: {err}")
            failed.append(label)

    if failed:
        print(f"\nFailed: {', '.join(failed)}. Check your connection and run again.")
        sys.exit(1)

    if device == "cuda":
        import torch

        print(f"\nGPU memory used by weights: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    print("All models ready.")


if __name__ == "__main__":
    main()
