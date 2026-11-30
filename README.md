# Task-aware affordance segmentation for robotic grasping (light version)

Input: an image and a task such as "pick up the screwdriver".
Output: object mask, best grasp region, affordance heatmap and a 2D grasp point.
No training: OWL-ViT (detection), SAM ViT-B (segmentation), CLIP ViT-B/32 (semantics),
plus hand-designed geometry priors.

## Results
28 image-task samples on 25 images. Details and limitations are in [REPORT.md](REPORT.md).

| Method | mIoU | Dice | Grasp-point accuracy |
|---|---|---|---|
| CLIP only | 0.292 | 0.364 | 0.500 |
| CLIP + geometry | 0.328 | 0.385 | 0.500 |

The 95% bootstrap interval for the mIoU difference includes zero, so this test does not show
a reliable improvement.

**Photos are not included** in this repository, nor are figures that show them. To run the
evaluation, supply your own images and annotations. The included annotations match the
original photos only. `report/report.tex` also needs those three example figures to compile.

An AI assistant (Claude) wrote the code and report draft, drafted the annotations and helped
analyse and adjust the scoring.

## Files
| File | Role |
|---|---|
| `setup_env.ps1`, `requirements.txt` | Environment (Windows, Python 3.11, CUDA 12.4 PyTorch) |
| `download_models.py` | Download and verify the three models into `models/` |
| `config.py`, `models.py` | Settings; each model loaded once and cached |
| `task_parser.py` | Task sentence to (action, object) |
| `detect.py` | OWL-ViT box |
| `segment.py` | SAM object mask and candidate parts |
| `score.py` | CLIP score, geometry score, fusion, heatmap, grasp point |
| `pipeline.py`, `utils.py` | Glue, timing, image and mask helpers |
| `sanity_test.py` | Full pipeline on one image |
| `eval.py` | Baseline vs ours |
| `app.py` | Gradio UI |
| `tests/test_logic.py` | Model-free tests |

## Run steps (PowerShell, from the project folder)

### 1. Install
```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```
The exact CUDA PyTorch command the script runs:
```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```
Verify (expect `2.6.0+cu124 True`):
```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 2. Logic tests (no models needed)
```powershell
.\.venv\Scripts\python.exe tests\test_logic.py
```

### 3. Models (roughly 1.5 to 2 GB, downloaded once from huggingface.co)
```powershell
.\.venv\Scripts\python.exe download_models.py
```

### 4. Sanity test
Put a photo in `data\images`, then:
```powershell
.\.venv\Scripts\python.exe sanity_test.py --task "pick up the screwdriver"
```
Open `outputs\sanity\ours\grasp.png`.

### 5. Demo UI
```powershell
.\.venv\Scripts\python.exe app.py
```

### 6. Annotate
LabelMe goes in its own environment so it cannot disturb the project packages.
```powershell
py -3.11 -m venv .venv-labelme
```
```powershell
.\.venv-labelme\Scripts\python.exe -m pip install labelme --cert "$PWD\.venv\ca-bundle.pem"
```
```powershell
.\.venv-labelme\Scripts\labelme.exe data\images --output data\annotations --labels grasp,object
```

| Label | Meaning |
|---|---|
| `grasp` | Region where the gripper should grasp (required) |
| `grasp_pick`, `grasp_pour`, `grasp_clean`, `grasp_cut`, `grasp_use` | Replaces `grasp` for that action only |
| `object` | Whole object outline (optional, gives object-mask IoU) |

Rules:
- One JSON per image with the same name (`mug1.jpg` and `mug1.json`).
- Several shapes with the same label are merged.
- Annotate **before** looking at any predictions, so the ground truth is unbiased.
- Draw the whole acceptable part (the full handle), not a small patch.

### 7. Task list
```powershell
.\.venv\Scripts\python.exe eval.py --init
```
Edit `data\annotations\tasks.csv`. One row is one test sample, so an image may have several rows.

```
image,task,subset
sd1.jpg,pick up the screwdriver,
mug1.jpg,pour from the mug,cluttered
mug1.jpg,pick up the mug,cluttered
hammer1.jpg,pick up the hammer,cluttered;occluded
```
`--init` only adds new images; it keeps the rows you edited. Close the file in Excel first.

### 8. Evaluate
```powershell
.\.venv\Scripts\python.exe eval.py --alpha-sweep
```
Outputs in `outputs\eval\`: `results.md`, `results.csv`, `per_image.csv`, `results_chart.png`,
`alpha_sweep.csv`/`.png`, and `vis\` (ground truth, baseline and ours side by side).

Metric definitions:
- **mIoU / Dice:** mean over samples, top-ranked part against the annotated grasp region.
- **grasp_acc:** fraction of samples whose grasp point lies inside that region.
- **latency_ms:** detection to grasp point for successful runs, models already loaded.
  The baseline is not charged for geometry.
- A detection or segmentation failure scores 0 and stays in the average.
- A bad annotation is printed as `SKIP` and left out. Check that none remain.

## Method in brief
1. OWL-ViT returns the highest-scoring box for the object name.
2. SAM segments the object from the box. Point prompts give candidate parts, extended with
   "object minus part" regions and, if fewer than 3 SAM-based parts exist, PCA-axis slices.
3. Semantic score: CLIP similarity of each faded, square part crop to task prompts.
4. Geometry score: weighted tip distance, thickness, axis position and (for cleaning)
   upper-region cue. Weights are in `TASK_RULES` in `score.py`.
5. `final = alpha * semantic + (1 - alpha) * geometry`.
6. The grasp point is the centroid of the top part, moved onto the mask if it falls in a hole.

Baseline and ours use the same box, mask, candidate parts and prompts. Only the geometry
term differs, so the comparison isolates its effect.

## Troubleshooting
| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is False | Rerun `setup_env.ps1`; check `torch.__version__` ends in `+cu124` |
| Certificate errors | Rerun `setup_env.ps1`; run scripts with `.venv` Python |
| "No object detected" | Use a plainer noun, or the object override box / `--object` |
| Wrong object parsed | Rephrase as "verb the object", or override |
| Out of memory | Close other GPU programs; lower `MAX_IMAGE_SIDE` or `POINT_BATCH` in `config.py` |
| Annotation size mismatch | Re-annotate that photo; do not resize it after annotating |
