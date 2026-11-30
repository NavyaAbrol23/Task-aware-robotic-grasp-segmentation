"""Central settings. Imported before transformers so the cache path and TLS fix apply."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
IMAGES_DIR = ROOT / "data" / "images"
ANNOTATIONS_DIR = ROOT / "data" / "annotations"
OUTPUTS_DIR = ROOT / "outputs"

# Keep model downloads inside the project (must be set before huggingface_hub is imported)
os.environ.setdefault("HF_HOME", str(MODELS_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Let Python trust the Windows certificate store (antivirus HTTPS scanning)
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

OWL_MODEL = "google/owlvit-base-patch32"
SAM_MODEL = "facebook/sam-vit-base"
CLIP_MODEL = "openai/clip-vit-base-patch32"

MAX_IMAGE_SIDE = 1024          # larger photos are downscaled for speed

# Detection
DETECT_MIN_SCORE = 0.02        # below this we report "object not found"
DETECT_LOW_CONFIDENCE = 0.10   # below this we keep the box but warn

# Segmentation
MIN_OBJECT_PIXELS = 200
PART_GRID = 12                 # grid resolution inside the box
MAX_POINT_PROMPTS = 32
POINT_BATCH = 16
PART_MIN_SCORE = 0.70          # SAM predicted IoU
PART_MIN_AREA = 0.04           # fraction of object area
PART_MAX_AREA = 0.85
PART_NMS_IOU = 0.75
MIN_PARTS = 3                  # fewer SAM parts than this -> add PCA-axis slices
MAX_PARTS = 14

# Scoring
DEFAULT_ALPHA = 0.3            # final = alpha * semantic + (1 - alpha) * geometry
BASELINE_ALPHA = 1.0           # CLIP only
