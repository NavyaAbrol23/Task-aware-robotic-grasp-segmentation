"""Shared helpers: image loading, mask operations, PCA frame and drawing (RGB images)."""
import cv2
import numpy as np
from PIL import Image, ImageOps

import config


# ---------- images ----------
def resize_max(image, max_side=config.MAX_IMAGE_SIDE):
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return image
    size = (round(w * scale), round(h * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def read_image(path):
    """Full-size RGB array with phone EXIF rotation applied (as LabelMe displays it)."""
    with Image.open(path) as img:
        return np.array(ImageOps.exif_transpose(img).convert("RGB"))


def load_image(path):
    return resize_max(read_image(path))


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


# ---------- masks ----------
def mask_bbox(mask):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def keep_components(mask, min_ratio=1.0):
    """Keep blobs with area >= min_ratio * largest (1.0 keeps only the largest)."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros(mask.shape, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.nonzero(areas >= min_ratio * areas.max())[0] + 1
    return np.isin(labels, keep)


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def dice(a, b):
    total = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / total) if total else 0.0


def distance_inside(mask):
    """Distance of every mask pixel to the nearest background pixel."""
    padded = np.pad(mask.astype(np.uint8), 1)  # image border counts as background
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


# ---------- PCA frame ----------
def pca_frame(mask):
    """Principal axes of a mask. Returns centre, unit axes and robust length/width."""
    ys, xs = np.nonzero(mask)
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    centre = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - centre).T))
    major, minor = vectors[:, 1], vectors[:, 0]  # eigh sorts ascending
    t = (points - centre) @ major
    s = (points - centre) @ minor
    t_min, t_max = float(t.min()), float(t.max())
    length = max(t_max - t_min, 1.0)
    width = max(float(np.percentile(s, 98) - np.percentile(s, 2)), 1.0)
    return {"centre": centre, "major": major, "minor": minor,
            "t_min": t_min, "length": length, "width": width}


def axis_position(frame, mask):
    """Each mask pixel's position along the main axis, normalised to 0..1."""
    ys, xs = np.nonzero(mask)
    points = np.stack([xs, ys], axis=1) - frame["centre"]
    return (points @ frame["major"] - frame["t_min"]) / frame["length"]


# ---------- drawing ----------
def draw_box(image, box, label=""):
    out = image.copy()
    x0, y0, x1, y1 = map(int, box)
    thick = max(2, max(image.shape[:2]) // 300)
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 220, 0), thick)
    if label:
        cv2.putText(out, label, (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 220, 0), 2, cv2.LINE_AA)
    return out


def overlay_mask(image, mask, color=(30, 144, 255), alpha=0.5):
    out = image.copy()
    out[mask] = ((1 - alpha) * out[mask] + alpha * np.array(color)).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def overlay_heatmap(image, heatmap, mask, alpha=0.6):
    colors = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colors = cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)
    out = image.copy()
    out[mask] = ((1 - alpha) * image[mask] + alpha * colors[mask]).astype(np.uint8)
    return out


def draw_point(image, point):
    out = image.copy()
    radius = max(6, max(image.shape[:2]) // 80)
    centre = (int(point[0]), int(point[1]))
    cv2.circle(out, centre, radius, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(out, centre, radius - 3, (230, 20, 20), -1, cv2.LINE_AA)
    cv2.drawMarker(out, centre, (255, 255, 255), cv2.MARKER_CROSS, radius * 3, 2, cv2.LINE_AA)
    return out
