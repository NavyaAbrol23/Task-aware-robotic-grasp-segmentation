"""OWL-ViT open-vocabulary detection of the object named in the task."""
from dataclasses import dataclass

from PIL import Image

import config
import models


@dataclass
class Detection:
    box: list      # [x0, y0, x1, y1] in pixels
    score: float

    @property
    def low_confidence(self):
        return self.score < config.DETECT_LOW_CONFIDENCE


def detect(image, obj):
    """Return the best box for `obj` in an RGB array, or None if nothing is found."""
    import torch

    processor, model = models.load_owlvit()
    queries = [[f"a photo of a {obj}", f"a {obj}"]]
    inputs = processor(text=queries, images=Image.fromarray(image), return_tensors="pt",
                       truncation=True).to(model.device)
    with torch.inference_mode():
        outputs = model(**inputs)

    height, width = image.shape[:2]
    result = processor.image_processor.post_process_object_detection(
        outputs, threshold=config.DETECT_MIN_SCORE,
        target_sizes=torch.tensor([[height, width]], device=model.device))[0]
    if len(result["scores"]) == 0:
        return None

    best = int(result["scores"].argmax())
    x0, y0, x1, y1 = result["boxes"][best].tolist()
    box = [max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1)]
    if box[2] - box[0] < 4 or box[3] - box[1] < 4:
        return None
    return Detection(box=box, score=float(result["scores"][best]))
