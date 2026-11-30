"""Load each pretrained model once per process. Heavy imports stay inside functions."""
from functools import lru_cache

import config


def get_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _from_pretrained(cls, name):
    """Use the local cache first (works offline); download only if missing."""
    try:
        return cls.from_pretrained(name, local_files_only=True)
    except (OSError, AttributeError):
        # transformers 4.51 raises AttributeError instead of OSError when the config
        # is cached but the weights are not
        return cls.from_pretrained(name)


def _load(model_cls, processor_cls, name):
    processor = _from_pretrained(processor_cls, name)
    model = _from_pretrained(model_cls, name).to(get_device()).eval()
    return processor, model


@lru_cache(maxsize=1)
def load_owlvit():
    from transformers import OwlViTForObjectDetection, OwlViTProcessor

    return _load(OwlViTForObjectDetection, OwlViTProcessor, config.OWL_MODEL)


@lru_cache(maxsize=1)
def load_sam():
    from transformers import SamModel, SamProcessor

    return _load(SamModel, SamProcessor, config.SAM_MODEL)


@lru_cache(maxsize=1)
def load_clip():
    from transformers import CLIPModel, CLIPProcessor

    return _load(CLIPModel, CLIPProcessor, config.CLIP_MODEL)


def load_all():
    load_owlvit()
    load_sam()
    load_clip()
