"""
MatAnyone-E inference wrapper for ComfyUI.
"""

from pathlib import Path

import torch

from .constants import ckpt_path_matanyone_e
from .mat_anyone2 import device, inference_matanyone2
from .src.matanyone_e.utils.fuse_encoders import fuse_encoders
from .src.matanyone_e.utils.get_default_model import get_matanyone_e_model

base_dir = Path(__file__).resolve().parent


def get_matanyone_e_model_cached():
    """Loads MatAnyone-E from checkpoint (user must place matanyone_e.pth in checkpoint/)."""
    ckpt_path = base_dir / ckpt_path_matanyone_e
    if not ckpt_path.exists():
        raise FileNotFoundError(
            "MatAnyone-E checkpoint not found at %s. Download matanyone_e.pth from "
            "https://github.com/Shuyun-Wang/MatAnyone-E/releases/tag/v1.0.0 "
            "and place it in the checkpoint folder." % ckpt_path
        )
    # Folds the encoders' BatchNorm into their convolutions on CUDA; does nothing elsewhere
    return fuse_encoders(get_matanyone_e_model(str(ckpt_path), device))


@torch.inference_mode()
def inference_matanyone_e(*args, **kwargs):
    """`inference_matanyone2` as upstream runs MatAnyone-E: under FP16 autocast on CUDA."""
    with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
        phas = inference_matanyone2(*args, **kwargs)
    return [pha.float() for pha in phas]
