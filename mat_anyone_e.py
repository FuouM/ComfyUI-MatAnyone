"""
MatAnyone-E inference wrapper for ComfyUI.
"""

import os
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from .constants import ckpt_path_matanyone_e
from .mat_anyone2 import device, inference_matanyone2
from .src.matanyone_e.utils.fuse_encoders import fuse_encoders
from .src.matanyone_e.utils.get_default_model import get_matanyone_e_model

base_dir = Path(__file__).resolve().parent

# What upstream compiles
COMPILED_MODULES = (
    "pixel_encoder",
    "mask_decoder",
    "mask_encoder",
    "pix_feat_proj",
    "key_proj",
    "object_transformer",
    "object_summarizer",
    "pixel_fuser",
    "temp_sparity",
)


def compile_modules(model):
    # Keep the compiled kernels next to the node: they make the first run after a restart much shorter.
    # torch itself fills in a temp folder when inductor is imported, so replace that but not a user's choice.
    temp_dir = Path(tempfile.gettempdir())
    for var, name in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")):
        current = os.environ.get(var)
        if current is None or Path(current).is_relative_to(temp_dir):
            os.environ[var] = str(base_dir / ".cache" / name)
    for name in COMPILED_MODULES:
        setattr(model, name, torch.compile(getattr(model, name), dynamic=False))
    return model


@lru_cache(maxsize=None)
def get_matanyone_e_model_cached(compile_model: bool = False):
    """Loads MatAnyone-E from checkpoint (user must place matanyone_e.pth in checkpoint/)."""
    ckpt_path = base_dir / ckpt_path_matanyone_e
    if not ckpt_path.exists():
        raise FileNotFoundError(
            "MatAnyone-E checkpoint not found at %s. Download matanyone_e.pth from "
            "https://github.com/Shuyun-Wang/MatAnyone-E/releases/tag/v1.0.0 "
            "and place it in the checkpoint folder." % ckpt_path
        )
    # Folds the encoders' BatchNorm into their convolutions on CUDA; does nothing elsewhere
    model = fuse_encoders(get_matanyone_e_model(str(ckpt_path), device))
    return compile_modules(model) if compile_model else model


@torch.inference_mode()
def inference_matanyone_e(*args, **kwargs):
    """`inference_matanyone2` as upstream runs MatAnyone-E: under FP16 autocast on CUDA."""
    with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
        phas = inference_matanyone2(*args, **kwargs)
    return [pha.float() for pha in phas]
