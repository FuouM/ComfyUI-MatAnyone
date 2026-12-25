"""
Loads the MatAnyone-E model from a checkpoint.
"""

from pathlib import Path

import torch
from omegaconf import OmegaConf, open_dict

from ..model.matanyone_e import MatAnyoneE


def get_matanyone_e_model(ckpt_path: str, device) -> MatAnyoneE:
    config_dir = Path(__file__).resolve().parent.parent / "config"
    model_cfg = OmegaConf.load(config_dir / "model" / "base.yaml")
    eval_cfg = OmegaConf.load(config_dir / "eval_matanyone_config.yaml")
    with open_dict(eval_cfg):
        # Hydra's own keys: the merge below does what its defaults list did
        eval_cfg.pop("defaults", None)
        eval_cfg.pop("hydra", None)
    cfg = OmegaConf.merge(eval_cfg, {"model": model_cfg})
    OmegaConf.resolve(cfg)
    with open_dict(cfg):
        cfg["weights"] = ckpt_path

    model = MatAnyoneE(cfg, single_object=True).to(device).eval()
    weights = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model
