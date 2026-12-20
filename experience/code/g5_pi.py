"""Use the registered Pi0.5 arch with explicit parent normalization statistics."""

import os
from pathlib import Path

from agent_components import SEED, pi
from rpent.robots.components import pi05_vla_server

from g5_capacity import ROOT

NORM = Path(os.environ.get("PRAXIS_MODELS", ROOT / "models")) / Path(
    "RLinf-Pi05-LIBERO-130-fullshot-SFT/physical-intelligence/libero/norm_stats.json"
)
make_cfg = pi05_vla_server.build_model_cfg


def cfg_with_norm(model_path, emb_cfg):
    from omegaconf import OmegaConf

    cfg = make_cfg(model_path, emb_cfg)
    OmegaConf.update(cfg, "openpi_data.norm_stats_path", str(NORM), force_add=True)
    return cfg


pi05_vla_server.build_model_cfg = cfg_with_norm
if __name__ == "__main__":
    import numpy as np
    import torch

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    import sys

    assert sys.argv[1] == "pi"
    sys.argv.pop(1)
    pi()
