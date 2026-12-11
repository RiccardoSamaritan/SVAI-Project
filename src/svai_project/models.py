"""The MLP 8 -> 32 -> 32 -> 1 with min-max normalization as a fixed first linear layer.

The network takes features in real units (years, number of priors), so cells and
counterexamples stay readable. The output is a logit: "high risk" iff f(x) > 0.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from svai_project.data import FEATURES, RACE_IDX

N_IN = len(FEATURES)
HIDDEN = 32
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def normalization_layer(x_min: np.ndarray, x_max: np.ndarray) -> nn.Linear:
    """A frozen linear layer computing (x - min) / (max - min) per feature."""
    scale = 1.0 / np.maximum(x_max - x_min, 1e-12)
    layer = nn.Linear(N_IN, N_IN)
    with torch.no_grad():
        layer.weight.copy_(torch.diag(torch.tensor(scale, dtype=torch.float32)))
        layer.bias.copy_(torch.tensor(-x_min * scale, dtype=torch.float32))
    layer.requires_grad_(False)
    return layer


def make_mlp(x_min: np.ndarray, x_max: np.ndarray) -> nn.Sequential:
    """Layers: [0] normalization, [1] Linear 8->32, [3] Linear 32->32, [5] Linear 32->1."""
    return nn.Sequential(
        normalization_layer(x_min, x_max),
        nn.Linear(N_IN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, 1),
    )


def first_trainable(model: nn.Sequential) -> nn.Linear:
    return model[1]


def zero_race_weight(model: nn.Sequential) -> None:
    """Make the network ignore race (used for fB). Call after every optimizer step."""
    with torch.no_grad():
        first_trainable(model).weight[:, RACE_IDX] = 0.0


def save(model: nn.Sequential, name: str) -> Path:
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"{name}.pt"
    torch.save(model.state_dict(), path)
    return path


def load(name: str) -> nn.Sequential:
    """Rebuild the network from its state dict; the normalization weights come from the file."""
    model = make_mlp(np.zeros(N_IN), np.ones(N_IN))
    model.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt", weights_only=True))
    model[0].requires_grad_(False)
    return model.eval()
