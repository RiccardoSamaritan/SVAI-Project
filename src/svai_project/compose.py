"""Self-composed networks: two copies of f with the same weights that read the same input x.

    h(x)  = [f(x, race=0), f(x, race=1)]   input: 7 non-sensitive features   (P2)
    d(x)  = f(x, race=1) - f(x, race=0)    input: 7 non-sensitive features   (P1, encoding comparison)
    gM(x) = f(x + e_p) - f(x)              input: all 8 features             (P3)

Frozen linear layers set race and add 1 to priors_count, so the graph has only Linear, ReLU,
Concat and Sub nodes. ONNX, auto_LiRPA and alpha,beta-CROWN support all four.

Run `uv run python -m svai_project.compose` to export the 6 ONNX files to models/.
"""
from pathlib import Path

import onnx
import torch
import torch.nn as nn

from svai_project.data import FEATURES, PRIORS_IDX, RACE_IDX
from svai_project.models import MODELS_DIR, load

N_FULL = len(FEATURES)
NON_SENSITIVE = [i for i in range(N_FULL) if i != RACE_IDX]
N_NON_SENSITIVE = len(NON_SENSITIVE)


def _frozen(module: nn.Module) -> nn.Module:
    module.requires_grad_(False)
    return module.eval()


def insert_race(race: float) -> nn.Linear:
    """Linear 7 -> 8: scatter the non-sensitive features into their slots, race as a constant bias."""
    layer = nn.Linear(N_NON_SENSITIVE, N_FULL)
    with torch.no_grad():
        layer.weight.zero_()
        for k, i in enumerate(NON_SENSITIVE):
            layer.weight[i, k] = 1.0
        layer.bias.zero_()
        layer.bias[RACE_IDX] = race
    return _frozen(layer)


def shift_priors(step: float = 1.0) -> nn.Linear:
    """Linear 8 -> 8: identity plus `step` on priors_count."""
    layer = nn.Linear(N_FULL, N_FULL)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(N_FULL))
        layer.bias.zero_()
        layer.bias[PRIORS_IDX] = step
    return _frozen(layer)


class RacePair(nn.Module):
    """h(x) = [f(x, 0), f(x, 1)] on the 7 non-sensitive features."""

    def __init__(self, f: nn.Module):
        super().__init__()
        self.f = _frozen(f)
        self.race0 = insert_race(0.0)
        self.race1 = insert_race(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.f(self.race0(x)), self.f(self.race1(x))], dim=1)


class RaceDiff(nn.Module):
    """d(x) = f(x, 1) - f(x, 0) on the 7 non-sensitive features."""

    def __init__(self, f: nn.Module):
        super().__init__()
        self.f = _frozen(f)
        self.race0 = insert_race(0.0)
        self.race1 = insert_race(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(self.race1(x)) - self.f(self.race0(x))


class PriorsDiff(nn.Module):
    """gM(x) = f(x + e_p) - f(x) on all 8 features."""

    def __init__(self, f: nn.Module):
        super().__init__()
        self.f = _frozen(f)
        self.shift = shift_priors(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(self.shift(x)) - self.f(x)


def copies(kind: str) -> list[nn.Linear]:
    """Input maps of the two copies of f inside `kind`: copy k computes f(copies(kind)[k](x))."""
    if kind == "gM":
        return [shift_priors(0.0), shift_priors(1.0)]
    return [insert_race(0.0), insert_race(1.0)]


BUILDERS = {"h": RacePair, "d": RaceDiff, "gM": PriorsDiff}
N_INPUTS = {"h": N_NON_SENSITIVE, "d": N_NON_SENSITIVE, "gM": N_FULL}


def build(f: nn.Module, kind: str) -> nn.Module:
    """Build the composed network `kind` (h, d or gM) from f."""
    return _frozen(BUILDERS[kind](f))


def export_onnx(module: nn.Module, path: Path, n_inputs: int) -> Path:
    torch.onnx.export(
        module,
        torch.zeros(1, n_inputs),
        path,
        input_names=["x"],
        output_names=["y"],
        dynamo=False,
    )
    _drop_identities(path)
    return path


def _drop_identities(path: Path) -> None:
    """The exporter merges identical weights (race0 and race1 share theirs) behind Identity nodes,
    which onnx2pytorch (used by alpha,beta-CROWN) cannot load: read the initializer directly."""
    model = onnx.load(path)
    graph = model.graph
    alias = {n.output[0]: n.input[0] for n in graph.node if n.op_type == "Identity"}
    keep = [n for n in graph.node if n.op_type != "Identity"]
    for n in keep:
        for i, name in enumerate(n.input):
            while name in alias:
                name = alias[name]
            n.input[i] = name
    del graph.node[:]
    graph.node.extend(keep)
    assert not {o.name for o in graph.output} & alias.keys()
    onnx.checker.check_model(model)
    onnx.save(model, path)


def onnx_path(model_name: str, kind: str) -> Path:
    return MODELS_DIR / f"{model_name}_{kind}.onnx"


def main() -> None:
    for model_name in ["fS", "fB"]:
        f = load(model_name)
        for kind in BUILDERS:
            path = export_onnx(build(f, kind), onnx_path(model_name, kind), N_INPUTS[kind])
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
