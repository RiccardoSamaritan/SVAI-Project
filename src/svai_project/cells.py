"""Step 5: the 100 cells and the exhaustive enumeration of P2 and P3 on integer profiles.

A cell fixes an age band and a priors_count band (10 x 10 grid, bands of near-equal width);
the other features range over their whole observed domain. P2 lives on the 7 non-sensitive
features (h sets race); P3 on all 8, with priors_count <= 37 so that x + e_priors stays in the
observed range (priors_count = 38 + 1 would be outside the range used for normalization).

The enumeration is the reference: float64 decides what is a violation, float32 (the precision
of the verifiers and of the ONNX files) is compared against it.

Run `uv run python -m svai_project.cells` to write results/enum.csv.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from svai_project.compose import NON_SENSITIVE, build
from svai_project.data import FEATURES, ROOT
from svai_project.models import load

ETA = 1e-4  # P3 holds iff gM(x) >= -ETA
RESULTS_DIR = ROOT / "results"
NETS = ["fS", "fB"]

# Observed integer range of each feature after the ProPublica filter (inclusive).
DOMAIN = {
    "age": (18, 80),
    "sex": (0, 1),
    "race": (0, 1),
    "priors_count": (0, 38),
    "juv_fel_count": (0, 10),
    "juv_misd_count": (0, 13),
    "juv_other_count": (0, 7),
    "c_charge_degree": (0, 1),
}
P3_PRIORS_MAX = 37
N_BANDS = 10


@dataclass(frozen=True)
class Cell:
    id: int
    age: tuple[int, int]
    priors: tuple[int, int]

    def box(self, prop: str) -> tuple[np.ndarray, np.ndarray]:
        """Inclusive integer bounds of the composed network's input: h/d for P2 (7), gM for P3 (8)."""
        dom = dict(DOMAIN, age=self.age, priors_count=self.priors)
        if prop == "P3":
            dom["priors_count"] = (self.priors[0], min(self.priors[1], P3_PRIORS_MAX))
            names = FEATURES
        else:
            names = [FEATURES[i] for i in NON_SENSITIVE]
        lo, hi = np.array([dom[n] for n in names], dtype=np.float64).T
        return lo, hi


def _bands(lo: int, hi: int) -> list[tuple[int, int]]:
    return [(int(b[0]), int(b[-1])) for b in np.array_split(np.arange(lo, hi + 1), N_BANDS)]


CELLS = [
    Cell(N_BANDS * i + j, age, priors)
    for i, age in enumerate(_bands(*DOMAIN["age"]))
    for j, priors in enumerate(_bands(*DOMAIN["priors_count"]))
]
PILOT = [CELLS[(N_BANDS + 1) * i] for i in range(N_BANDS)]  # the diagonal: every age and priors band once


def grid(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """All integer points of the box [lo, hi], one per row."""
    axes = [np.arange(a, b + 1) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))


def p2_margin(y: np.ndarray) -> np.ndarray:
    """> 0 iff the two decisions differ (y = [f(x,0), f(x,1)]); its size is the distance from agreement."""
    y0, y1 = y[..., 0], y[..., 1]
    return np.maximum(np.minimum(y0, -y1), np.minimum(-y0, y1))


def _eval(nets: dict, kind: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        y32 = nets[kind, 32](torch.from_numpy(x.astype(np.float32))).numpy().astype(np.float64)
        y64 = nets[kind, 64](torch.from_numpy(x)).numpy()
    return y32, y64


def composed(net: str) -> dict:
    """h and gM of `net` in float32 and float64 (separate copies: .double() works in place)."""
    return {(k, p): (build(load(net), k) if p == 32 else build(load(net), k).double())
            for k in ("h", "gM") for p in (32, 64)}


def enumerate_cell(nets: dict, cell: Cell) -> dict:
    h32, h64 = _eval(nets, "h", grid(*cell.box("P2")))
    g32, g64 = _eval(nets, "gM", grid(*cell.box("P3")))
    g32, g64 = g32[:, 0], g64[:, 0]
    dec32, dec64 = h32 > 0, h64 > 0
    d64 = h64[:, 1] - h64[:, 0]
    return {
        "cell": cell.id, "age_lo": cell.age[0], "age_hi": cell.age[1],
        "priors_lo": cell.priors[0], "priors_hi": cell.priors[1],
        # P2: violation iff the decisions for race 0 and race 1 differ.
        "p2_n": len(h64),
        "p2_viol": int((dec64[:, 0] != dec64[:, 1]).sum()),
        "p2_viol32": int((dec32[:, 0] != dec32[:, 1]).sum()),
        "p2_margin": p2_margin(h64).max(),
        "d_min": d64.min(), "d_max": d64.max(),
        "h_err32": np.abs(h32 - h64).max(),
        "p2_dec_flips32": int((dec32 != dec64).any(axis=1).sum()),
        # P3: violation iff gM < -ETA.
        "p3_n": len(g64),
        "p3_viol": int((g64 < -ETA).sum()),
        "p3_viol32": int((g32 < -ETA).sum()),
        "gM_min": g64.min(),
        "gM_err32": np.abs(g32 - g64).max(),
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for net in NETS:
        nets = composed(net)
        rows += [{"net": net, **enumerate_cell(nets, c)} for c in CELLS]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "enum.csv", index=False)
    for net, g in df.groupby("net", sort=False):
        print(f"{net}: P2 {g.p2_viol.sum():,} / {g.p2_n.sum():,} violating profiles in "
              f"{(g.p2_viol > 0).sum()} cells (float32: {g.p2_viol32.sum():,}); "
              f"P3 {g.p3_viol.sum():,} / {g.p3_n.sum():,} in {(g.p3_viol > 0).sum()} cells "
              f"(float32: {g.p3_viol32.sum():,}), min gM {g.gM_min.min():.3e}; "
              f"max float32 error h {g.h_err32.max():.1e}, gM {g.gM_err32.max():.1e}, "
              f"decision flips {g.p2_dec_flips32.sum()}")
    print(f"wrote {RESULTS_DIR / 'enum.csv'}")


if __name__ == "__main__":
    main()
