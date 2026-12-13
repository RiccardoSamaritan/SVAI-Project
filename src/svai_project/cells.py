"""Step 5: cells, exhaustive enumeration and the sample of cells to verify.

Domain: the observed integer range of each feature; for P3 priors_count <= 37, so that
x + e_priors stays in the range used for normalization.

Two kinds of cell, both on a 10 x 10 grid of age and priors_count bands:
  grid cells (CELLS, `fixed` is None): the other features free over their whole range. These
      were the first design; the width scan (scan.py) showed they are far too wide to verify.
  candidate cells (`fixed` set): sex, the three juv_* counts and c_charge_degree fixed to one
      value each, 100 x 4,928 = 492,800 cells. For P3 race is fixed too (one box per race):
      a continuous race in [0, 1] makes the relaxation meaningless and blocks CROWN.

The enumeration (float64) is the reference for every candidate; float32, the precision of the
verifiers and of the ONNX files, is compared against it. Then a fixed rule (`sample`) draws the
cells to verify, stratified on the enumeration outcome: we evaluate the methods, so the sample is
balanced on purpose; how much of the domain is fair comes from the full enumeration instead.

Run `uv run python -m svai_project.cells`: writes results/candidates.pkl (all candidates),
results/sample.csv (the cells to verify) and results/enum.csv (their truth, one row per net).
Then `uv run python -m svai_project.cells --juv` builds the juv design (juvenile counts free) from
candidates.pkl: results/sample_juv.csv and results/enum_juv.csv.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from svai_project.compose import NON_SENSITIVE, build
from svai_project.data import FEATURES, ROOT, encode, load_filtered
from svai_project.models import load

ETA = 1e-4  # P3 holds iff gM(x) >= -ETA
# P1 (|d| <= tau, d = f(x, race=1) - f(x, race=0), logit units) is checked for every tau here.
# P2 asks only whether the decision flips; near the boundary it fails on almost every cell of fS
# and is borderline (f = 0 for both races) on fB, so it cannot rank the methods. The tau scan
# gives a graded answer. The grid spans max|d| over the sampled cells of fS (10%..max: 0.11..1.07).
TAUS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0)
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
DISCRETE = ["sex", "juv_fel_count", "juv_misd_count", "juv_other_count", "c_charge_degree"]
JUV = ["juv_fel_count", "juv_misd_count", "juv_other_count"]
DISC_LO = np.array([DOMAIN[n][0] for n in DISCRETE])
DISC_SIZES = tuple(DOMAIN[n][1] - DOMAIN[n][0] + 1 for n in DISCRETE)
N_DISC = int(np.prod(DISC_SIZES))  # 4,928 discrete combinations per band

# Sampling rule, fixed before the run. Strata are drawn in this order, without replacement.
SAMPLE_SEED = 0
NEAR = 0.25  # "near the decision boundary": some integer profile has |f| < NEAR (logit units)
QUOTAS = {"rare_juv": 10, "p3_viol": 25, "p2_viol": 25, "p2_near": 25, "clean": 15}


@dataclass(frozen=True)
class Cell:
    id: int
    age: tuple[int, int]
    priors: tuple[int, int]
    # values of DISCRETE; None = every discrete feature free; a None entry = that feature free
    fixed: tuple[int | None, ...] | None = None

    def box(self, prop: str, race: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Inclusive integer bounds of the composed network's input: h/d for P2 (7), gM for P3 (8)."""
        dom = dict(DOMAIN, age=self.age, priors_count=self.priors)
        if self.fixed is not None:
            dom.update({n: (v, v) for n, v in zip(DISCRETE, self.fixed) if v is not None})
        if prop == "P3":
            dom["priors_count"] = (self.priors[0], min(self.priors[1], P3_PRIORS_MAX))
            if race is not None:
                dom["race"] = (race, race)
            names = FEATURES
        else:
            names = [FEATURES[i] for i in NON_SENSITIVE]
        lo, hi = np.array([dom[n] for n in names], dtype=np.float64).T
        return lo, hi

    def boxes(self, prop: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """The boxes to verify: P3 on a candidate cell has one per race, everything else one."""
        if prop == "P3" and self.fixed is not None:
            return [self.box("P3", r) for r in (0, 1)]
        return [self.box(prop)]


def _bands(lo: int, hi: int) -> list[tuple[int, int]]:
    return [(int(b[0]), int(b[-1])) for b in np.array_split(np.arange(lo, hi + 1), N_BANDS)]


BANDS = [(a, p) for a in _bands(*DOMAIN["age"]) for p in _bands(*DOMAIN["priors_count"])]
CELLS = [Cell(i, a, p) for i, (a, p) in enumerate(BANDS)]
PILOT = [CELLS[(N_BANDS + 1) * i] for i in range(N_BANDS)]  # the diagonal: every age and priors band once


def candidate(cid: int) -> Cell:
    if int(cid) >= JUV_BASE:
        return juv_candidate(cid)
    band, k = divmod(int(cid), N_DISC)
    fixed = np.array(np.unravel_index(k, DISC_SIZES)) + DISC_LO
    return Cell(int(cid), *BANDS[band], fixed=tuple(int(v) for v in fixed))


# Cells with the juvenile counts free ("juv" design): sex and c_charge_degree fixed, the three
# juv_* counts over their whole range. 100 bands x 4 = 400 cells. Ids start at JUV_BASE so they
# never collide with the 2-D candidates (0 .. 492,799). The pilot (pilot_juv.py) and the width
# scan (scan.py) show these are the cells where the complete methods differ.
JUV_BASE = 1_000_000
BINARY = ["sex", "c_charge_degree"]
N_JUV = 4  # sex x c_charge_degree
JUV_SAMPLE_SEED = 0
# Sampling rule for the juv design, fixed before any run (strata drawn in this order).
# p3_viol: P3 violated by fS or fB; p1_mid: fS max|d| between the smallest and largest tau of
# JUV_TAUS, where P1 is neither trivially true nor trivially false; other: the rest.
JUV_TAUS = (0.1, 0.3, 1.0)
JUV_QUOTAS = {"p3_viol": 15, "p1_mid": 15, "other": 10}


def juv_candidate(cid: int) -> Cell:
    band, k = divmod(int(cid) - JUV_BASE, N_JUV)
    sex, charge = divmod(k, 2)
    fixed = tuple(sex if n == "sex" else charge if n == "c_charge_degree" else None for n in DISCRETE)
    return Cell(int(cid), *BANDS[band], fixed=fixed)


def juv_truth(cand: pd.DataFrame) -> pd.DataFrame:
    """Integer truth of the 400 juv cells, from the 2-D candidates: every column of candidates.pkl
    is a count (sum), a minimum or a maximum, so a juv cell is the union of its 2-D candidates."""
    c = cand.reset_index()
    band, k = np.divmod(c.cell.to_numpy(), N_DISC)
    fixed = np.array(np.unravel_index(k, DISC_SIZES)).T + DISC_LO
    sex, charge = fixed[:, DISCRETE.index("sex")], fixed[:, DISCRETE.index("c_charge_degree")]
    c["cell"] = JUV_BASE + band * N_JUV + sex * 2 + charge
    agg = {}
    for col in cand.columns:
        stat = col.split("_", 1)[1]
        agg[col] = ("sum" if stat.startswith(("p2_n", "p2_viol", "p3_n", "p3_viol"))
                    else "max" if stat in ("p2_margin", "d_max") else "min")
    return c.groupby("cell").agg(agg)


def juv_sample(jcand: pd.DataFrame) -> pd.DataFrame:
    """Draw the juv cells to verify: one stratum at a time, in JUV_QUOTAS order, uniformly within it."""
    rng = np.random.default_rng(JUV_SAMPLE_SEED)
    p3_viol = sum(jcand[f"{n}_p3_viol_r{r}"] for n in NETS for r in (0, 1)) > 0
    absd = np.maximum(jcand.fS_d_max.abs(), jcand.fS_d_min.abs())
    p1_mid = ~p3_viol & (absd > min(JUV_TAUS)) & (absd <= max(JUV_TAUS))
    pools = {"p3_viol": p3_viol, "p1_mid": p1_mid, "other": ~p3_viol & ~p1_mid}
    taken, rows = set(), []
    for stratum, n in JUV_QUOTAS.items():
        ids = [c for c in jcand.index[np.asarray(pools[stratum])] if c not in taken]
        if len(ids) < n:
            print(f"warning: stratum {stratum} has only {len(ids)} cells")
        pick = rng.choice(ids, size=min(n, len(ids)), replace=False)
        taken.update(pick)
        rows += [{"cell": int(c), "stratum": stratum, "pool": len(ids)} for c in sorted(pick)]
    # Interleave the strata (one cell of each in turn): run.py goes through the file in order, so
    # a run stopped early still covers every stratum.
    df = pd.DataFrame(rows)
    df["turn"] = df.groupby("stratum", sort=False).cumcount()
    order = {s: i for i, s in enumerate(JUV_QUOTAS)}
    return (df.assign(o=df.stratum.map(order)).sort_values(["turn", "o"])
            .drop(columns=["turn", "o"]).reset_index(drop=True))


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


def _disc_key(x: np.ndarray, names: list[str]) -> np.ndarray:
    cols = [names.index(n) for n in DISCRETE]
    return np.ravel_multi_index((x[:, cols] - DISC_LO).astype(int).T, DISC_SIZES)


def enumerate_band(nets: dict, band: int) -> tuple[pd.DataFrame, dict]:
    """Truth for the 4,928 candidates of one band, and the float32 error over the band."""
    cell = CELLS[band]
    x = grid(*cell.box("P2"))
    h32, h64 = _eval(nets, "h", x)
    p2 = pd.DataFrame({
        "key": _disc_key(x, [FEATURES[i] for i in NON_SENSITIVE]),
        "viol": (h64[:, 0] > 0) != (h64[:, 1] > 0),
        "margin": p2_margin(h64),
        "boundary": np.abs(h64).min(axis=1),
        "d": h64[:, 1] - h64[:, 0],
    }).groupby("key").agg(p2_n=("viol", "size"), p2_viol=("viol", "sum"), p2_margin=("margin", "max"),
                          p2_boundary=("boundary", "min"), d_min=("d", "min"), d_max=("d", "max"))

    x = grid(*cell.box("P3"))  # race 0 and 1
    g32, g64 = (y[:, 0] for y in _eval(nets, "gM", x))
    p3 = pd.DataFrame({"key": _disc_key(x, FEATURES), "race": x[:, FEATURES.index("race")].astype(int),
                       "viol": g64 < -ETA, "g": g64})
    p3 = p3.groupby(["key", "race"]).agg(n=("viol", "size"), viol=("viol", "sum"), gmin=("g", "min")).unstack("race")
    p3.columns = [f"p3_{s}_r{r}" for s, r in p3.columns]

    out = p2.join(p3)
    out.index = band * N_DISC + out.index
    err = {
        "h_err32": np.abs(h32 - h64).max(), "gM_err32": np.abs(g32 - g64).max(),
        "p2_dec_flips32": int(((h32 > 0) != (h64 > 0)).any(axis=1).sum()),
        "p3_flips32": int(((g32 < -ETA) != (g64 < -ETA)).sum()),
    }
    return out, err


def enumerate_all() -> pd.DataFrame:
    """One row per candidate cell (index: cell id), columns prefixed by net."""
    per_net = []
    for net in NETS:
        nets = composed(net)
        parts, errs = zip(*(enumerate_band(nets, b) for b in range(len(BANDS))))
        df = pd.concat(parts)
        e = pd.DataFrame(errs)
        print(f"{net}: P2 {df.p2_viol.sum():,} / {df.p2_n.sum():,} violating profiles; "
              f"P3 {(df.p3_viol_r0 + df.p3_viol_r1).sum():,} / {(df.p3_n_r0 + df.p3_n_r1).sum():,}; "
              f"max float32 error h {e.h_err32.max():.1e}, gM {e.gM_err32.max():.1e}; "
              f"float32 flips: P2 decisions {e.p2_dec_flips32.sum()}, P3 {e.p3_flips32.sum()}")
        per_net.append(df.add_prefix(f"{net}_"))
    out = pd.concat(per_net, axis=1)
    out.index.name = "cell"
    return out


def rare_juv(cells: pd.Index) -> np.ndarray:
    """Candidates whose juvenile counts include a value above the 99th percentile of the data."""
    X, _ = encode(load_filtered())
    p99 = np.array([np.percentile(X[:, FEATURES.index(n)], 99) for n in JUV])
    fixed = np.array(np.unravel_index(cells.to_numpy() % N_DISC, DISC_SIZES)).T + DISC_LO
    return (fixed[:, [DISCRETE.index(n) for n in JUV]] > p99).any(axis=1)


def sample(cand: pd.DataFrame) -> pd.DataFrame:
    """Draw the cells to verify: one stratum at a time, in QUOTAS order, uniformly within it."""
    rng = np.random.default_rng(SAMPLE_SEED)
    p3_viol = sum(cand[f"{n}_p3_viol_r{r}"] for n in NETS for r in (0, 1)) > 0
    rare = rare_juv(cand.index)
    pools = {
        "rare_juv": rare,
        "p3_viol": ~rare & p3_viol,
        "p2_viol": ~rare & (cand.fS_p2_viol > 0),
        "p2_near": ~rare & (cand.fS_p2_viol == 0) & (cand.fS_p2_boundary < NEAR),
        "clean": ~rare & (cand.fS_p2_viol == 0) & (cand.fS_p2_boundary >= NEAR) & ~p3_viol,
    }
    taken, rows = set(), []
    for stratum, n in QUOTAS.items():
        ids = [c for c in cand.index[np.asarray(pools[stratum])] if c not in taken]
        if len(ids) < n:
            print(f"warning: stratum {stratum} has only {len(ids)} cells")
        pick = rng.choice(ids, size=min(n, len(ids)), replace=False)
        taken.update(pick)
        rows += [{"cell": int(c), "stratum": stratum, "pool": len(ids)} for c in sorted(pick)]
    return pd.DataFrame(rows)


DESIGNS = {"2d": "", "juv": "_juv"}  # file suffix of each design: sample{s}.csv, enum{s}.csv, runs{s}.jsonl


def load_sample(design: str = "2d") -> list[Cell]:
    return [candidate(c) for c in pd.read_csv(RESULTS_DIR / f"sample{DESIGNS[design]}.csv").cell]


def truth(cand: pd.DataFrame, ids) -> pd.DataFrame:
    """Integer truth of the given cells, one row per (net, cell), in the columns analysis.py reads."""
    rows = []
    for net in NETS:
        c = cand.loc[ids].rename(columns=lambda s: s.removeprefix(f"{net}_"))
        rows.append(pd.DataFrame({
            "net": net, "cell": c.index, "p2_n": c.p2_n, "p2_viol": c.p2_viol, "p2_margin": c.p2_margin,
            "p2_boundary": c.p2_boundary, "d_min": c.d_min, "d_max": c.d_max,
            "p3_n": c.p3_n_r0 + c.p3_n_r1, "p3_viol": c.p3_viol_r0 + c.p3_viol_r1,
            "gM_min": np.minimum(c.p3_gmin_r0, c.p3_gmin_r1),
        }))
    return pd.concat(rows, ignore_index=True)


def main_juv() -> None:
    """The juv design: truth of the 400 cells from candidates.pkl, and the sample to verify."""
    path = RESULTS_DIR / "candidates.pkl"
    if not path.exists():
        raise SystemExit("results/candidates.pkl is missing: run `python -m svai_project.cells` first")
    jcand = juv_truth(pd.read_pickle(path))
    s = juv_sample(jcand)
    s.to_csv(RESULTS_DIR / "sample_juv.csv", index=False)
    truth(jcand, s.cell).to_csv(RESULTS_DIR / "enum_juv.csv", index=False)
    print(s.groupby("stratum", sort=False).agg(cells=("cell", "size"), pool=("pool", "first")).to_string())
    print(f"wrote sample_juv.csv and enum_juv.csv in {RESULTS_DIR}")


def main() -> None:
    import sys
    if "--juv" in sys.argv:
        return main_juv()
    RESULTS_DIR.mkdir(exist_ok=True)
    cand = enumerate_all()
    cand.to_pickle(RESULTS_DIR / "candidates.pkl")
    s = sample(cand)
    s.to_csv(RESULTS_DIR / "sample.csv", index=False)
    truth(cand, s.cell).to_csv(RESULTS_DIR / "enum.csv", index=False)
    print(s.groupby("stratum", sort=False).agg(cells=("cell", "size"), pool=("pool", "first")).to_string())
    print(f"wrote candidates.pkl ({len(cand):,} cells), sample.csv, enum.csv in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
