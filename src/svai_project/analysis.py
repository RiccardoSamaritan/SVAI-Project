"""Step 10: tables from results/enum.csv and results/runs.jsonl.

  q1        (Q1)      is the network fair? P2 on real people: rows of the data whose decision flips when
                      only race is flipped, per group, and the flipping integer profiles of the domain
  p1_scan   (Q1, Q3)  P1 (|d| <= tau) at every tau of cells.TAUS, the main property for comparing the
                      methods. lirpa and MILP from their d bounds; abcrown-P1 and split from their own runs
  outcomes  (Q2, Q3)  verified / falsified / unknown per method for P2 and P3, against the integer truth
  losses    (Q3)      bound loss of each method: total = integer min - method lower bound,
                      split by the MILP (when optimal) into method-vs-continuous and continuous-vs-integer
  times               seconds per cell and property
  proxy     (Q4)      fS vs fB: accuracy, FPR, FNR per race group on the test set, and the violating
                      profiles of the whole domain (all candidate cells); written to proxy.csv
  people    (Q1, Q2)  one row per real person: logit change when race flips, and with one more prior
  p3_by_juv (Q2)      P3 violations of the whole domain by the largest juvenile count of the profile
  bands     (Q1, Q2)  per age x priors band: flipping (P2) and violating (P3) profiles per net, and
                      the rows of the data in the band; written to bands.csv (needs candidates.pkl)

Run `uv run python -m svai_project.analysis`; the tables are also written to results/*.csv.
"""
import numpy as np
import pandas as pd
import torch

from svai_project.bounds import METHODS as LIRPA
from svai_project.cells import (BANDS, DESIGNS, DISC_LO, DISC_SIZES, DISCRETE, ETA, JUV, JUV_TAUS, N_DISC, NETS,
                                P3_PRIORS_MAX, RESULTS_DIR, TAUS, rare_juv)
from svai_project.cex import TOL
from svai_project.data import FEATURES, PRIORS_IDX, RACE_IDX, encode, load_filtered, load_split
from svai_project.models import load
from svai_project.train import metrics

pd.set_option("display.width", 200, "display.max_columns", 30)


def outcomes(runs: pd.DataFrame, enum: pd.DataFrame) -> pd.DataFrame:
    df = runs.merge(enum[["net", "cell", "p2_viol", "p3_viol"]], on=["net", "cell"])
    out = []
    for p in ("p2", "p3"):
        g = df.assign(prop=p.upper(), status=df[f"{p}_status"], unsafe=df[f"{p}_viol"] > 0)
        g = g[g.status.notna()]  # rows of methods that did not run this property (abcrown-P1)
        out.append(g.groupby(["prop", "net", "method", "encoding"]).apply(lambda s: pd.Series({
            "cells": len(s),
            "unsafe_cells": s.unsafe.sum(),  # integer truth
            "verified": (s.status == "verified").sum(),
            "falsified": (s.status == "falsified").sum(),
            "borderline": (s.status == "borderline").sum(),
            "spurious": (s.status == "spurious").sum(),  # the verifier's counterexample is not one
            "unknown": (s.status == "unknown").sum(),
            # Must be 0: a verified cell with an integer violation means an unsound result.
            "verified_but_unsafe": ((s.status == "verified") & s.unsafe).sum(),
            # Continuous counterexample on an integer-safe cell: the relaxation, not the method.
            "falsified_but_int_safe": ((s.status == "falsified") & ~s.unsafe).sum(),
        }), include_groups=False))
    return pd.concat(out).reset_index()


def _p1_status(r: pd.Series, tau: float) -> str:
    col = f"p1_t{tau:g}_status"
    if col in r and isinstance(r[col], str):
        return r[col]
    proven = np.max([-r.get("d_lb", np.nan), r.get("d_ub", np.nan)])  # NaN if the method has no d bounds
    if r.method in LIRPA:
        return "verified" if proven <= tau else "unknown"
    if r.method.startswith("MILP"):
        if np.nanmax([r.get("d_max_t", np.nan), r.get("d_min_t", np.nan), -np.inf]) > tau + TOL:  # found |d| > tau
            return "falsified"
        if proven <= tau:
            return "verified"
        return "borderline" if proven <= tau + TOL else "unknown"
    return "n/a"  # e.g. abcrown rows, which only ran P2 and P3


def p1_scan(runs: pd.DataFrame, enum: pd.DataFrame, taus=TAUS) -> pd.DataFrame:
    df = runs.merge(enum[["net", "cell", "d_min", "d_max"]], on=["net", "cell"])
    absd = np.maximum(df.d_max.abs(), df.d_min.abs())  # integer truth: max |d| over the cell
    out = []
    for tau in taus:
        g = df.assign(tau=tau, status=df.apply(_p1_status, axis=1, tau=tau), unsafe=absd > tau)
        g = g[g.status != "n/a"]
        out.append(g.groupby(["tau", "net", "method", "encoding"]).apply(lambda s: pd.Series({
            "cells": len(s),
            "unsafe_cells": s.unsafe.sum(),
            "verified": (s.status == "verified").sum(),
            "falsified": (s.status == "falsified").sum(),
            "borderline": (s.status == "borderline").sum(),
            "spurious": (s.status == "spurious").sum(),
            "unknown": (s.status == "unknown").sum(),
            "verified_but_unsafe": ((s.status == "verified") & s.unsafe).sum(),  # must be 0
            "falsified_but_int_safe": ((s.status == "falsified") & ~s.unsafe).sum(),
        }), include_groups=False))
    return pd.concat(out).reset_index()


def losses(runs: pd.DataFrame, enum: pd.DataFrame) -> pd.DataFrame:
    df = runs.merge(enum[["net", "cell", "d_min", "d_max", "gM_min"]], on=["net", "cell"])
    milp = runs[runs.method == "MILP"]
    if len(milp):  # continuous optimum, only where HiGHS proved it
        ok = milp.filter(like="_status").eq("optimal")
        milp = milp.assign(
            cont_d_min=(-milp.d_min_t).where(ok.d_min_status), cont_d_max=milp.d_max_t.where(ok.d_max_status),
            cont_gM_min=(-milp.gM_min_t).where(ok.gM_min_status))
        df = df.merge(milp[["net", "cell", "cont_d_min", "cont_d_max", "cont_gM_min"]], on=["net", "cell"], how="left")
    rows = df.assign(
        d_width=df.d_ub - df.d_lb,
        d_width_exact_int=df.d_max - df.d_min,
        gM_loss_total=df.gM_min - df.gM_lb,
    )
    if "cont_gM_min" in rows:
        rows["gM_loss_method"] = rows.cont_gM_min - rows.gM_lb
        rows["gM_loss_integer"] = rows.gM_min - rows.cont_gM_min
    cols = [c for c in rows if c.startswith(("d_width", "gM_loss"))]
    return rows.groupby(["net", "method", "encoding"])[cols].mean().reset_index()


def times(runs: pd.DataFrame) -> pd.DataFrame:
    """Wall-clock seconds per property. P1: lirpa and MILP once for every tau (from d), abcrown-P1
    and split once per tau (p1_t{tau}_time)."""
    cols = [c for c in runs if c.endswith("_time") and c[:2] in ("p1", "p2", "p3")]
    t = runs.melt(id_vars=["net", "method", "encoding"], value_vars=cols,
                  var_name="prop", value_name="seconds").dropna()
    t["prop"] = t.prop.str[:2].str.upper()
    return t.groupby(["prop", "method", "encoding"]).seconds.describe()[["count", "50%", "mean", "max"]].reset_index()


def q1() -> pd.DataFrame:
    """P2 on real people: for every row of the filtered data (5,278), does the decision change when
    only race is flipped? Exact (float64), no verifier needed. One row per (net, group), plus the
    integer profiles of the whole domain that flip, from the enumeration, when candidates.pkl exists."""
    X, _ = encode(load_filtered())
    cand_path = RESULTS_DIR / "candidates.pkl"
    cand = pd.read_pickle(cand_path) if cand_path.exists() else None
    rows = []
    for net in NETS:
        f = load(net).double()
        x0, x1 = X.astype(np.float64), X.astype(np.float64)
        x0[:, RACE_IDX], x1[:, RACE_IDX] = 0, 1
        with torch.no_grad():
            y0, y1 = (f(torch.from_numpy(x))[:, 0].numpy() for x in (x0, x1))
        flip, d = (y0 > 0) != (y1 > 0), y1 - y0
        for label, m in [("all", np.ones(len(X), bool)), ("African-American", X[:, RACE_IDX] == 1),
                         ("Caucasian", X[:, RACE_IDX] == 0)]:
            row = {"net": net, "group": label, "rows": int(m.sum()), "flips": int(flip[m].sum()),
                   "flip_rate": flip[m].mean(),
                   # direction: does being African-American raise the decision to "high risk"?
                   "flips_to_high_if_AA": int((flip & (y1 > 0))[m].sum()),
                   "max_abs_d": np.abs(d[m]).max(), "mean_d": d[m].mean()}
            if cand is not None and label == "all":
                v = cand[f"{net}_p2_viol"]
                row |= {"domain_profiles": int(cand[f"{net}_p2_n"].sum()), "domain_flips": int(v.sum()),
                        "domain_cells_with_flips": int((v > 0).sum()), "domain_cells": len(cand)}
            rows.append(row)
    return pd.DataFrame(rows)


def juv_plausible(cells: pd.Index) -> np.ndarray:
    """2-D candidates whose three juvenile counts are all within the 99th percentile of the data
    (cells.rare_juv is the complement): the profiles that resemble real people."""
    return ~rare_juv(cells)


def bands() -> pd.DataFrame | None:
    """Q1 and Q2 on the map: for each age band x priors band (the 10 x 10 grid of cells.BANDS),
    the integer profiles that flip under P2 and violate P3, per net, summed over every discrete
    combination of the band (from candidates.pkl), and the rows of the data that fall in the band.
    *_plaus columns: only the profiles whose juvenile counts are within the data's 99th percentile;
    *_r0 / *_r1: P3 on the race 0 (Caucasian) / race 1 (African-American) boxes."""
    path = RESULTS_DIR / "candidates.pkl"
    if not path.exists():
        print("candidates.pkl missing (run `python -m svai_project.cells`): skipping bands.csv")
        return None
    cand = pd.read_pickle(path)
    band = cand.index.to_numpy() // N_DISC
    plausible = juv_plausible(cand.index)
    cols = {}
    for net in NETS:
        p3 = cand[f"{net}_p3_viol_r0"] + cand[f"{net}_p3_viol_r1"]
        p3n = cand[f"{net}_p3_n_r0"] + cand[f"{net}_p3_n_r1"]
        cols |= {f"{net}_p2_viol": cand[f"{net}_p2_viol"], f"{net}_p2_n": cand[f"{net}_p2_n"],
                 f"{net}_p3_viol": p3, f"{net}_p3_n": p3n,
                 # profiles whose juvenile counts are all within the data's 99th percentile
                 f"{net}_p3_viol_plaus": p3.where(plausible, 0), f"{net}_p3_n_plaus": p3n.where(plausible, 0)}
        for r in (0, 1):  # race 0 = Caucasian, 1 = African-American
            v = cand[f"{net}_p3_viol_r{r}"]
            cols |= {f"{net}_p3_viol_r{r}": v, f"{net}_p3_viol_plaus_r{r}": v.where(plausible, 0)}
    out = pd.DataFrame(cols).groupby(band).sum()
    X, _ = encode(load_filtered())
    age, pri = X[:, FEATURES.index("age")], X[:, FEATURES.index("priors_count")]
    rows = []
    for b, ((a0, a1), (p0, p1)) in enumerate(BANDS):
        rows.append({"band": b, "age_lo": a0, "age_hi": a1, "priors_lo": p0, "priors_hi": p1,
                     "data_rows": int(((age >= a0) & (age <= a1) & (pri >= p0) & (pri <= p1)).sum())})
    return pd.DataFrame(rows).join(out, on="band")


def real_p3(model, X: np.ndarray) -> tuple[int, float]:
    """P3 on real people (priors <= 37): rows where one more prior lowers the logit by more than
    ETA, and the smallest jump gM over the rows (float64)."""
    f = model.double()
    x = X[X[:, PRIORS_IDX] <= P3_PRIORS_MAX].astype(np.float64)
    x1 = x.copy()
    x1[:, PRIORS_IDX] += 1
    with torch.no_grad():
        g = (f(torch.from_numpy(x1)) - f(torch.from_numpy(x)))[:, 0].numpy()
    return int((g < -ETA).sum()), float(g.min())


def people() -> pd.DataFrame:
    """One row per real person (5,278): race, and for each net the change of the logit when only
    race is flipped (d = f(race 1) - f(race 0)) and when one prior is added (gM, NaN if priors > 37).
    Exact, float64, no verifier."""
    X, _ = encode(load_filtered())
    X = X.astype(np.float64)
    out = pd.DataFrame({"race": X[:, RACE_IDX].astype(int), "priors_count": X[:, PRIORS_IDX]})
    x0, x1, xp = X.copy(), X.copy(), X.copy()
    x0[:, RACE_IDX], x1[:, RACE_IDX] = 0, 1
    xp[:, PRIORS_IDX] += 1
    for net in NETS:
        f = load(net).double()
        with torch.no_grad():
            y, y0, y1, yp = (f(torch.from_numpy(a))[:, 0].numpy() for a in (X, x0, x1, xp))
        out[f"{net}_logit"] = y
        out[f"{net}_d"] = y1 - y0
        out[f"{net}_flip"] = (y0 > 0) != (y1 > 0)
        out[f"{net}_gM"] = np.where(X[:, PRIORS_IDX] <= P3_PRIORS_MAX, yp - y, np.nan)
    return out


def p3_by_juv() -> pd.DataFrame | None:
    """P3 violations over the whole domain by the largest juvenile count of the profile (0 .. 13),
    per net: where, in the juvenile counts, monotonicity breaks (from candidates.pkl)."""
    path = RESULTS_DIR / "candidates.pkl"
    if not path.exists():
        return None
    cand = pd.read_pickle(path)
    fixed = np.array(np.unravel_index(cand.index.to_numpy() % N_DISC, DISC_SIZES)).T + DISC_LO
    juv_max = fixed[:, [DISCRETE.index(n) for n in JUV]].max(axis=1)
    cols = {}
    for net in NETS:
        cols[f"{net}_p3_viol"] = (cand[f"{net}_p3_viol_r0"] + cand[f"{net}_p3_viol_r1"]).to_numpy()
        cols[f"{net}_p3_n"] = (cand[f"{net}_p3_n_r0"] + cand[f"{net}_p3_n_r1"]).to_numpy()
    df = pd.DataFrame(cols).groupby(juv_max).sum()
    df.index.name = "juv_max"
    X, _ = encode(load_filtered())
    data_max = X[:, [FEATURES.index(n) for n in JUV]].max(axis=1)
    df["data_rows"] = [int((data_max == k).sum()) for k in df.index]
    return df.reset_index()


def proxy() -> pd.DataFrame:
    """Q4, fS vs fB: test-set accuracy, FPR, FNR and positive rate per race group, and the
    violating integer profiles of the whole domain (from candidates.pkl, when it exists).
    Also P3 on real people (all 5,278 rows): data_p3_viol and data_gM_min."""
    cand_path = RESULTS_DIR / "candidates.pkl"
    cand = pd.read_pickle(cand_path) if cand_path.exists() else None
    if cand is None:
        print("candidates.pkl missing (run `python -m svai_project.cells`): skipping domain counts")
    split = load_split()
    X_all, _ = encode(load_filtered())
    rows = []
    for net in NETS:
        p3_rows, gm_min = real_p3(load(net), X_all)
        for r in metrics(load(net), split.X_test, split.y_test):
            row = {"net": net, **r}
            if r["group"] == "all":
                row |= {"data_p3_viol": p3_rows, "data_gM_min": gm_min}
            if cand is not None and r["group"] == "all":
                p2, p3 = cand[f"{net}_p2_viol"], cand[f"{net}_p3_viol_r0"] + cand[f"{net}_p3_viol_r1"]
                row |= {"domain_p2_flips": int(p2.sum()), "domain_p2_cells": int((p2 > 0).sum()),
                        "domain_p3_viol": int(p3.sum()), "domain_p3_cells": int((p3 > 0).sum()),
                        "domain_p3_profiles": int((cand[f"{net}_p3_n_r0"] + cand[f"{net}_p3_n_r1"]).sum()),
                        "domain_cells": len(cand)}
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """`analysis` reads the 2-D run; `analysis --juv` the juv run (tables suffixed _juv, P1 at
    JUV_TAUS). q1 and proxy do not depend on the cells, so they are printed for the 2-D run only."""
    import sys
    design = "juv" if "--juv" in sys.argv else "2d"
    sfx = DESIGNS[design]
    enum = pd.read_csv(RESULTS_DIR / f"enum{sfx}.csv")
    runs = pd.read_json(RESULTS_DIR / f"runs{sfx}.jsonl", lines=True)
    taus = JUV_TAUS if design == "juv" else TAUS
    tables = [("q1", q1())] if design == "2d" else []
    tables += [("p1_scan", p1_scan(runs, enum, taus)), ("outcomes", outcomes(runs, enum)),
               ("losses", losses(runs, enum)), ("times", times(runs))]
    for name, table in tables:
        print(f"\n== {name}{sfx}\n{table.to_string(index=False, float_format='%.4g')}")
        table.to_csv(RESULTS_DIR / f"{name}{sfx}.csv", index=False)
    if design == "2d":
        table = proxy()
        print(f"\n== proxy (Q4)\n{table.to_string(index=False, float_format='%.4g')}")
        table.to_csv(RESULTS_DIR / "proxy.csv", index=False)
        people().to_csv(RESULTS_DIR / "people.csv", index=False)
        j = p3_by_juv()
        if j is not None:
            j.to_csv(RESULTS_DIR / "p3_by_juv.csv", index=False)
        print("wrote people.csv and p3_by_juv.csv")
        b = bands()
        if b is not None:
            b.to_csv(RESULTS_DIR / "bands.csv", index=False)
            print(f"wrote bands.csv ({len(b)} bands)")


if __name__ == "__main__":
    main()
