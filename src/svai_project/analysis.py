"""Step 10: tables from results/enum.csv and results/runs.jsonl.

  q1        (Q1)      is the network fair? P2 on real people: rows of the data whose decision flips when
                      only race is flipped, per group, and the flipping integer profiles of the domain
  p1_scan   (Q1, Q3)  P1 (|d| <= tau) at every tau of cells.TAUS, the main property for comparing the
                      methods. lirpa and MILP from their d bounds; abcrown-P1 and split from their own runs
  outcomes  (Q2, Q3)  verified / falsified / unknown per method for P2 and P3, against the integer truth
  losses    (Q3)      bound loss of each method: total = integer min - method lower bound,
                      split by the MILP (when optimal) into method-vs-continuous and continuous-vs-integer
  times               seconds per cell and property
  proxy     (Q4)      fS vs fB on the whole domain (all candidate cells): violations, and FPR/FNR
                      per group on the test set

Run `uv run python -m svai_project.analysis`; the tables are also written to results/*.csv.
"""
import numpy as np
import pandas as pd
import torch

from svai_project.bounds import METHODS as LIRPA
from svai_project.cells import DESIGNS, JUV_TAUS, NETS, RESULTS_DIR, TAUS
from svai_project.cex import TOL
from svai_project.data import RACE_IDX, encode, load_filtered, load_split
from svai_project.models import load
from svai_project.train import report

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


def proxy() -> None:
    cand_path = RESULTS_DIR / "candidates.pkl"
    cand = pd.read_pickle(cand_path) if cand_path.exists() else None
    if cand is None:
        print("candidates.pkl missing (run `python -m svai_project.cells`): skipping domain counts")
    split = load_split()
    for net in NETS:
        if cand is not None:
            p2, p3 = cand[f"{net}_p2_viol"], cand[f"{net}_p3_viol_r0"] + cand[f"{net}_p3_viol_r1"]
            print(f"{net}: P2 violating profiles {p2.sum():,} in {(p2 > 0).sum():,} of {len(cand):,} cells, "
                  f"P3 {p3.sum():,} in {(p3 > 0).sum():,} cells")
        report(load(net), split.X_test, split.y_test)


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
        print("\n== proxy (Q4)")
        proxy()


if __name__ == "__main__":
    main()
