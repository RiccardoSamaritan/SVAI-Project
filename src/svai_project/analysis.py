"""Step 10: tables from results/enum.csv and results/runs.jsonl.

  outcomes  (Q1, Q2)  verified / falsified / unknown per method, against the integer truth
  losses    (Q3)      bound loss of each method: total = integer min - method lower bound,
                      split by the MILP (when optimal) into method-vs-continuous and continuous-vs-integer
  times               seconds per cell and property
  proxy     (Q4)      fS vs fB on the whole domain (all candidate cells): violations, and FPR/FNR
                      per group on the test set

Run `uv run python -m svai_project.analysis`; the tables are also written to results/*.csv.
"""
import pandas as pd

from svai_project.cells import NETS, RESULTS_DIR
from svai_project.data import load_split
from svai_project.models import load
from svai_project.train import report

pd.set_option("display.width", 200, "display.max_columns", 30)


def outcomes(runs: pd.DataFrame, enum: pd.DataFrame) -> pd.DataFrame:
    df = runs.merge(enum[["net", "cell", "p2_viol", "p3_viol"]], on=["net", "cell"])
    out = []
    for p in ("p2", "p3"):
        g = df.assign(prop=p.upper(), status=df[f"{p}_status"], unsafe=df[f"{p}_viol"] > 0)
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
    t = runs.melt(id_vars=["net", "method", "encoding"], value_vars=["p2_time", "p3_time"],
                  var_name="prop", value_name="seconds").dropna()
    t["prop"] = t.prop.str[:2].str.upper()
    return t.groupby(["prop", "method", "encoding"]).seconds.describe()[["count", "50%", "mean", "max"]].reset_index()


def proxy() -> None:
    cand = pd.read_pickle(RESULTS_DIR / "candidates.pkl")
    split = load_split()
    for net in NETS:
        p2, p3 = cand[f"{net}_p2_viol"], cand[f"{net}_p3_viol_r0"] + cand[f"{net}_p3_viol_r1"]
        print(f"{net}: P2 violating profiles {p2.sum():,} in {(p2 > 0).sum():,} of {len(cand):,} cells, "
              f"P3 {p3.sum():,} in {(p3 > 0).sum():,} cells")
        report(load(net), split.X_test, split.y_test)


def main() -> None:
    enum = pd.read_csv(RESULTS_DIR / "enum.csv")
    runs = pd.read_json(RESULTS_DIR / "runs.jsonl", lines=True)
    for name, table in [("outcomes", outcomes(runs, enum)), ("losses", losses(runs, enum)), ("times", times(runs))]:
        print(f"\n== {name}\n{table.to_string(index=False, float_format='%.4g')}")
        table.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    print("\n== proxy (Q4)")
    proxy()


if __name__ == "__main__":
    main()
