"""Width scan: how the outcome of each method changes as the cell shrinks.

Cells (rule fixed before the scan, from results/enum.csv):
  60  fS violates P2, violation rate closest to the median of the violated cells
   6  first cell where fS has no P2 violation
  51  first cell where both fS and fB violate P3
Level "cell" is the whole cell, discrete features free (the pilot). Level "juv_free" fixes only
the binary features (Male, felony) and leaves the juvenile counts free. The next levels fix all
the discrete features at their most common value in the data (Male, felony, no juvenile counts),
then halve the age and priors_count bands, anchored at the lower corner, down to one value each.
P3 fixes race in each box (one box per race), as in cells.py: a continuous race in [0, 1]
is not a profile. (Runs before this change relaxed race in P3: their P3 rows are pessimistic.)
Each (level, net, property, race) records the integer truth (enumeration), the continuous truth (MILP,
when it closes), unstable ReLUs, CROWN, alpha-CROWN and alpha,beta-CROWN.

Run `uv run python -m svai_project.scan` (about an hour); writes results/scan.csv.
"""
import math

import numpy as np
import pandas as pd

from svai_project import abcrown_run, bounds, milp
from svai_project.cells import CELLS, ETA, NETS, RESULTS_DIR, _eval, composed, grid
from svai_project.cex import TOL
from svai_project.compose import NON_SENSITIVE
from svai_project.data import FEATURES
from svai_project.models import load

SCAN_CELLS = [60, 6, 51]
FIXED = {"sex": 1, "juv_fel_count": 0, "juv_misd_count": 0, "juv_other_count": 0, "c_charge_degree": 1}
BINARY = ["sex", "c_charge_degree"]
KIND = {"P2": "h", "P3": "gM"}
MILP_TIME = 20.0
ABCROWN_TIME = 15.0


def levels(cell, prop, race=None):
    """(name, lo, hi) from the whole cell down to a single age and priors value."""
    lo, hi = cell.box(prop, race)
    yield "cell", lo, hi
    names = FEATURES if prop == "P3" else [FEATURES[i] for i in NON_SENSITIVE]
    lo, hi = lo.copy(), hi.copy()
    # Intermediate level: the binary features fixed, the juvenile counts still free.
    for n in BINARY:
        lo[names.index(n)] = hi[names.index(n)] = FIXED[n]
    yield "juv_free", lo.copy(), hi.copy()
    for n, v in FIXED.items():
        lo[names.index(n)] = hi[names.index(n)] = v
    ia, ip = names.index("age"), names.index("priors_count")
    na, np_ = int(hi[ia] - lo[ia] + 1), int(hi[ip] - lo[ip] + 1)
    while True:
        hi[ia], hi[ip] = lo[ia] + na - 1, lo[ip] + np_ - 1
        yield f"{na}x{np_}", lo.copy(), hi.copy()
        if na == np_ == 1:
            return
        na, np_ = math.ceil(na / 2), math.ceil(np_ / 2)


def truth(nets, prop, lo, hi) -> int:
    """Integer profiles of the box that violate the property (float64)."""
    y = _eval(nets, KIND[prop], grid(lo, hi))[1]
    return int(((y[:, 0] > 0) != (y[:, 1] > 0)).sum() if prop == "P2" else (y[:, 0] < -ETA).sum())


def lirpa_status(f, prop, lo, hi, method):
    if prop == "P2":
        h_lb, h_ub, t1 = bounds.shared(f, "h", lo, hi, method)
        d_lb, d_ub, t2 = bounds.shared(f, "d", lo, hi, method)
        return bounds.p2_certified(h_lb, h_ub, d_lb, d_ub), t1 + t2
    g_lb, _, t = bounds.shared(f, "gM", lo, hi, method)
    return bounds.p3_certified(g_lb), t


def milp_status(f, prop, lo, hi):
    """Continuous exact answer: verified / falsified / unknown (time limit), and the time."""
    queries = [milp.QUERIES[q] for q in (("p2_A", "p2_B") if prop == "P2" else ("gM_min",))]
    rs = [milp.solve(f, kind, C, lo, hi, time_limit=MILP_TIME) for kind, C in queries]
    thr = 0 if prop == "P2" else ETA  # P2: violated iff t > 0; P3: t = -min gM, violated iff t > ETA
    t = sum(r["time"] for r in rs)
    if any(r["x"] is not None and r["t"] > thr + TOL for r in rs):
        return "falsified", t
    if all(r["bound"] <= thr for r in rs):
        return "verified", t
    if all(r["bound"] <= thr + TOL for r in rs):
        return "borderline", t  # e.g. fB on the decision boundary: f(x,0) = f(x,1) = 0, margin 1e-16
    return "unknown", t


def main() -> None:
    rows = []
    for net in NETS:
        f, nets = load(net), composed(net)
        for cid in SCAN_CELLS:
            for prop, race in (("P2", None), ("P3", 0), ("P3", 1)):
                for level, lo, hi in levels(CELLS[cid], prop, race):
                    status = lambda ok: "verified" if ok else "unknown"
                    crown, t_crown = lirpa_status(f, prop, lo, hi, "CROWN")
                    alpha, t_alpha = lirpa_status(f, prop, lo, hi, "alpha-CROWN")
                    m, t_milp = milp_status(f, prop, lo, hi)
                    ab = abcrown_run.run_box(net, prop, lo, hi, f"scan_c{cid}_{level}" + ("" if race is None else f"_r{race}"), ABCROWN_TIME)
                    rows.append({
                        "net": net, "cell": cid, "prop": prop, "race": race, "level": level,
                        "n_int": int(np.prod(hi - lo + 1)), "int_viol": truth(nets, prop, lo, hi),
                        "milp_cont": m, "milp_time": t_milp,
                        "unstable": bounds.unstable(f, KIND[prop], lo, hi),
                        "crown": status(crown), "crown_time": t_crown,
                        "alpha": status(alpha), "alpha_time": t_alpha,
                        "abcrown": {"unsat": "verified", "sat": "falsified"}.get(ab["status"], "unknown"),
                        "abcrown_time": ab["time"],
                        "abcrown_raw": ab["status"],  # keeps "error" apart from a timeout
                    })
                    pd.DataFrame(rows).to_csv(RESULTS_DIR / "scan.csv", index=False)
                    r = rows[-1]
                    print(f"{net} c{cid} {prop} r{race} {level:<6} viol {r['int_viol']:>7}/{r['n_int']:<8} "
                          f"milp {m:<9} unstable {r['unstable']:>3}  crown {r['crown']:<8} "
                          f"alpha {r['alpha']:<8} abcrown {r['abcrown']:<9} ({ab['time']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
