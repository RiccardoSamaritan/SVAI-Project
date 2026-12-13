"""Pilot: are cells with the binary features fixed and the juvenile counts free verifiable?

For the first sampled cell of each stratum (results/sample.csv) compare two designs:
  2d        the current cell: every discrete feature fixed, only age and priors_count vary
  juv_free  same age/priors band, sex and c_charge_degree fixed, the three juv_* counts free
For each (net, design, property box) record the integer truth, the unstable ReLUs, CROWN,
alpha-CROWN, the continuous MILP, the splitting verifier (split.py) and alpha,beta-CROWN.

Run `uv run python -m svai_project.pilot_juv` (about 90 minutes on 2 cores); writes results/pilot_juv.csv.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from svai_project import abcrown_run, bounds, milp, split
from svai_project.cells import DOMAIN, ETA, JUV, NETS, RESULTS_DIR, _eval, candidate, composed, grid
from svai_project.cex import TOL
from svai_project.compose import NON_SENSITIVE
from svai_project.data import FEATURES
from svai_project.models import load

torch.set_num_threads(1)
TAUS = (0.1, 0.3)
MILP_TIME, SPLIT_TIME, ABCROWN_TIME = 30.0, 60.0, 30.0
OUT = RESULTS_DIR / "pilot_juv.csv"


def free_juv(lo, hi, prop):
    names = FEATURES if prop == "P3" else [FEATURES[i] for i in NON_SENSITIVE]
    lo, hi = lo.copy(), hi.copy()
    for n in JUV:
        lo[names.index(n)], hi[names.index(n)] = DOMAIN[n]
    return lo, hi


def jobs(cell):
    """(prop, tau, race, lo, hi) for every property box of the cell."""
    p2 = cell.box("P2")
    out = [("P1", t, None, *p2) for t in TAUS] + [("P2", None, None, *p2)]
    out += [("P3", None, r, *cell.box("P3", r)) for r in (0, 1)]
    return out


def truth(nets, prop, tau, lo, hi):
    if prop == "P3":
        y = _eval(nets, "gM", grid(lo, hi))[1][:, 0]
        return int((y < -ETA).sum())
    y = _eval(nets, "h", grid(lo, hi))[1]
    if prop == "P2":
        return int(((y[:, 0] > 0) != (y[:, 1] > 0)).sum())
    return int((np.abs(y[:, 1] - y[:, 0]) > tau).sum())


def lirpa(f, prop, tau, lo, hi, method):
    t0 = time.perf_counter()
    if prop == "P3":
        ok = bounds.p3_certified(bounds.shared(f, "gM", lo, hi, method)[0])
    else:
        d_lb, d_ub, _ = bounds.shared(f, "d", lo, hi, method)
        if prop == "P1":
            ok = bounds.p1_certified(d_lb, d_ub, tau)
        else:
            h_lb, h_ub, _ = bounds.shared(f, "h", lo, hi, method)
            ok = bounds.p2_certified(h_lb, h_ub, d_lb, d_ub)
    return ("verified" if ok else "unknown"), time.perf_counter() - t0


def milp_cont(f, prop, tau, lo, hi):
    qs = split.LEAF_QUERIES[prop]
    thr = {"P1": tau, "P2": 0.0, "P3": ETA}[prop]
    rs = [milp.solve(f, k, C, lo, hi, integer=False, time_limit=MILP_TIME) for k, C in qs]
    t = sum(r["time"] for r in rs)
    if any(r["x"] is not None and r["t"] > thr + TOL for r in rs):
        return "falsified", t
    bs = [r["bound"] for r in rs]
    if all(b <= thr for b in bs):
        return "verified", t
    if all(b <= thr + TOL for b in bs):
        return "borderline", t
    return "unknown", t


def main():
    s = pd.read_csv(RESULTS_DIR / "sample.csv")
    cells = [candidate(c) for c in s.groupby("stratum", sort=False).cell.first()]
    strata = list(s.groupby("stratum", sort=False).cell.first().index)
    rows = []
    for net in NETS:
        f, nets = load(net), composed(net)
        for stratum, cell in zip(strata, cells):
            for prop, tau, race, lo2, hi2 in jobs(cell):
                for design in ("2d", "juv_free"):
                    lo, hi = (lo2, hi2) if design == "2d" else free_juv(lo2, hi2, prop)
                    kind = {"P1": "h", "P2": "h", "P3": "gM"}[prop]
                    r = {"net": net, "stratum": stratum, "cell": cell.id, "design": design, "prop": prop,
                         "tau": tau, "race": race, "n_int": int(np.prod(hi - lo + 1)),
                         "int_viol": truth(nets, prop, tau, lo, hi),
                         "unstable": bounds.unstable(f, kind, lo, hi)}
                    r["crown"], r["crown_t"] = lirpa(f, prop, tau, lo, hi, "CROWN")
                    r["alpha"], r["alpha_t"] = lirpa(f, prop, tau, lo, hi, "alpha-CROWN")
                    r["milp"], r["milp_t"] = milp_cont(f, prop, tau, lo, hi)
                    sp = split.Splitter(f, prop, tau=tau, time_limit=SPLIT_TIME).run(lo, hi)
                    r |= {"split": sp["status"], "split_t": sp["time"], "split_boxes": sp["boxes"],
                          "split_leaves_milp": sp["leaves_milp"], "split_leaves_point": sp["leaves_point"]}
                    if prop == "P3" or (prop == "P1" and tau == 0.3):
                        name = f"pilot_c{cell.id}_{design}_{prop}" + (f"_r{race}" if race is not None else "")
                        ab = abcrown_run.run_box(net, prop, lo, hi, name, ABCROWN_TIME, tau=tau)
                        r |= {"abcrown": ab["status"], "abcrown_t": ab["time"]}
                    rows.append(r)
                    pd.DataFrame(rows).to_csv(OUT, index=False)
                    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
