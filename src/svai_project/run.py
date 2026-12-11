"""Step 9: run the verifiers on every (net, cell) and append one row per method to results/runs.jsonl.

    uv run python -m svai_project.run --pilot --methods lirpa          # 10 diagonal cells, seconds
    uv run python -m svai_project.run --methods lirpa,milp,abcrown     # all 100 cells: overnight

Rows already in the file are skipped, so an interrupted run resumes where it stopped.
Status columns: verified / falsified / unknown. A falsification comes with a cex class (cex.py).
"""
import argparse
import json

import numpy as np
import pandas as pd

from svai_project import abcrown_run, bounds, cex, milp
from svai_project.cells import CELLS, NETS, PILOT, RESULTS_DIR
from svai_project.models import load

OUT = RESULTS_DIR / "runs.jsonl"  # JSON lines: rows of different methods have different fields
KEY = ["net", "cell", "method", "encoding"]


def lirpa_rows(f, cell):
    p2, p3 = cell.box("P2"), cell.box("P3")
    for method in bounds.METHODS:
        for enc in (bounds.shared, bounds.two_pass):
            h_lb, h_ub, th = enc(f, "h", *p2, method)
            d_lb, d_ub, td = enc(f, "d", *p2, method)
            g_lb, g_ub, tg = enc(f, "gM", *p3, method)
            row = {
                "method": method, "encoding": enc.__name__.replace("_", "-"),
                "h0_lb": h_lb[0], "h0_ub": h_ub[0], "h1_lb": h_lb[1], "h1_ub": h_ub[1],
                "d_lb": d_lb[0], "d_ub": d_ub[0], "gM_lb": g_lb[0], "gM_ub": g_ub[0],
                "p2_status_h": _st(bounds.p2_certified(h_lb, h_ub)),
                "p2_status": _st(bounds.p2_certified(h_lb, h_ub, d_lb, d_ub)),
                "p3_status": _st(bounds.p3_certified(g_lb)),
                "p2_time": th + td, "p3_time": tg,
            }
            if method != "alpha-CROWN" and enc is bounds.shared:
                row["unstable_p2"] = bounds.unstable(f, "h", *p2, method)
                row["unstable_p3"] = bounds.unstable(f, "gM", *p3, method)
            yield row


def _st(certified: bool) -> str:
    return "verified" if certified else "unknown"


def milp_row(net, f, cell, integer, time_limit):
    r = {q: milp.query(f, q, cell, integer=integer, time_limit=time_limit) for q in milp.QUERIES}
    row = {"method": "MILP-int" if integer else "MILP", "encoding": "shared"}
    for q, v in r.items():
        row |= {f"{q}_t": v["t"], f"{q}_bound": v["bound"], f"{q}_status": v["status"], f"{q}_time": v["time"]}
    # Proven range of d and proven lower bound of gM (valid even at the time limit).
    row |= {"d_lb": -r["d_min"]["bound"], "d_ub": r["d_max"]["bound"], "gM_lb": -r["gM_min"]["bound"]}
    best = max(("p2_A", "p2_B"), key=lambda q: r[q]["t"])
    row |= _decide(net, "P2", cell, r[best], max(r["p2_A"]["bound"], r["p2_B"]["bound"]))
    row |= _decide(net, "P3", cell, r["gM_min"], r["gM_min"]["bound"])
    row["p2_time"] = sum(r[q]["time"] for q in ("p2_A", "p2_B"))
    row["p3_time"] = r["gM_min"]["time"]
    return row


def _decide(net, prop, cell, r, bound):
    """t is the violation margin (P2: t > 0; P3: t = -min gM > ETA), bound its proven maximum.
    Margins within cex.TOL of the threshold are borderline, not violations (HiGHS works to ~1e-9,
    and on fB the optimum sits on the decision boundary with t = 1e-16)."""
    p = prop.lower()
    thr = 0.0 if prop == "P2" else cex.ETA
    if r["x"] is not None and r["t"] > thr + cex.TOL:
        return {f"{p}_status": "falsified", **_cex(net, prop, cell, r["x"])}
    if bound <= thr:
        return {f"{p}_status": "verified"}
    if bound <= thr + cex.TOL:
        return {f"{p}_status": "borderline"}
    return {f"{p}_status": "unknown"}


def _cex(net, prop, cell, x):
    p = prop.lower()
    c = cex.check(net, prop, x, *cell.box(prop))
    return {f"{p}_{k}": v for k, v in c.items()} | {f"{p}_x": " ".join(f"{v:.6g}" for v in x)}


def abcrown_row(net, cell, timeout):
    row = {"method": "abcrown", "encoding": "shared"}
    for prop in ("P2", "P3"):
        p = prop.lower()
        r = abcrown_run.run(net, prop, cell, timeout)
        status = {"unsat": "verified", "sat": "falsified"}.get(r["status"], "unknown")
        row |= {f"{p}_status": status, f"{p}_raw": r["status"], f"{p}_time": r["time"]}
        if status == "falsified" and r["x"] is not None:
            row |= _cex(net, prop, cell, r["x"])
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="only the 10 diagonal cells")
    ap.add_argument("--cells", type=lambda s: [int(c) for c in s.split(",")], help="cell ids, e.g. 0,11,22")
    ap.add_argument("--nets", default=",".join(NETS))
    ap.add_argument("--methods", default="lirpa,milp,abcrown", help="lirpa, milp, milp-int, abcrown")
    ap.add_argument("--milp-time", type=float, default=60.0, help="seconds per MILP query (5 per cell)")
    ap.add_argument("--abcrown-time", type=float, default=60.0, help="seconds per property")
    args = ap.parse_args()

    cells = PILOT if args.pilot else [CELLS[i] for i in args.cells] if args.cells else CELLS
    methods = args.methods.split(",")
    done = set(map(tuple, pd.read_json(OUT, lines=True)[KEY].astype(str).values)) if OUT.exists() else set()
    RESULTS_DIR.mkdir(exist_ok=True)

    for net in args.nets.split(","):
        f = load(net)
        for cell in cells:
            jobs = []
            if "lirpa" in methods:
                jobs.append((bounds.METHODS, lambda: list(lirpa_rows(f, cell))))
            for integer in (False, True):
                name = "MILP-int" if integer else "MILP"
                if name.lower() in methods:
                    jobs.append(([name], lambda i=integer: [milp_row(net, f, cell, i, args.milp_time)]))
            if "abcrown" in methods:
                jobs.append((["abcrown"], lambda: [abcrown_row(net, cell, args.abcrown_time)]))
            for names, job in jobs:
                if all((net, str(cell.id), m, e) in done for m in names
                       for e in (["shared", "two-pass"] if m in bounds.METHODS else ["shared"])):
                    continue
                rows = [{"net": net, "cell": cell.id, **r} for r in job()]
                with OUT.open("a") as fh:
                    fh.writelines(json.dumps(r, default=float) + "\n" for r in rows)
                for r in rows:
                    print(f"{net} cell {cell.id:>3} {r['method']:<12}{r['encoding']:<9}"
                          f" P2 {r.get('p2_status', ''):<10} P3 {r.get('p3_status', ''):<10}"
                          f" {r.get('p2_time', np.nan) + r.get('p3_time', np.nan):7.2f}s", flush=True)


if __name__ == "__main__":
    main()
