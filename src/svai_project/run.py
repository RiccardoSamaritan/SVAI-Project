"""Step 9: run the verifiers on the sampled cells and append one row per method to results/runs.jsonl.

    uv run python -m svai_project.run --pilot                          # one cell per stratum
    uv run python -m svai_project.run                                  # the whole sample: overnight

The juv design (cells with the juvenile counts free, sample_juv.csv -> runs_juv.jsonl), complete
methods compared with the same 60 s limit per solver call, P2 left out (see README):

    uv run python -m svai_project.run --design juv --props P1,P3 --taus 0.1,0.3,1 \
        --methods lirpa,milp,abcrown,abcrown-p1,split --milp-time 60 --abcrown-time 60 --split-time 60

Cells come from results/sample.csv (cells.py). On a sampled cell P3 has one box per race: a
method's P3 outcome combines the two. Rows already in the file are skipped, so an interrupted run
resumes where it stopped.

Methods: lirpa (IBP, CROWN, alpha-CROWN on the whole cell), milp, milp-int, abcrown (P2, P3),
abcrown-p1 (P1 at every tau in --taus), split (split.py: the cell is partitioned until each piece
is certified by CROWN or has <= --split-unstable unstable ReLUs and is closed by the MILP; P1 at
every tau, P2, P3). P1 for lirpa and MILP comes from their d bounds, in analysis.py.

Status: verified / falsified (a counterexample that cex.check confirms in float64 and onnxruntime)
/ borderline (|margin| below cex.TOL) / spurious (the verifier's counterexample does not violate
the property) / unknown (time limit, or the bounds are too loose).
"""
import argparse
import json
import math

import numpy as np
import pandas as pd

from svai_project import abcrown_run, bounds, cex, milp, split
from svai_project.cells import DESIGNS, NETS, RESULTS_DIR, TAUS, candidate, load_sample
from svai_project.models import load

OUT = RESULTS_DIR / "runs.jsonl"  # JSON lines: rows of different methods have different fields
PROPS = ("P1", "P2", "P3")
KEY = ["net", "cell", "method", "encoding"]
# When boxes disagree, the combined outcome is the first of these that occurs.
PRECEDENCE = ["falsified", "spurious", "borderline", "unknown"]


def _nan_low(t: float) -> float:
    return -math.inf if math.isnan(t) else t


def combine(statuses: list[str]) -> str:
    if all(s == "verified" for s in statuses):
        return "verified"
    return next(s for s in PRECEDENCE if s in statuses)


def lirpa_rows(f, cell):
    p2, p3s = cell.box("P2"), cell.boxes("P3")
    for method in bounds.METHODS:
        for enc in (bounds.shared, bounds.two_pass):
            h_lb, h_ub, th = enc(f, "h", *p2, method)
            d_lb, d_ub, td = enc(f, "d", *p2, method)
            gs = [enc(f, "gM", lo, hi, method) for lo, hi in p3s]
            g_lb = np.array([min(g[0][0] for g in gs)])
            row = {
                "method": method, "encoding": enc.__name__.replace("_", "-"),
                "h0_lb": h_lb[0], "h0_ub": h_ub[0], "h1_lb": h_lb[1], "h1_ub": h_ub[1],
                "d_lb": d_lb[0], "d_ub": d_ub[0], "gM_lb": g_lb[0], "gM_ub": max(g[1][0] for g in gs),
                "p2_status_h": _st(bounds.p2_certified(h_lb, h_ub)),
                "p2_status": _st(bounds.p2_certified(h_lb, h_ub, d_lb, d_ub)),
                "p3_status": _st(bounds.p3_certified(g_lb)),
                "p2_time": th + td, "p3_time": sum(g[2] for g in gs),
            }
            if method != "alpha-CROWN" and enc is bounds.shared:
                row["unstable_p2"] = bounds.unstable(f, "h", *p2, method)
                row["unstable_p3"] = sum(bounds.unstable(f, "gM", lo, hi, method) for lo, hi in p3s)
            yield row


def _st(certified: bool) -> str:
    return "verified" if certified else "unknown"


def milp_row(net, f, cell, integer, time_limit, props=PROPS):
    """Exact MILP: the range of d (P1 at every tau), the two ways of a decision flip (P2) and
    the minimum of gM over each race box (P3). Only the queries of `props` are solved."""
    p2 = cell.box("P2")
    names = [q for p, qs in (("P1", ("d_max", "d_min")), ("P2", ("p2_A", "p2_B"))) if p in props for q in qs]
    r = {q: milp.query(f, q, *p2, integer=integer, time_limit=time_limit) for q in names}
    if "P3" in props:
        boxes = cell.boxes("P3")
        gs = [milp.query(f, "gM_min", lo, hi, integer=integer, time_limit=time_limit) for lo, hi in boxes]
        worst = max(range(len(gs)), key=lambda i: _nan_low(gs[i]["t"]))
        r["gM_min"] = {
            "t": gs[worst]["t"], "x": gs[worst]["x"],
            "bound": math.nan if any(math.isnan(g["bound"]) for g in gs) else max(g["bound"] for g in gs),
            "status": "optimal" if all(g["status"] == "optimal" for g in gs) else "time_limit",
            "time": sum(g["time"] for g in gs),
        }
    row = {"method": "MILP-int" if integer else "MILP", "encoding": "shared"}
    for q, v in r.items():
        row |= {f"{q}_t": v["t"], f"{q}_bound": v["bound"], f"{q}_status": v["status"], f"{q}_time": v["time"]}
    # Proven range of d and proven lower bound of gM (valid even at the time limit).
    if "P1" in props:
        row |= {"d_lb": -r["d_min"]["bound"], "d_ub": r["d_max"]["bound"],
                "p1_time": r["d_max"]["time"] + r["d_min"]["time"]}
    if "P2" in props:
        best = max(("p2_A", "p2_B"), key=lambda q: _nan_low(r[q]["t"]))
        row |= _decide(net, "P2", p2, r[best], max(r["p2_A"]["bound"], r["p2_B"]["bound"]))
        row["p2_time"] = r["p2_A"]["time"] + r["p2_B"]["time"]
    if "P3" in props:
        row["gM_lb"] = -r["gM_min"]["bound"]
        row |= _decide(net, "P3", boxes[worst], r["gM_min"], r["gM_min"]["bound"])
        row["p3_time"] = r["gM_min"]["time"]
    return row


def _decide(net, prop, box, r, bound):
    """t is the violation margin (P2: t > 0; P3: t = -min gM > ETA), bound its proven maximum.
    Margins within cex.TOL of the threshold are borderline, not violations (HiGHS works to ~1e-9,
    and on fB the optimum can sit on the decision boundary with t = 1e-16). NaN bounds prove nothing."""
    p = prop.lower()
    thr = 0.0 if prop == "P2" else cex.ETA
    if r["x"] is not None and r["t"] > thr + cex.TOL:
        return _verdict(net, prop, box, r["x"])
    if bound <= thr:
        return {f"{p}_status": "verified"}
    if bound <= thr + cex.TOL:
        return {f"{p}_status": "borderline"}
    return {f"{p}_status": "unknown"}


def p1_col(tau: float) -> str:
    return f"p1_t{tau:g}"


def _verdict(net, prop, box, x, tau=None, p=None):
    """A claimed counterexample: falsified only if cex.check confirms it, else its class."""
    p = p or prop.lower()
    c = cex.check(net, prop, x, *box, tau=tau)
    status = "falsified" if c["cex"] == "real" else c["cex"]
    return ({f"{p}_status": status} | {f"{p}_{k}": v for k, v in c.items()}
            | {f"{p}_x": " ".join(f"{v:.6g}" for v in x)})


def abcrown_row(net, cell, timeout, props=PROPS):
    row = {"method": "abcrown", "encoding": "shared"}
    for prop in [q for q in ("P2", "P3") if q in props]:
        p = prop.lower()
        boxes = cell.boxes(prop)
        results = []
        for k, (lo, hi) in enumerate(boxes):
            name = f"c{cell.id}" + (f"_r{k}" if len(boxes) > 1 else "")
            r = abcrown_run.run_box(net, prop, lo, hi, name, timeout)
            status = {"unsat": "verified", "sat": "falsified"}.get(r["status"], "unknown")
            if status == "falsified" and r["x"] is not None:
                v = _verdict(net, prop, (lo, hi), r["x"])
            else:
                v = {f"{p}_status": status}
            results.append((r, v))
        status = combine([v[f"{p}_status"] for _, v in results])
        row |= next(v for _, v in results if v[f"{p}_status"] == status)  # cex fields of that box
        row |= {f"{p}_status": status, f"{p}_raw": " ".join(r["status"] for r, _ in results),
                f"{p}_time": sum(r["time"] for r, _ in results)}
    return row


def abcrown_p1_row(net, cell, timeout, taus):
    """P1 at every tau: |d| <= tau on the d network."""
    row = {"method": "abcrown-P1", "encoding": "shared"}
    lo, hi = cell.box("P1")
    for tau in taus:
        p = p1_col(tau)
        r = abcrown_run.run_box(net, "P1", lo, hi, f"c{cell.id}_t{tau:g}", timeout, tau=tau)
        status = {"unsat": "verified", "sat": "falsified"}.get(r["status"], "unknown")
        if status == "falsified" and r["x"] is not None:
            row |= _verdict(net, "P1", (lo, hi), r["x"], tau=tau, p=p)
        else:
            row[f"{p}_status"] = status
        row |= {f"{p}_raw": r["status"], f"{p}_time": r["time"]}
    return row


def split_row(f, cell, method, taus, kw, props=PROPS):
    """Splitting with recomposition (split.py) for P1 at every tau, P2 and P3."""
    row = {"method": f"split-{method}", "encoding": "shared"}
    jobs = [(p1_col(t), "P1", t) for t in taus] + [("p2", "P2", None), ("p3", "P3", None)]
    jobs = [j for j in jobs if j[1] in props]
    for p, prop, tau in jobs:
        r = split.verify(f, prop, cell.boxes(prop), method=method, tau=tau, **kw)
        row |= {f"{p}_status": r["status"], f"{p}_time": r["time"], f"{p}_boxes": r["boxes"],
                f"{p}_leaves_bound": r["leaves_bound"], f"{p}_leaves_milp": r["leaves_milp"],
                f"{p}_leaves_point": r["leaves_point"], f"{p}_max_depth": r["max_depth"],
                f"{p}_unstable_root": r["unstable_root"], f"{p}_pending": r["pending"]}
        if r["x"] is not None:
            row[f"{p}_x"] = " ".join(f"{v:.6g}" for v in r["x"])
    return row


def row_methods(method: str, split_method: str = "CROWN") -> list[str]:
    """The `method` values a --methods entry writes in runs.jsonl."""
    return {"lirpa": bounds.METHODS, "milp": ["MILP"], "milp-int": ["MILP-int"], "abcrown": ["abcrown"],
            "abcrown-p1": ["abcrown-P1"], "split": [f"split-{split_method}"]}[method]


def redo(nets: list[str], cells: set[int], methods: list[str], split_method: str) -> None:
    """Delete from runs.jsonl the rows of these nets, cells and methods, so that they run again.
    The file is rewritten line by line: rows of other (net, cell, method) are kept unchanged."""
    names = {m for x in methods for m in row_methods(x, split_method)}
    lines = OUT.read_text().splitlines(keepends=True)
    keep = [l for l in lines if not ((r := json.loads(l))["net"] in nets and r["cell"] in cells
                                       and r["method"] in names)]
    OUT.write_text("".join(keep))
    print(f"--redo: deleted {len(lines) - len(keep)} rows from {OUT.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="only the first sampled cell of each stratum")
    ap.add_argument("--cells", type=lambda s: [int(c) for c in s.split(",")], help="cell ids")
    ap.add_argument("--nets", default=",".join(NETS))
    ap.add_argument("--methods", default="lirpa,milp,abcrown,abcrown-p1",  # P1 is the main fairness property
                    help="lirpa, milp, milp-int, abcrown, abcrown-p1, split")
    ap.add_argument("--taus", type=lambda s: [float(t) for t in s.split(",")], default=list(TAUS),
                    help="P1 thresholds (logit units), for abcrown-p1 and split")
    ap.add_argument("--split-method", default="CROWN", help="bounds on each piece: CROWN or alpha-CROWN")
    ap.add_argument("--split-unstable", type=int, default=split.MAX_UNSTABLE,
                    help="close a piece with the MILP when it has at most this many unstable ReLUs")
    ap.add_argument("--split-boxes", type=int, default=split.MAX_BOXES, help="pieces per (cell, property)")
    ap.add_argument("--split-time", type=float, default=split.TIME_LIMIT, help="seconds per (cell, property)")
    ap.add_argument("--milp-time", type=float, default=120.0, help="seconds per MILP query (6 per cell)")
    ap.add_argument("--abcrown-time", type=float, default=60.0, help="seconds per box (3 per cell)")
    ap.add_argument("--design", default="2d", choices=list(DESIGNS),
                    help="2d: sample.csv -> runs.jsonl; juv (juvenile counts free): sample_juv.csv -> runs_juv.jsonl")
    ap.add_argument("--props", type=lambda s: tuple(s.split(",")), default=PROPS,
                    help="properties for milp, abcrown and split, e.g. P1,P3 (lirpa always computes all)")
    ap.add_argument("--redo", action="store_true",
                    help="first delete the rows of these nets, cells and methods from runs.jsonl, then run them again")
    args = ap.parse_args()
    global OUT
    OUT = RESULTS_DIR / f"runs{DESIGNS[args.design]}.jsonl"

    if args.cells:
        cells = [candidate(c) for c in args.cells]
    elif args.pilot:
        s = pd.read_csv(RESULTS_DIR / f"sample{DESIGNS[args.design]}.csv")
        cells = [candidate(c) for c in s.groupby("stratum", sort=False).cell.first()]
    else:
        cells = load_sample(args.design)
    methods = args.methods.split(",")
    if args.redo and OUT.exists():
        redo(args.nets.split(","), {c.id for c in cells}, methods, args.split_method)
    done = set(map(tuple, pd.read_json(OUT, lines=True)[KEY].astype(str).values)) if OUT.exists() else set()
    RESULTS_DIR.mkdir(exist_ok=True)

    # Cell by cell, both nets for each cell: an interrupted run leaves whole cells, not one net only.
    models = {net: load(net) for net in args.nets.split(",")}
    for cell in cells:
        for net, f in models.items():
            jobs = []
            if "lirpa" in methods:
                jobs.append((bounds.METHODS, lambda: list(lirpa_rows(f, cell))))
            for integer in (False, True):
                name = "MILP-int" if integer else "MILP"
                if name.lower() in methods:
                    jobs.append(([name], lambda i=integer: [milp_row(net, f, cell, i, args.milp_time, args.props)]))
            if "abcrown" in methods:
                jobs.append((["abcrown"], lambda: [abcrown_row(net, cell, args.abcrown_time, args.props)]))
            if "abcrown-p1" in methods:
                jobs.append((["abcrown-P1"], lambda: [abcrown_p1_row(net, cell, args.abcrown_time, args.taus)]))
            if "split" in methods:
                kw = {"max_unstable": args.split_unstable, "max_boxes": args.split_boxes,
                      "time_limit": args.split_time}
                jobs.append(([f"split-{args.split_method}"],
                             lambda: [split_row(f, cell, args.split_method, args.taus, kw, args.props)]))
            for names, job in jobs:
                if all((net, str(cell.id), m, e) in done for m in names
                       for e in (["shared", "two-pass"] if m in bounds.METHODS else ["shared"])):
                    continue
                rows = [{"net": net, "cell": cell.id, **r} for r in job()]
                with OUT.open("a") as fh:
                    fh.writelines(json.dumps(r, default=float) + "\n" for r in rows)
                for r in rows:
                    print(f"{net} cell {cell.id:>6} {r['method']:<12}{r['encoding']:<9}"
                          f" P2 {r.get('p2_status', ''):<10} P3 {r.get('p3_status', ''):<10}"
                          f" P1 {' '.join(r[c][0] for c in r if c.startswith('p1_t') and c.endswith('_status'))}"
                          f" {sum(v for c, v in r.items() if c in ('p2_time', 'p3_time') or (c.startswith('p1_t') and c.endswith('_time'))):7.2f}s", flush=True)


if __name__ == "__main__":
    main()
