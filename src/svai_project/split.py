"""Input splitting with recomposition (Urban et al.): verify a cell by verifying a partition of it.

A box is split until each piece is easy, then the pieces are recomposed: the cell is verified
iff every piece is, and falsified as soon as one piece holds a real counterexample.

For every piece, in order:
  1. a single integer profile: evaluate the network exactly (float64);
  2. CROWN (or alpha-CROWN) bounds: certified -> the piece is done;
  3. at most MAX_UNSTABLE unstable ReLUs (both copies): the MILP on the integer points of the
     piece, which is exact and fast with few unstable ReLUs (stable ones are fixed by the bounds);
  4. otherwise (or MILP time limit): halve the widest integer feature and push both halves.
Splits are on integers ([lo, mid] and [mid+1, hi]), so the pieces partition the integer points
of the cell and a "verified" covers exactly the profiles the enumeration counts. Counterexamples
come from step 1 or from the integer MILP, so they are integer profiles: never spurious.

Statuses: verified / falsified / borderline (some piece within cex.TOL of the threshold, e.g. fB
on the decision boundary) / unknown (MAX_BOXES or the time limit hit before the end).
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from svai_project import bounds, milp
from svai_project.cells import ETA, p2_margin
from svai_project.cex import TOL
from svai_project.compose import build

MAX_UNSTABLE = 20
MAX_BOXES = 4096
TIME_LIMIT = 300.0  # seconds per (cell, property)
LEAF_MILP_TIME = 10.0  # seconds per MILP query on a piece

KIND = {"P1": "d", "P2": "h", "P3": "gM"}
# MILP queries per property: (kind, C), violation iff t > threshold (see milp.py).
LEAF_QUERIES = {
    "P1": [("h", [[-1, 1]]), ("h", [[1, -1]])],  # t = d and t = -d: |d| > tau
    "P2": [milp.QUERIES["p2_A"], milp.QUERIES["p2_B"]],
    "P3": [milp.QUERIES["gM_min"]],
}


class Splitter:
    def __init__(self, f: nn.Module, prop: str, method: str = "CROWN", tau: float | None = None,
                 max_unstable: int = MAX_UNSTABLE, max_boxes: int = MAX_BOXES,
                 time_limit: float = TIME_LIMIT, leaf_milp_time: float = LEAF_MILP_TIME):
        assert prop != "P1" or tau is not None, "P1 needs tau"
        self.f, self.prop, self.method, self.tau = f, prop, method, tau
        self.max_unstable, self.max_boxes = max_unstable, max_boxes
        self.time_limit, self.leaf_milp_time = time_limit, leaf_milp_time
        self.thr = {"P1": tau, "P2": 0.0, "P3": ETA}[prop]
        # Modules built once, so the BoundedModule cache hits on every piece.
        self.mods = {k: build(f, k) for k in (("h", "d") if prop == "P2" else (KIND[prop],))}
        self.slices = [f[:2], f[:4]]  # pre-activations of the two ReLU layers
        self.exact = build(copy.deepcopy(f), KIND[prop]).double()  # .double() works in place
        self.cache = {}

    def _bounds(self, kind, lo, hi):
        return bounds.output_bounds(self.mods[kind], lo, hi, self.method, self.cache)[:2]

    def certified(self, lo, hi) -> bool:
        if self.prop == "P1":
            return bounds.p1_certified(*self._bounds("d", lo, hi), self.tau)
        if self.prop == "P2":
            return bounds.p2_certified(*self._bounds("h", lo, hi), *self._bounds("d", lo, hi))
        return bounds.p3_certified(self._bounds("gM", lo, hi)[0])

    def unstable(self, lo, hi) -> int:
        """Unstable ReLUs of both copies (CROWN pre-activation bounds), as bounds.unstable."""
        kind = "h" if self.prop in ("P1", "P2") else "gM"
        n = 0
        for a, b in bounds.copy_boxes(kind, lo, hi):
            for s in self.slices:
                l, u, _ = bounds.output_bounds(s, a, b, "CROWN", self.cache)
                n += int(((l < 0) & (u > 0)).sum())
        return n

    def margin(self, x) -> float:
        """> 0 iff the integer profile x violates the property."""
        with torch.no_grad():
            y = self.exact(torch.from_numpy(np.asarray(x, dtype=np.float64)[None]))[0].numpy()
        if self.prop == "P1":
            return float(abs(y[0]) - self.tau)
        return float(p2_margin(y) if self.prop == "P2" else -ETA - y[0])

    def leaf_milp(self, lo, hi):
        rs = [milp.solve(self.f, kind, C, lo, hi, integer=True, time_limit=self.leaf_milp_time)
              for kind, C in LEAF_QUERIES[self.prop]]
        for r in rs:
            if r["x"] is not None and r["t"] > self.thr + TOL:
                return "falsified", np.rint(r["x"])
        bs = [r["bound"] for r in rs]
        if all(b <= self.thr for b in bs):
            return "verified", None
        if all(b <= self.thr + TOL for b in bs):
            return "borderline", None
        return "unknown", None  # time limit or NaN bound: split further

    def run(self, lo, hi) -> dict:
        t0 = time.perf_counter()
        st = {"boxes": 0, "leaves_point": 0, "leaves_bound": 0, "leaves_milp": 0, "max_depth": 0,
              "unstable_root": None, "borderline": 0}
        stack = [(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64), 0)]

        def done(status, x=None):
            return {"status": status, "x": x, "time": time.perf_counter() - t0, "pending": len(stack), **st}

        while stack:
            if st["boxes"] >= self.max_boxes or time.perf_counter() - t0 > self.time_limit:
                return done("unknown")
            lo, hi, depth = stack.pop()
            st["boxes"] += 1
            st["max_depth"] = max(st["max_depth"], depth)
            if (lo == hi).all():
                st["leaves_point"] += 1
                m = self.margin(lo)
                if m > TOL:
                    return done("falsified", lo)
                st["borderline"] += m > -TOL
                continue
            if self.certified(lo, hi):
                st["leaves_bound"] += 1
                continue
            u = self.unstable(lo, hi)
            if st["unstable_root"] is None:
                st["unstable_root"] = u
            if u <= self.max_unstable:
                s, x = self.leaf_milp(lo, hi)
                if s == "falsified":
                    return done("falsified", x)
                if s in ("verified", "borderline"):
                    st["leaves_milp"] += 1
                    st["borderline"] += s == "borderline"
                    continue
            i = int(np.argmax(hi - lo))
            mid = np.floor((lo[i] + hi[i]) / 2)
            left_hi, right_lo = hi.copy(), lo.copy()
            left_hi[i], right_lo[i] = mid, mid + 1
            stack += [(right_lo, hi, depth + 1), (lo, left_hi, depth + 1)]
        return done("borderline" if st["borderline"] else "verified")


def verify(f, prop, boxes, **kw) -> dict:
    """Verify a list of boxes (P3: one per race) and recompose: verified iff all are."""
    rs = [Splitter(f, prop, **kw).run(lo, hi) for lo, hi in boxes]
    order = ["falsified", "unknown", "borderline", "verified"]
    worst = min(rs, key=lambda r: order.index(r["status"]))
    out = dict(worst)
    for k in ("time", "boxes", "leaves_point", "leaves_bound", "leaves_milp", "pending"):
        out[k] = sum(r[k] for r in rs)
    out["max_depth"] = max(r["max_depth"] for r in rs)
    return out
