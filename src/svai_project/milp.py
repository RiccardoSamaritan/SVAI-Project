"""Step 7b: exact MILP on a cell with SciPy/HiGHS; big-M from CROWN pre-activation bounds.

One query shape covers everything:  max t  s.t.  t <= C[j] . (y0, y1) for every row j,
where y0, y1 are the outputs of the two copies of f in `kind` and x ranges over the box.
  max d        C = [[-1, 1]]            min d   = -t*  with C = [[1, -1]]
  P2 way A     C = [[1, 0], [0, -1]]    t* > 0 iff some x has f0 > 0 >= f1 (B: signs swapped)
  min gM       C = [[1, -1]] on gM      gM_min = -t*
With integer=True, x is restricted to integer points: the result must match the enumeration.
Exact up to HiGHS tolerances (about 1e-6).
"""
import time

import numpy as np
import torch.nn as nn
from scipy.optimize import Bounds, LinearConstraint, milp

from svai_project.bounds import copy_boxes, preact_bounds
from svai_project.compose import copies

BIGM_PAD = 1e-4  # CROWN bounds are computed in float32: widen them before using them in float64

QUERIES = {
    "d_max": ("h", [[-1, 1]]),
    "d_min": ("h", [[1, -1]]),  # result is -d_min
    "p2_A": ("h", [[1, 0], [0, -1]]),
    "p2_B": ("h", [[-1, 0], [0, 1]]),
    "gM_min": ("gM", [[1, -1]]),  # result is -gM_min
}


def _np(t):
    return t.detach().double().numpy()


def solve(f: nn.Module, kind: str, C, lo, hi, integer: bool = False, time_limit: float = 60.0) -> dict:
    C = np.asarray(C, dtype=np.float64)
    W0, b0, W1, b1 = _np(f[0].weight), _np(f[0].bias), _np(f[1].weight), _np(f[1].bias)
    W2, b2, W3, b3 = _np(f[3].weight), _np(f[3].bias), _np(f[5].weight)[0], _np(f[5].bias)[0]
    n_in, H = len(lo), len(b1)

    # Variables: x, t, then for each copy and ReLU layer a block of H outputs z and H binaries a.
    n_var = n_in + 1 + 2 * 2 * 2 * H
    T = n_in
    vlo = np.r_[lo, -np.inf, np.zeros(n_var - n_in - 1)]
    vhi = np.r_[hi, np.inf, np.ones(n_var - n_in - 1)]
    integrality = np.r_[np.full(n_in, int(integer)), 0, np.zeros(n_var - n_in - 1, dtype=int)]
    rows, rlo, rhi = [], [], []

    def row(coef: dict, lo_, hi_):
        r = np.zeros(n_var)
        for idx, v in coef.items():
            r[idx] += v
        rows.append(r), rlo.append(lo_), rhi.append(hi_)

    z_out = []
    for k, (layer, box) in enumerate(zip(copies(kind), copy_boxes(kind, lo, hi))):
        A, c = _np(layer.weight), _np(layer.bias)
        # Pre-activation of layer 1 as an affine function of x, layer 2 of z1.
        pre = [(W1 @ W0 @ A, W1 @ (W0 @ c + b0) + b1, np.arange(n_in)), None]
        for l, (L, U) in enumerate(preact_bounds(f, *box, "CROWN")):
            L, U = L - BIGM_PAD, U + BIGM_PAD
            z = n_in + 1 + (k * 2 + l) * 2 * H + np.arange(H)
            a = z + H
            P, p, src = pre[l]
            vhi[z] = np.maximum(U, 0)
            integrality[a] = 1
            vlo[a] = (L >= 0).astype(float)  # stable active: a = 1
            vhi[a] = (U > 0).astype(float)  # stable inactive: a = 0
            for i in range(H):
                lin = {int(j): -P[i, s] for s, j in enumerate(src)}
                row({int(z[i]): 1, **lin}, p[i], np.inf)  # z >= pre
                row({int(z[i]): 1, int(a[i]): -L[i], **lin}, -np.inf, p[i] - L[i])  # z <= pre - L(1-a)
                row({int(z[i]): 1, int(a[i]): -U[i]}, -np.inf, 0)  # z <= U a
            pre[1] = (W2, b2, z)
        z_out.append(z)

    for cj in C:  # t - sum_k C[j,k] (W3 z2_k + b3) <= 0
        coef = {T: 1.0}
        for k, z in enumerate(z_out):
            for i in range(H):
                coef[int(z[i])] = coef.get(int(z[i]), 0) - cj[k] * W3[i]
        row(coef, -np.inf, b3 * cj.sum())

    c = np.zeros(n_var)
    c[T] = -1
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(np.array(rows), rlo, rhi), integrality=integrality,
               bounds=Bounds(vlo, vhi), options={"time_limit": time_limit, "mip_rel_gap": 1e-9})
    elapsed = time.perf_counter() - t0
    ok = res.x is not None
    dual = getattr(res, "mip_dual_bound", None)
    return {
        "t": -res.fun if ok else np.nan,  # best value found
        "bound": np.nan if dual is None else -dual,  # proven upper bound on t (SciPy omits it without x)
        "x": res.x[:n_in] if ok else None,
        "status": "optimal" if res.status == 0 else ("time_limit" if res.status == 1 else res.message),
        "time": elapsed,
    }


def query(f, name: str, cell, integer=False, time_limit=60.0) -> dict:
    kind, C = QUERIES[name]
    prop = "P3" if kind == "gM" else "P2"
    return solve(f, kind, C, *cell.box(prop), integer=integer, time_limit=time_limit)
