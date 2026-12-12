"""Step 6: IBP, CROWN and alpha-CROWN bounds with auto_LiRPA on a cell.

"shared": bounds on the composed network (h, d, gM), whose two copies of f read the same x.
"two-pass": bounds on f over each copy's box separately, combined afterwards; this ignores
that the copies share x, so for d and gM it can only be looser. For h the two coincide.
"""
import time

import numpy as np
import torch
import torch.nn as nn
from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm

from svai_project.cells import ETA
from svai_project.compose import build, copies

METHODS = ["IBP", "CROWN", "alpha-CROWN"]


def output_bounds(module: nn.Module, lo: np.ndarray, hi: np.ndarray, method: str, cache: dict | None = None):
    """Lower and upper bound of every output over the box [lo, hi], and the time spent.
    `cache` (owned by the caller, who keeps `module` alive) reuses the BoundedModule across boxes."""
    x_L = torch.tensor(lo, dtype=torch.float32)[None]
    x_U = torch.tensor(hi, dtype=torch.float32)[None]
    x = (x_L + x_U) / 2
    if cache is not None and id(module) in cache:
        bm, n = cache[id(module)]
    else:
        n = module(x).shape[1]
        bm = BoundedModule(module, torch.zeros_like(x), verbose=0)
        bm.set_bound_opts({"optimize_bound_args": {"iteration": 20}, "verbosity": 0})
        if cache is not None:
            cache[id(module)] = bm, n
    # Upper bounds as -lower(-y): one call, and alpha-CROWN optimizes every side.
    C = torch.cat([torch.eye(n), -torch.eye(n)])[None]
    t = time.perf_counter()
    lb, _ = bm.compute_bounds(x=(BoundedTensor(x, PerturbationLpNorm(np.inf, x_L=x_L, x_U=x_U)),),
                              C=C, method=method, bound_upper=False)
    t = time.perf_counter() - t
    lb = lb[0].detach().double().numpy()
    return lb[:n], -lb[n:], t


def copy_boxes(kind: str, lo: np.ndarray, hi: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The box each copy of f sees. The input maps have 0/1 weights, so they map corners to corners."""
    out = []
    for layer in copies(kind):
        assert (layer.weight >= 0).all()
        with torch.no_grad():
            out.append(tuple(layer(torch.tensor(v, dtype=torch.float32)).double().numpy()
                             for v in (lo, hi)))
    return out


def shared(f: nn.Module, kind: str, lo, hi, method: str):
    return output_bounds(build(f, kind), lo, hi, method)


def two_pass(f: nn.Module, kind: str, lo, hi, method: str):
    """Bounds of `kind` from separate bounds of its two copies of f."""
    (l0, u0, t0), (l1, u1, t1) = [output_bounds(f, a, b, method) for a, b in copy_boxes(kind, lo, hi)]
    if kind == "h":
        return np.concatenate([l0, l1]), np.concatenate([u0, u1]), t0 + t1
    return l1 - u0, u1 - l0, t0 + t1  # d and gM: copy 1 minus copy 0


def preact_bounds(f: nn.Module, lo, hi, method: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Bounds of the pre-activations of the two ReLU layers of f (f[1] and f[3] outputs)."""
    return [output_bounds(f[:k], lo, hi, method)[:2] for k in (2, 4)]


def unstable(f: nn.Module, kind: str, lo, hi, method: str = "CROWN") -> int:
    """ReLUs of both copies whose pre-activation bounds straddle 0."""
    return sum(int(((l < 0) & (u > 0)).sum())
               for a, b in copy_boxes(kind, lo, hi) for l, u in preact_bounds(f, a, b, method))


def p2_certified(h_lb, h_ub, d_lb=None, d_ub=None) -> bool:
    """P2 holds on the box if both ways of disagreeing are impossible:
    A = {f0 > 0, f1 <= 0} and B = {f0 <= 0, f1 > 0}. With d = f1 - f0, A needs d < 0 and B d > 0."""
    a_empty = h_ub[0] <= 0 or h_lb[1] > 0
    b_empty = h_lb[0] > 0 or h_ub[1] <= 0
    if d_lb is not None:
        a_empty = a_empty or d_lb[0] >= 0
        b_empty = b_empty or d_ub[0] <= 0
    return bool(a_empty and b_empty)


def p1_certified(d_lb, d_ub, tau: float) -> bool:
    """P1 holds on the box if |d| <= tau everywhere."""
    return bool(max(-d_lb[0], d_ub[0]) <= tau)


def p3_certified(gM_lb) -> bool:
    return bool(gM_lb[0] >= -ETA)
