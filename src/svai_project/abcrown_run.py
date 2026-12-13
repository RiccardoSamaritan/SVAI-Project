"""Step 7a: VNN-LIB properties for a cell and alpha,beta-CROWN runs (as a script, see README).

P2 on h: the decision is "high risk" iff f > 0, so the decisions differ iff
(Y_0 > 0 and Y_1 <= 0) or (Y_0 <= 0 and Y_1 > 0). VNN-LIB has no strict inequalities: "> 0" is
written ">= P2_DELTA". With ">= 0" a point on the boundary (Y_0 = Y_1 = 0, e.g. any boundary
point of fB) would count as unsafe although both decisions are "low risk", and P2 could never
be proved on a cell the boundary crosses. A "sat" is still checked with cex.check.
P3 on gM: unsafe iff Y_0 <= -ETA.
P1 on d with threshold tau: unsafe iff Y_0 >= tau or Y_0 <= -tau.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from svai_project.cells import ETA, RESULTS_DIR, Cell
from svai_project.compose import onnx_path
from svai_project.data import ROOT

ABCROWN = ROOT / "vendor" / "alpha-beta-CROWN" / "complete_verifier" / "abcrown.py"
CONFIG = ROOT / "configs" / "abcrown_cpu.yaml"
WORK = RESULTS_DIR / "abcrown"
KIND = {"P1": "d", "P2": "h", "P3": "gM"}

P2_DELTA = 1e-5  # stands for "> 0"; equal to cex.TOL, below which a margin is too close to call
UNSAFE = {
    "P2": f"(assert (or (and (>= Y_0 {P2_DELTA!r}) (<= Y_1 0)) (and (<= Y_0 0) (>= Y_1 {P2_DELTA!r}))))",
    "P3": f"(assert (<= Y_0 {-ETA!r}))",
}


def unsafe(prop: str, tau: float | None = None) -> str:
    if prop == "P1":
        return f"(assert (or (and (>= Y_0 {float(tau)!r})) (and (<= Y_0 {-float(tau)!r}))))"  # abcrown: or of ands
    return UNSAFE[prop]


def write_vnnlib(path: Path, prop: str, lo: np.ndarray, hi: np.ndarray, tau: float | None = None) -> Path:
    n_out = 2 if prop == "P2" else 1
    lines = [f"(declare-const X_{i} Real)" for i in range(len(lo))]
    lines += [f"(declare-const Y_{j} Real)" for j in range(n_out)]
    for i, (a, b) in enumerate(zip(lo, hi)):
        lines += [f"(assert (>= X_{i} {float(a)!r}))", f"(assert (<= X_{i} {float(b)!r}))"]
    lines.append(unsafe(prop, tau))
    path.write_text("\n".join(lines) + "\n")
    return path


def run(net: str, prop: str, cell: Cell, timeout: float = 60.0) -> dict:
    """Run abcrown on one (net, property, cell). status: unsat (verified), sat, timeout or error."""
    return run_box(net, prop, *cell.box(prop), f"c{cell.id}", timeout)


def run_box(net: str, prop: str, lo: np.ndarray, hi: np.ndarray, name: str, timeout: float = 60.0,
            tau: float | None = None) -> dict:
    WORK.mkdir(parents=True, exist_ok=True)
    stem = WORK / f"{net}_{prop}_{name}"
    # not with_suffix: names like c8182_t0.3 contain a dot, which with_suffix would take as the suffix
    path = lambda ext: stem.parent / (stem.name + ext)
    vnnlib = write_vnnlib(path(".vnnlib"), prop, lo, hi, tau)
    result, cex, log = path(".out"), path(".cex"), path(".log")
    result.unlink(missing_ok=True), cex.unlink(missing_ok=True)
    cmd = [sys.executable, str(ABCROWN), "--config", str(CONFIG),
           "--onnx_path", str(onnx_path(net, KIND[prop])), "--vnnlib_path", str(vnnlib),
           "--results_file", str(result), "--save_adv_example", "--cex_path", str(cex),
           "--timeout", str(timeout)]
    t = time.perf_counter()
    try:
        # cwd=WORK: abcrown writes its caches in the working directory.
        # utf-8: abcrown's tqdm bars print '█', which the Windows default (cp1252) cannot decode.
        p = subprocess.run(cmd, cwd=WORK, capture_output=True, encoding="utf-8", errors="replace",
                           timeout=3 * timeout + 120)
        log.write_text(p.stdout + p.stderr, encoding="utf-8")
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "time": time.perf_counter() - t, "x": None}
    elapsed = time.perf_counter() - t
    text = result.read_text() if result.exists() else ""
    status = text.split()[0] if text.strip() else "error"
    xs = re.findall(r"\(X_(\d+)\s+([^\s)]+)\)", text)
    x = np.array([float(v) for _, v in sorted(xs, key=lambda m: int(m[0]))]) if xs else None
    return {"status": status, "time": elapsed, "x": x}
