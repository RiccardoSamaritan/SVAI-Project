"""Step 8: is a counterexample real, spurious or borderline?

The margin is > 0 iff x violates the property (P1: |d| > tau; P2: the two decisions differ;
P3: gM < -ETA).
It is computed in float64 (PyTorch, the reference) and in float32 with onnxruntime on the
ONNX file the verifiers read. The float32 error measured by the enumeration is about 2e-6,
so |margin| < TOL is too close to call.
"""
import numpy as np
import onnxruntime as ort
import torch

from svai_project.abcrown_run import KIND
from svai_project.cells import ETA, p2_margin
from svai_project.compose import build, onnx_path
from svai_project.models import load

TOL = 1e-5


def margin(prop: str, y: np.ndarray, tau: float | None = None) -> float:
    if prop == "P1":
        return float(abs(y[0]) - tau)
    return float(p2_margin(y) if prop == "P2" else -ETA - y[0])


def check(net: str, prop: str, x: np.ndarray, lo: np.ndarray, hi: np.ndarray, tau: float | None = None) -> dict:
    kind = KIND[prop]
    x = np.clip(np.asarray(x, dtype=np.float64), lo, hi)  # verifiers may step outside by rounding
    f64 = build(load(net), kind).double()
    with torch.no_grad():
        m64 = margin(prop, f64(torch.from_numpy(x[None]))[0].numpy(), tau)
        m_int = margin(prop, f64(torch.from_numpy(np.rint(x)[None]))[0].numpy(), tau)
    sess = ort.InferenceSession(str(onnx_path(net, kind)))
    m_onnx = margin(prop, sess.run(None, {"x": x[None].astype(np.float32)})[0][0], tau)
    if m64 <= -TOL:
        cls = "spurious"
    elif m64 < TOL or m_onnx <= 0:
        cls = "borderline"
    else:
        cls = "real"
    # m_int: the nearest integer profile, which is what the enumeration counts.
    return {"cex": cls, "m64": m64, "m_onnx": m_onnx, "m_int": m_int}
