"""Fast physics-constrained factorisation of measured temperature maps.

    T_t(x) ~= b_t + sum_k a_tk * (U_k M)(x),     a >= 0,  U >= 0

U_k is a low-resolution power map and M = (bilinear upsampling) then (H-spec heat spreading), a fixed linear
operator for a given cooling coefficient h. So every component is the heat response of a non-negative source.

Alternating non-negative least squares on Gram matrices: after one pass over the pixels everything is small
(L = low-res cells, K = blocks), so a fit takes seconds. This replaces an Adam-based fit that stalled at ~4.5 C.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .spectral import SpectralHeat


def source_operator(out_hw: tuple[int, int], low_hw: tuple[int, int], pitch: float, G: float, h: float) -> np.ndarray:
    """(L, P): row j is the temperature-rise map of a unit source (1e5 W/m^2) in low-res cell j."""
    L = low_hw[0] * low_hw[1]
    eye = torch.eye(L, dtype=torch.float64).reshape(L, 1, *low_hw)
    q = F.interpolate(eye, size=out_hw, mode="bilinear", align_corners=False)[:, 0] * 1e5
    th = SpectralHeat(*out_hw, pitch).steady(q, torch.tensor(G, dtype=torch.float64), torch.tensor(h, dtype=torch.float64))
    return th.reshape(L, -1).numpy()


@dataclass
class Factorisation:
    a: np.ndarray  # (n, K) block powers (relative)
    b: np.ndarray  # (n,) base temperature
    U: np.ndarray  # (K, L) low-res power maps
    maps: np.ndarray  # (K, P) temperature response of each block
    rmse: float
    h: float


def _nnls_rows(Gm: np.ndarray, Cx: np.ndarray, A: np.ndarray, sweeps: int) -> np.ndarray:
    """min_{A>=0} ||Y - A F||^2 by coordinate descent; Gm = F F^T (K,K), Cx = Y F^T (n,K)."""
    d = np.maximum(np.diag(Gm), 1e-12)
    for _ in range(sweeps):
        for k in range(len(d)):
            A[:, k] = np.maximum(A[:, k] + (Cx[:, k] - A @ Gm[:, k]) / d[k], 0.0)
    return A


def factorise(Y: np.ndarray, M: np.ndarray, K: int, h: float, iters: int = 60, inner: int = 25, ridge: float = 1e-6,
              seed: int = 0) -> Factorisation:
    """Y: (n, P) maps in deg C; M: (L, P) from `source_operator`."""
    rng = np.random.default_rng(seed)
    n, P = Y.shape
    ym = Y.mean(1, keepdims=True)
    Yc = Y - ym  # b_t is free, so work with spatially centred maps
    mm = M.mean(1, keepdims=True)
    Mc = M - mm
    S = Mc @ Mc.T
    S += ridge * np.trace(S) / len(S) * np.eye(len(S))
    D = Yc @ Mc.T  # (n, L)
    y2 = float((Yc**2).sum())
    lS = float(np.linalg.eigvalsh(S)[-1])
    # start from K distinct frames' own non-negative source estimates
    pick = rng.choice(n, size=K, replace=n < K)
    U = np.maximum(np.linalg.solve(S + 1e-3 * lS * np.eye(len(S)), D[pick].T).T, 0.0) + 1e-6
    A = np.full((n, K), 1.0 / K)
    for _ in range(iters):
        scale = np.sqrt(np.maximum(np.einsum("kl,lm,km->k", U, S, U), 1e-12))
        U /= scale[:, None]
        A *= scale
        A = _nnls_rows(U @ S @ U.T, D @ U.T, A, 8)
        AtA, AtD = A.T @ A, A.T @ D
        step = 1.0 / max(float(np.linalg.eigvalsh(AtA)[-1]) * lS, 1e-12)
        V, t = U.copy(), 1.0
        for _ in range(inner):  # FISTA on U >= 0
            Un = np.maximum(V - step * (AtA @ V @ S - AtD), 0.0)
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
            V = Un + (t - 1) / tn * (Un - U)
            U, t = Un, tn
    A = _nnls_rows(U @ S @ U.T, D @ U.T, A, 40)
    sse = y2 - 2 * float((A * (D @ U.T)).sum()) + float(((A @ (U @ S @ U.T)) * A).sum())
    maps = U @ M
    b = ym[:, 0] - A @ maps.mean(1)
    return Factorisation(A, b, U, maps, float(np.sqrt(max(sse, 0.0) / (n * P))), h)
