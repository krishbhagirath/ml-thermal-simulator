"""Main model: predict the map's mean temperature ("level") and its spatial pattern separately, from a few
physically meaningful inputs.

pattern="layout": six non-negative heat sources tied to the chip's real floorplan (4 cores, ring, rest), each
                  spread by heat conduction. Block powers are readable (relative units).
pattern="pca":    the same regression onto principal components of the training maps. This is the control that
                  shows how much of the accuracy is due to the physics layout (on DEV: none, see D-012).

Both use ridge regression tuned by leave-one-training-workload-out.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..data import pcm
from ..data.ucr import ChipData
from ..physics.factor import _nnls_rows, source_operator
from .baselines import _pca

LAMS = tuple(np.logspace(-5, 1, 7))
G_SHEET = 122 * 0.5e-3  # W/K: silicon at 75 C, 0.5 mm die
H_COOL = 1.4e4  # W/m^2/K effective; the fit floor barely depends on it (0.25-0.30 C for 4e3-3e4)
LOW = (37, 31)
# i7-8650U blocks in map pixels (rows, cols): published floorplan aligned on DEV workloads, +-4 px
CORE_BOXES = ((4, 75, 55, 103), (98, 172, 48, 95), (4, 75, 118, 154), (98, 172, 112, 154))
BLOCKS = ("core0", "core1", "core2", "core3", "ring", "rest")


def physical_inputs(cd: ChipData, sensors: bool = True) -> np.ndarray:
    """Causal features. With sensors: 4 core temperatures, package power, smoothed power, hottest core (last)."""
    i5 = cd.chip == "i5"
    P = (pcm.i5_package_power_w(cd.X) if i5 else pcm.package_power_w(cd.X))[:, None]

    def ema(x, t):
        return pcm.causal_mean(x, cd.group, cd.frame, t)

    if i5 and not sensors:
        raise ValueError("sensor-free inputs are only defined for the i7")
    if sensors:
        T = pcm.i5_core_temp_c(cd.X) if i5 else pcm.core_temp_c(cd.X)
        return np.hstack([T, P, ema(P, 12), T.max(1, keepdims=True)])
    act = pcm.core_activity(cd.X)
    ex = act[:, :, 0]
    core_p = ex / np.maximum(ex.sum(1, keepdims=True), 1e-9) * P
    return np.hstack([P, ema(P, 12), ema(P, 40), ema(core_p, 6), ema(act[:, :, 4] / 200, 6),
                      pcm.package_activity(cd.X)[:, 1:]])


def _ridge(A: np.ndarray, T: np.ndarray, lam: float):
    mu, sd = A.mean(0), A.std(0)
    k = sd > 1e-9
    Z = (A[:, k] - mu[k]) / sd[k]
    tm = T.mean(0)
    Wt = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(int(k.sum())), Z.T @ (T - tm))
    return lambda q: ((q[:, k] - mu[k]) / sd[k]) @ Wt + tm


def tuned_ridge(A: np.ndarray, T: np.ndarray, group: np.ndarray):
    """lambda by leave-one-workload-out inside the training rows (time tail if only one workload)."""
    ws = np.unique(group)
    folds = [group == w for w in ws] if len(ws) > 1 else [np.arange(len(group)) >= int(0.8 * len(group))]
    err = [sum(((_ridge(A[~v], T[~v], lam)(A[v]) - T[v]) ** 2).sum() for v in folds) for lam in LAMS]
    lam = LAMS[int(np.argmin(err))]
    return _ridge(A, T, lam), lam


@lru_cache(maxsize=2)
def _layout_operator(hw: tuple[int, int], pitch_m: float):
    M = source_operator(hw, LOW, pitch_m, G_SHEET, H_COOL)
    Mc = M - M.mean(1, keepdims=True)
    S = Mc @ Mc.T
    H, W = hw
    r = ((np.arange(LOW[0]) + 0.5) * H / LOW[0])[:, None]
    c = ((np.arange(LOW[1]) + 0.5) * W / LOW[1])[None]
    cores = [((r >= a) & (r <= b) & (c >= d) & (c <= e)).ravel() for a, b, d, e in CORE_BOXES]
    other = ~np.any(cores, axis=0)
    ring = np.broadcast_to((r > 75) & (r < 98), LOW).ravel() & other
    masks = np.array(cores + [ring, other & ~ring], dtype=float)
    return M, Mc, S, float(np.linalg.eigvalsh(S)[-1]), masks


def fit_layout(Y: np.ndarray, hw: tuple[int, int], pitch_m: float, iters: int = 25):
    """Non-negative source map per floorplan block, fitted to training maps. Returns (U, zero-mean responses)."""
    M, Mc, S, lS, masks = _layout_operator(hw, pitch_m)
    D = (Y - Y.mean(1, keepdims=True)) @ Mc.T
    U = masks / masks.sum(1, keepdims=True)
    A = np.ones((len(Y), len(U)))
    for _ in range(iters):
        s = U.sum(1, keepdims=True) + 1e-12
        U, A = U / s, A * s.T
        A = _nnls_rows(U @ S @ U.T, D @ U.T, A, 6)
        AtA, AtD = A.T @ A, A.T @ D
        step = 1.0 / max(float(np.linalg.eigvalsh(AtA)[-1]) * lS, 1e-12)
        Z, t = U.copy(), 1.0
        for _ in range(15):
            Un = np.maximum(Z - step * (AtA @ Z @ S - AtD), 0) * masks
            tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
            Z, U, t = Un + (t - 1) / tn * (Un - U), Un, tn
    U = U / (U.sum(1, keepdims=True) + 1e-12)
    R = U @ M
    return U, R - R.mean(1, keepdims=True)


class LevelPattern:
    def __init__(self, pattern: str = "layout", sensors: bool = True, rank: int = 10):
        self.pattern, self.sensors, self.rank = pattern, sensors, rank

    def _pattern_inputs(self, F: np.ndarray) -> np.ndarray:
        """The hottest-core input helps the level but hurts the pattern (chosen on DEV), so drop it here."""
        return F[:, :-1] if self.sensors else F

    def fit(self, cd: ChipData, F: np.ndarray, rows: np.ndarray) -> "LevelPattern":
        self.hw = cd.shape
        Y = cd.Y[rows].reshape(len(rows), -1).astype(np.float64)
        level = Y.mean(1, keepdims=True)
        Yc, A, g = Y - level, F[rows], cd.group[rows]
        self.level_, l1 = tuned_ridge(A, level, g)
        if self.pattern == "layout":
            self.U_, self.R_ = fit_layout(Y[::4], cd.shape, cd.pitch_mm * 1e-3)
            T = _nnls_rows(self.R_ @ self.R_.T, Yc @ self.R_.T, np.ones((len(Y), len(self.R_))), 40)
            self.mu_ = np.zeros(Y.shape[1])
            self.fit_floor_ = float(np.sqrt(((T @ self.R_ - Yc) ** 2).mean()))
        else:
            self.mu_ = Yc.mean(0)
            self.R_ = _pca(Yc - self.mu_, min(self.rank, len(Y) - 1))
            T = (Yc - self.mu_) @ self.R_.T
        self.coef_, l2 = tuned_ridge(self._pattern_inputs(A), T, g)
        self.chosen_ = {"lam_level": float(l1), "lam_pattern": float(l2)}
        return self

    def coefficients(self, F: np.ndarray) -> np.ndarray:
        a = self.coef_(self._pattern_inputs(F))
        return np.maximum(a, 0.0) if self.pattern == "layout" else a

    def predict(self, F: np.ndarray) -> np.ndarray:
        out = self.level_(F) + self.mu_ + self.coefficients(F) @ self.R_
        return out.reshape(len(F), *self.hw).astype(np.float32)


@lru_cache(maxsize=1)
def simulation_prior(path: str):
    """Linear model learned from simulated chips only: (mu, sd, W_level, W_pattern, level0, pattern0)."""
    from pathlib import Path

    out = Path(path).with_name("sim_prior.npz")
    if not out.exists():
        z = np.load(path)
        F, Y = z["F"], z["Y"].reshape(len(z["F"]), -1)
        mu, sd = F.mean(0), F.std(0)
        X = (F - mu) / sd
        level = Y.mean(1, keepdims=True)
        Yc = Y - level

        def solve(Z, T):  # features are centred, so the intercept is the target mean
            return np.linalg.solve(Z.T @ Z + 1e-3 * len(Z) * np.eye(Z.shape[1]), Z.T @ T)

        np.savez(out, mu=mu, sd=sd, WL=solve(X, level - level.mean(0)), WP=solve(X[:, :-1], Yc - Yc.mean(0)),
                 l0=level.mean(0), p0=Yc.mean(0))
    z = np.load(out)
    return z["mu"], z["sd"], z["WL"], z["WP"], z["l0"], z["p0"]


class SimPriorModel:
    """Simulation first, then real data: ridge regression pulled towards the simulation-trained weights.

    `trust` is how strongly to hold on to the simulation (0.01, chosen on DEV). With no real rows it predicts
    from simulation alone. use_sim=False is the matched control: same inputs and form, pulled towards zero.
    """

    def __init__(self, sim_path: str, trust: float = 1e-2, use_sim: bool = True):
        self.sim_path, self.trust, self.use_sim = sim_path, trust, use_sim

    def _fit(self, Z, T, W0):
        a, t = Z.mean(0), T.mean(0)
        Zc = Z - a
        W = W0 + np.linalg.solve(Zc.T @ Zc + self.trust * len(Z) * np.eye(Z.shape[1]), Zc.T @ ((T - t) - Zc @ W0))
        return a, t, W

    def fit(self, cd: ChipData, F: np.ndarray, rows: np.ndarray) -> "SimPriorModel":
        self.hw = cd.shape
        self.mu_, self.sd_, WL, WP, l0, p0 = simulation_prior(self.sim_path)
        if len(rows) == 0:
            self.lev_, self.pat_ = (np.zeros(WL.shape[0]), l0, WL), (np.zeros(WP.shape[0]), p0, WP)
        else:
            Z = (F[rows] - self.mu_) / self.sd_
            Y = cd.Y[rows].reshape(len(rows), -1).astype(np.float64)
            level = Y.mean(1, keepdims=True)
            keep = 1.0 if self.use_sim else 0.0
            self.lev_, self.pat_ = self._fit(Z, level, keep * WL), self._fit(Z[:, :-1], Y - level, keep * WP)
        self.chosen_ = {"trust": self.trust, "use_sim": self.use_sim}
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        Z = (F - self.mu_) / self.sd_
        (a, t, W), (b, u, V) = self.lev_, self.pat_
        return (t + (Z - a) @ W + u + (Z[:, :-1] - b) @ V).reshape(len(F), *self.hw).astype(np.float32)
