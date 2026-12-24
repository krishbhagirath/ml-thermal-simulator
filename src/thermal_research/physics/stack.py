"""Transient two-layer heat model (die over package), solved exactly mode by mode.

    C1 dT1/dt = G1 lap(T1) - g12 (T1 - T2) + q          (die; power enters here)
    C2 dT2/dt = G2 lap(T2) + g12 (T1 - T2) - h2 T2      (package; loses heat to the cooler)

With uniform properties and insulated die edges, the 2-D DCT-II decouples every spatial mode into a 2x2 linear
system, so a constant-power interval of any length is advanced exactly with a 2x2 matrix exponential.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dct import dct_matrix
from .spectral import laplacian_eigs


@dataclass(frozen=True)
class StackParams:
    G1: float  # W/K, die sheet conductance (k * thickness)
    G2: float  # W/K, package sheet conductance
    g12: float  # W/m^2/K, die-to-package
    h2: float  # W/m^2/K, package to cooler (referred to the die area)
    C1: float  # J/m^2/K
    C2: float  # J/m^2/K


class TwoLayerStack:
    def __init__(self, hw: tuple[int, int], pitch_m: float, p: StackParams):
        self.CH, self.CW = dct_matrix(hw[0]), dct_matrix(hw[1])
        lam = laplacian_eigs(*hw) / pitch_m**2
        self.a11 = p.G1 * lam + p.g12
        self.a22 = p.G2 * lam + p.g12 + p.h2
        self.p = p

    def _fwd(self, q):
        return self.CH @ q @ self.CW.T

    def _inv(self, Q):
        return self.CH.T @ Q @ self.CW

    def _steady_modes(self, Q):
        det = self.a11 * self.a22 - self.p.g12**2
        return Q * self.a22 / det, Q * self.p.g12 / det

    def steady(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s1, s2 = self._steady_modes(self._fwd(q))
        return self._inv(s1), self._inv(s2)

    def run(self, q_before: np.ndarray, segments: list[tuple[np.ndarray, float]]) -> list[np.ndarray]:
        """Start at the steady state of `q_before`, apply (power map, seconds) segments, return the die map after each."""
        m = self._steady_modes(self._fwd(q_before))
        # M = -diag(1/C) K for the 2x2 system; closed-form exponential of a 2x2 matrix
        a, b = -self.a11 / self.p.C1, self.p.g12 / self.p.C1
        c, d = self.p.g12 / self.p.C2, -self.a22 / self.p.C2
        half, dif = (a + d) / 2, (a - d) / 2
        r = np.sqrt(dif**2 + b * c)
        out = []
        for q, t in segments:
            s1, s2 = self._steady_modes(self._fwd(q))
            ep, em = np.exp((half + r) * t), np.exp((half - r) * t)
            ch, sh = (ep + em) / 2, (ep - em) / (2 * r)
            x1, x2 = m[0] - s1, m[1] - s2
            m = (s1 + (ch + dif * sh) * x1 + b * sh * x2, s2 + c * sh * x1 + (ch - dif * sh) * x2)
            out.append(self._inv(m[0]))
        return out
