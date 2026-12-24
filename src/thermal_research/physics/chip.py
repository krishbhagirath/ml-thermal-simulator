"""Randomised simulator of the i7-8650U rig: (what the sensors read, package power) -> infrared map.

Every value is drawn from a range taken from published sources or vendor specs, not fitted to the infrared maps
(sources in RESEARCH_NOTES.md). The one alignment choice, which part of the die the camera sees, was made on
DEV workloads. Floorplan: DATE'20 Fig. 10a, flipped vertically to match the camera view.
"""
from __future__ import annotations

import numpy as np

from .stack import StackParams, TwoLayerStack

PITCH_M = 50e-6
DIE = (185, 272)  # pixels: 9.25 x 13.6 mm
VIEW_W = 154  # columns the camera sees
FPS = 60.0
# name: (row0, row1, col0, col1) as fractions of the die; cores in Intel PCM's thread order
BLOCKS = {
    "core0": (0.0, 0.423, 0.201, 0.368), "core1": (0.527, 0.934, 0.201, 0.368),
    "core2": (0.0, 0.423, 0.407, 0.573), "core3": (0.527, 0.934, 0.407, 0.573),
    "ring": (0.423, 0.527, 0.177, 0.597), "agent": (0.0, 0.934, 0.0, 0.175),
    "gpu": (0.0, 0.934, 0.597, 1.0), "ddr": (0.934, 1.0, 0.0, 1.0),
}


def _box(b, jitter, rng):
    r0, r1, c0, c1 = (v + rng.normal(0, jitter) for v in b)
    H, W = DIE
    r0, r1 = sorted((int(np.clip(r0 * H, 0, H - 4)), int(np.clip(r1 * H, 4, H))))
    c0, c1 = sorted((int(np.clip(c0 * W, 0, W - 4)), int(np.clip(c1 * W, 4, W))))
    return r0, max(r1, r0 + 4), c0, max(c1, c0 + 4)


def random_stack(rng: np.random.Generator) -> StackParams:
    def lu(a, b):
        return float(np.exp(rng.uniform(np.log(a), np.log(b))))

    t = rng.uniform(0.4e-3, 0.8e-3)
    return StackParams(G1=rng.uniform(95, 150) * t, G2=lu(0.015, 0.13), g12=lu(1.5e3, 2e4), h2=lu(1.5e3, 6e3),
                       C1=1.75e6 * t, C2=1.8e6 * rng.uniform(0.7e-3, 2.0e-3))


class ChipSampler:
    """One random "virtual rig": fixed materials, layout jitter and sensor offsets; many random activities."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.stack = TwoLayerStack(DIE, PITCH_M, random_stack(rng))
        self.boxes = {k: _box(v, 0.012, rng) for k, v in BLOCKS.items()}
        self.shift = int(rng.integers(0, 9))
        self.t_ref = rng.uniform(25, 40)
        self.offset = rng.normal(0, 2.0, 4)  # vendor spec allows +-5 C
        self.spots = {}
        for c in range(4):  # three recurring hot spots per core [paper-reported: Hot-Trim]
            r0, r1, c0, c1 = self.boxes[f"core{c}"]
            self.spots[c] = [(rng.uniform(r0, r1), rng.uniform(c0, c1), rng.uniform(5, 14)) for _ in range(3)]

    def power_map(self, core_w: np.ndarray, uncore_w: np.ndarray) -> np.ndarray:
        q = np.zeros(DIE)
        yy, xx = np.ogrid[: DIE[0], : DIE[1]]
        for c in range(4):
            r0, r1, c0, c1 = self.boxes[f"core{c}"]
            s = np.full((r1 - r0, c1 - c0), 1.0 / ((r1 - r0) * (c1 - c0)))
            for w, (y, x, sd) in zip(self.mix[c], self.spots[c]):
                g = np.exp(-((yy[r0:r1] - y) ** 2 + (xx[:, c0:c1] - x) ** 2) / (2 * sd * sd))
                s = s + w * g / g.sum()
            q[r0:r1, c0:c1] += core_w[c] * s / s.sum()
        for w, name in zip(uncore_w, ("ring", "agent", "gpu", "ddr")):
            r0, r1, c0, c1 = self.boxes[name]
            q[r0:r1, c0:c1] += w / ((r1 - r0) * (c1 - c0))
        return q / PITCH_M**2

    def _activity(self):
        rng = self.rng
        total = float(np.clip(rng.lognormal(np.log(7), 0.8), 0.7, 30))
        busy = rng.random(4) < rng.choice([0.0, 0.3, 0.6, 1.0])
        lvl = np.where(busy, rng.uniform(0.6, 1.0, 4), rng.uniform(0.0, 0.25, 4)) + 0.02
        un = rng.dirichlet([3, 2, 1, 1]) * rng.uniform(0.12, 0.6 if total < 4 else 0.35)
        return total * (1 - un.sum()) * lvl / lvl.sum(), total * un

    def sample(self):
        """Returns (features matching `physical_inputs`, die map in the camera window)."""
        rng = self.rng
        self.mix = rng.uniform(0, 1.5, (4, 3))
        before, now = self._activity(), self._activity()
        if rng.random() < 0.6:  # most clips continue the same program with some drift
            f = rng.uniform(0.8, 1.2)
            before = (now[0] * f, now[1] * f)
        age = float(np.exp(rng.uniform(np.log(1 / FPS), np.log(20.0))))
        th = self.stack.run(self.power_map(*before), [(self.power_map(*now), age)])[0]
        T = self.t_ref + th
        over = T.max() - 103.0
        if over > 0:  # the real chip throttles near 100 C: scale the rise instead of exceeding it
            k = (103.0 - self.t_ref) / (T.max() - self.t_ref)
            T, before, now = self.t_ref + th * k, tuple(k * b for b in before), tuple(k * b for b in now)
        read = [np.quantile(T[self.boxes[f"core{c}"][0] : self.boxes[f"core{c}"][1],
                              self.boxes[f"core{c}"][2] : self.boxes[f"core{c}"][3]], 0.9) for c in range(4)]
        s = np.minimum(np.round(np.array(read) + self.offset + rng.normal(0, 0.7, 4)), 100.0)
        p_now, p_old = (x[0].sum() + x[1].sum() for x in (now, before))
        ema = p_now + (p_old - p_now) * np.exp(-age * FPS / 12)
        F = np.array([*s, p_now * rng.normal(1, 0.05), ema, s.max()])
        return F, T[:, self.shift : self.shift + VIEW_W].astype(np.float32)


def simulate(n_rigs: int, per_rig: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    F, Y, g = [], [], []
    for i in range(n_rigs):
        rig = ChipSampler(np.random.default_rng([seed, i]))
        for _ in range(per_rig):
            f, y = rig.sample()
            F.append(f)
            Y.append(y)
            g.append(i)
    return np.array(F), np.stack(Y), np.array(g)
