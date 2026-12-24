"""Generate the simulated training set (parallel, deterministic) -> data/cache/sim_v1.npz (never committed)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def rig(args):
    import numpy as np

    from thermal_research.physics.chip import ChipSampler

    i, n, seed = args
    r = ChipSampler(np.random.default_rng([seed, i]))
    s = [r.sample() for _ in range(n)]
    return i, np.array([x[0] for x in s]), np.stack([x[1] for x in s])


def main():
    import multiprocessing as mp

    import numpy as np

    p = argparse.ArgumentParser()
    p.add_argument("--rigs", type=int, default=150)
    p.add_argument("--per-rig", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=str(ROOT / "data" / "cache" / "sim_v1.npz"))
    a = p.parse_args()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        r = sorted(pool.imap_unordered(rig, [(i, a.per_rig, a.seed) for i in range(a.rigs)]), key=lambda x: x[0])
    np.savez(a.out, F=np.concatenate([x[1] for x in r]), Y=np.concatenate([x[2] for x in r]),
             group=np.repeat([x[0] for x in r], a.per_rig))
    print(f"{a.rigs * a.per_rig} samples -> {a.out}")


if __name__ == "__main__":
    main()
