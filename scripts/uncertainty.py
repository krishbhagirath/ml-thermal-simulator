"""Do the error ranges hold on unseen workloads? Every model that calibrates workload i's range is trained
without i, and each calibration error comes from a workload its model never saw (all leave-two-out pairs)."""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from thermal_research.data import splits, ucr  # noqa: E402
from thermal_research.models.levelpattern import SimPriorModel, physical_inputs  # noqa: E402
from thermal_research.uq.conformal import frame_radius, workload_radius  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=["dev", "all"], default="dev")
    p.add_argument("--alpha", type=float, default=0.1)
    a = p.parse_args()
    dev, conf = splits.dev_confirm_workloads()
    use = sorted(dev if a.set == "dev" else dev + conf)
    cd = ucr.load_chip("i7")
    F = physical_inputs(cd)
    sim = str(ucr.data_root() / "cache" / "sim_v1.npz")
    peak = cd.Y.reshape(cd.n, -1).max(1)
    rows = {w: np.flatnonzero(cd.group == w) for w in use}

    def errors(out: tuple[int, ...]) -> dict[int, np.ndarray]:
        tr = np.concatenate([rows[w][::2] for w in use if w not in out])
        m = SimPriorModel(sim).fit(cd, F, tr)
        return {w: m.predict(F[rows[w]]).reshape(len(rows[w]), -1).max(1) - peak[rows[w]] for w in out}

    pair = {}
    for i, j in combinations(use, 2):
        e = errors((i, j))
        pair[i, j], pair[j, i] = e[j], e[i]  # pair[i, j]: error on j from a model that never saw i or j
    res = {}
    for i in use:
        e, cal = errors((i,))[i], [pair[i, j] for j in use if j != i]
        res[cd.workloads[i]] = {"set": "dev" if i in dev else "confirm", "mean_abs_peak_error": float(np.abs(e).mean())}
        for n, f in (("frame", frame_radius), ("workload", workload_radius)):
            r = f(cal, a.alpha)
            res[cd.workloads[i]][n] = {"radius_c": r, "coverage": float((np.abs(e) <= r).mean())}
    out = {"target": 1 - a.alpha, "workloads": res}
    for s in ("dev", "confirm"):
        sel = [v for v in res.values() if v["set"] == s]
        for n in ("frame", "workload") if sel else ():
            cov = np.array([v[n]["coverage"] for v in sel])
            out[f"{s}_{n}"] = {"mean_radius_c": float(np.mean([v[n]["radius_c"] for v in sel])),
                               "mean_coverage": float(cov.mean()), "workloads_meeting_target": int((cov >= 1 - a.alpha).sum()),
                               "of": len(sel), "worst_coverage": float(cov.min())}
            o = out[f"{s}_{n}"]
            print(f"{s:7s} {n:8s} +-{o['mean_radius_c']:.1f} C  covers {o['mean_coverage']:.0%} of frames, "
                  f"target met on {o['workloads_meeting_target']}/{o['of']} workloads, worst {o['worst_coverage']:.0%}")
    (ROOT / "results" / f"uncertainty_{a.set}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
