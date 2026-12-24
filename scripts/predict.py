"""Turn live telemetry into a heat map.

  python scripts/predict.py --log my_pcm_log.csv --out heat.png     # a real Intel PCM log from an i7-8650U
  python scripts/predict.py --workload gimp --frame 50              # a recorded example, scored against the camera
  add --sim-only to use the physics simulation alone (no infrared training data)

The map shows a bare chip in the dataset's lab rig (heatsink removed, cooled from below), not a boxed laptop.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from thermal_research.data import ucr  # noqa: E402
from thermal_research.data.pcm_log import model_inputs, read_pcm_log  # noqa: E402
from thermal_research.models.levelpattern import SimPriorModel, physical_inputs  # noqa: E402
from thermal_research.viz import figures  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--log")
    src.add_argument("--workload")
    p.add_argument("--frame", type=int, default=-1, help="row of the log or frame of the workload (default: last)")
    p.add_argument("--sim-only", action="store_true")
    p.add_argument("--out", default="heat.png")
    a = p.parse_args()
    cd = ucr.load_chip("i7")
    F, held, truth = physical_inputs(cd), -1, None
    if a.workload:
        if a.workload not in cd.workloads:
            p.error(f"unknown workload; choose from: {', '.join(cd.workloads)}")
        held = cd.workloads.index(a.workload)  # never train on the example being shown
        i = np.flatnonzero(cd.group == held)[a.frame]
        x, truth = F[[i]], cd.Y[i]
    else:
        x = model_inputs(*read_pcm_log(a.log))[[a.frame]]
    rows = np.array([], dtype=int) if a.sim_only else np.flatnonzero(cd.group != held)
    y = SimPriorModel(str(ucr.data_root() / "cache" / "sim_v1.npz")).fit(cd, F, rows).predict(x)[0]
    r, c = np.unravel_index(y.argmax(), y.shape)
    unc = ROOT / "results" / "uncertainty_all.json"
    pm = f" +-{json.loads(unc.read_text())['confirm_workload']['mean_radius_c']:.0f}" if unc.exists() and not a.sim_only else ""
    print(f"hottest point {y.max():.1f}{pm} C at {r * cd.pitch_mm:.1f} mm down, {c * cd.pitch_mm:.1f} mm across; chip average {y.mean():.1f} C")
    maps, names = [y], ["predicted"]
    if truth is not None:
        print(f"camera says {truth.max():.1f} C; map error {np.sqrt(((y - truth) ** 2).mean()):.2f} C (this program was not used for training)")
        maps, names = [truth, y], [f"{a.workload}: camera", "predicted"]
    figures.map_panel(maps, names, Path(a.out))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
