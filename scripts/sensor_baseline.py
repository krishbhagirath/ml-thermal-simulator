"""Is the model better than simply reading the chip's own hottest sensor? Hottest-point error, unseen programs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from thermal_research.data import pcm, splits, ucr  # noqa: E402

cd = ucr.load_chip("i7")
dev, conf = splits.dev_confirm_workloads()
hot = pcm.core_temp_c(cd.X).max(1)
peak = cd.Y.reshape(cd.n, -1).max(1)
ours = json.loads((ROOT / "results" / "compare.json").read_text())
out = {}
for part, ws in (("dev", dev), ("confirm", conf)):
    raw, cal = [], []
    for w in ws:
        te = cd.group == w
        slope, icpt = np.polyfit(hot[~te], peak[~te], 1)  # correct the sensor using every other program
        raw.append(np.abs(hot[te] - peak[te]).mean())
        cal.append(np.abs(slope * hot[te] + icpt - peak[te]).mean())
    out[part] = {"hottest sensor as read": float(np.mean(raw)), "hottest sensor, corrected": float(np.mean(cal)),
                 "ours": ours[f"lowo|{part}|sensors|phys-layout"]["peak_err"][0]}
    print(part, {k: round(v, 2) for k, v in out[part].items()}, "| corrected sensor per program:", np.round(cal, 1))
(ROOT / "results" / "sensor_baseline.json").write_text(json.dumps(out, indent=1))
