"""Replication on the Intel i5-3337U (5 workloads). Nothing was tuned on this chip: the recipe is the one frozen
on the i7's development workloads. Leave-one-workload-out."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from thermal_research.data import pcm, splits, ucr  # noqa: E402
from thermal_research.data.features import Standardizer  # noqa: E402
from thermal_research.evaluation import metrics  # noqa: E402
from thermal_research.models.baselines import MeanMap, RidgePCA  # noqa: E402
from thermal_research.models.levelpattern import LevelPattern, physical_inputs  # noqa: E402

cd = ucr.load_chip("i5")
F = physical_inputs(cd)
P = pcm.i5_package_power_w(cd.X)
print(f"package power {P.min():.1f}-{np.quantile(P, 0.95):.1f} W (5th-95th..), TDP 17 W")
res: dict = {}
for w, name in enumerate(cd.workloads):
    s = splits.lowo(cd.group, cd.frame, w)
    tr, te = np.sort(np.concatenate([s.train, s.val])), s.test
    Z = Standardizer().fit(cd.X[tr]).transform(cd.X)
    preds = {"ours": LevelPattern("pca").fit(cd, F, tr).predict(F[te]),
             "linear, all 80 columns": RidgePCA().fit(Z[tr], cd.Y[tr], group=cd.group[tr]).predict(Z[te]),
             "average map": MeanMap().fit(None, cd.Y[tr]).predict(cd.X[te])}
    for m, p in preds.items():
        fm = metrics.frame_metrics(p, cd.Y[te], cd.pitch_mm)
        res.setdefault(m, {})[name] = {k: float(fm[k].mean()) for k in ("rmse", "peak_err", "hotspot_mm", "corr")}
for m, r in res.items():
    v = [x["rmse"] for x in r.values()]
    print(f"{m:24s} RMSE {np.mean(v):5.2f} C  peak {np.mean([x['peak_err'] for x in r.values()]):5.2f} C  per workload {np.round(v, 2)}")
(ROOT / "results" / "second_chip.json").write_text(json.dumps(res, indent=1))
