"""Final comparison on the i7-8650U. Resumable: every finished run is appended to runs/compare/results.jsonl.

Protocols
  lowo : hold out one workload, train on the other 18. DEV and CONFIRM workloads are reported separately (D-011).
  rand : random 80/20 frames (what leaky evaluation looks like).
  k    : train on k DEV workloads, test on all CONFIRM workloads.
  tune : lowo inside DEV only; the only protocol allowed for choosing settings.

  python scripts/compare.py --protocol lowo --models phys-layout,phys-pca,ridge170 --workers 3
  python scripts/compare.py --summarize
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUN = ROOT / "runs" / "compare"
CACHE = RUN / "results.jsonl"
KEYS = ("rmse", "peak_err", "hotspot_mm", "corr", "mae")
_CD = None


def init(threads: int) -> None:
    global _CD
    import torch

    from thermal_research.data import ucr

    torch.set_num_threads(threads)
    _CD = ucr.load_chip("i7")


def key(t: dict) -> str:
    return f"{t['model']}|{t['protocol']}|{t['tag']}|{'s' if t['sensors'] else 'ns'}|seed{t['seed']}"


def tasks(a) -> list[dict]:
    from thermal_research.data import splits

    dev, conf = splits.dev_confirm_workloads()
    out = []
    for m in a.models.split(","):
        for sens in [bool(int(s)) for s in a.sensors.split(",")]:
            for seed in range(a.seeds):
                base = {"model": m, "protocol": a.protocol, "sensors": sens, "seed": seed}
                if a.protocol in ("lowo", "tune"):
                    held = sorted(dev + conf) if a.protocol == "lowo" else (dev[: a.folds] if a.folds else dev)
                    out += [{**base, "tag": f"h{h}", "held": h} for h in held]
                elif a.protocol == "rand":
                    out.append({**base, "tag": "r"})
                else:
                    for k in [int(x) for x in a.ks.split(",")]:
                        for d, c in enumerate(splits.calibration_draws(len(dev), k, a.draws) if k else [()]):
                            out.append({**base, "tag": f"k{k}d{d}", "k": k, "cal": [dev[i] for i in c]})
    return out


def run(t: dict) -> dict:
    import numpy as np

    from thermal_research.data import splits
    from thermal_research.data.features import Standardizer, windowed
    from thermal_research.evaluation import metrics
    from thermal_research.models.baselines import CopyNearest, MeanMap, RidgePCA
    from thermal_research.models.blackbox import TorchRegressor
    from thermal_research.data.ucr import data_root
    from thermal_research.models.levelpattern import LevelPattern, SimPriorModel, physical_inputs

    cd, t0 = _CD, time.perf_counter()
    dev, conf = splits.dev_confirm_workloads()
    if t["protocol"] == "tune":
        cd = cd.subset(np.flatnonzero(np.isin(cd.group, dev)))
    if t["protocol"] in ("lowo", "tune"):
        s = splits.lowo(cd.group, cd.frame, t["held"])
        train, val, test = s.train, s.val, s.test
    elif t["protocol"] == "rand":
        s = splits.random_frames(cd.n, 0.2, seed=t["seed"])
        cut = np.random.default_rng(t["seed"]).permutation(s.train)
        train, val, test = np.sort(cut[len(cut) // 8 :]), np.sort(cut[: len(cut) // 8]), s.test
    else:
        test = np.flatnonzero(np.isin(cd.group, conf))
        train = val = np.array([], dtype=int)  # k = 0: simulation only
        if t["cal"]:
            s = splits.calibration_split(cd.group, cd.frame, tuple(t["cal"]))
            train, val = s.train, s.val
    both = np.sort(np.concatenate([train, val]))
    name, chosen = t["model"], None
    if name in ("few-sim", "few-real"):  # few-shot pair: identical models, with and without the simulation prior
        F, sim = physical_inputs(cd, True), str(data_root() / "cache" / "sim_v1.npz")
        m = SimPriorModel(sim, 1e-2, True) if name == "few-sim" else SimPriorModel(sim, 1e-4, False)
        m.fit(cd, F, both)
        pred, chosen = m.predict(F[test]), m.chosen_
    elif name.startswith("phys-"):  # tunes by inner cross-validation, so it can use train + val
        F = physical_inputs(cd, t["sensors"])
        m = LevelPattern(name.split("-")[1], t["sensors"]).fit(cd, F, both)
        pred, chosen = m.predict(F[test]), m.chosen_
    elif name == "mean":
        pred = MeanMap().fit(None, cd.Y[both]).predict(cd.X[test])
    elif name == "copy":
        pred = CopyNearest().fit(None, cd.Y[both], cd.group[both], cd.frame[both]).predict(
            cd.X[test], group=cd.group[test], frame=cd.frame[test])
    else:
        drop = None if t["sensors"] else np.array([28] + list(range(57, 170, 16)))  # every TEMP column
        if name == "ridge170":
            Z = Standardizer().fit(cd.X[both], drop).transform(cd.X)
            m = RidgePCA().fit(Z[both], cd.Y[both], group=cd.group[both])
        else:
            kind, *opt = name.split("-")  # e.g. thermtf-w16-lr1e4
            w = next((int(o[1:]) for o in opt if o.startswith("w")), 1)
            lr = next((float(o[2:].replace("e", "e-")) for o in opt if o.startswith("lr")), 1e-3)
            Z = np.clip(Standardizer().fit(cd.X[train], drop).transform(cd.X), -5, 5)  # tame unseen extremes
            Z = windowed(Z, cd.group, cd.frame, w)
            m = TorchRegressor(kind, cd.shape, max_epochs=80 if kind == "thermtf" else 300, lr=lr,
                               batch=32 if kind == "thermtf" else 64, patience=10 if kind == "thermtf" else 30,
                               seed=t["seed"], window=w)
            m.ckpt_path, m.ckpt_every = RUN / "ckpt" / (key(t).replace("|", "_") + ".pt"), 5
            m.fit(Z[train], cd.Y[train], val=(Z[val], cd.Y[val]))
        pred, chosen = m.predict(Z[test]), m.chosen_
    fm = metrics.frame_metrics(pred, cd.Y[test], cd.pitch_mm)
    pw = metrics.per_workload({k: fm[k] for k in KEYS}, cd.group[test])
    return {**t, "key": key(t), "seconds": round(time.perf_counter() - t0, 1), "chosen": chosen,
            "per_workload": {str(k): v for k, v in pw.items()}}


def load() -> list[dict]:
    return [json.loads(x) for x in CACHE.read_text().splitlines() if x.strip()] if CACHE.exists() else []


def summarize() -> None:
    import numpy as np

    from thermal_research.data import splits

    dev, conf = splits.dev_confirm_workloads()
    cells: dict = {}
    for r in load():
        part = f"k{r['k']}" if r["protocol"] == "k" else ""
        for w, m in r["per_workload"].items():
            sets = ["all"] if r["protocol"] in ("rand", "tune") else ["dev" if int(w) in dev else "confirm"]
            for s in sets:
                c = cells.setdefault((r["protocol"] + part, s, "sensors" if r["sensors"] else "no-sensors", r["model"]), {})
                c.setdefault(int(w), []).append(m)
    rng, out = np.random.default_rng(0), {}
    for c, byw in sorted(cells.items()):  # workloads are the statistical unit
        row = {"workloads": len(byw), "runs": sum(len(v) for v in byw.values())}
        for k in KEYS:
            v = np.array([np.mean([m[k] for m in ms]) for ms in byw.values()])
            b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1)
            row[k] = [float(v.mean()), *map(float, np.quantile(b, [0.025, 0.975]))]
        row["per_workload_rmse"] = {str(w): float(np.mean([m["rmse"] for m in ms])) for w, ms in byw.items()}
        out["|".join(c)] = row
        print(f"{' | '.join(c):58s} RMSE {row['rmse'][0]:5.2f} [{row['rmse'][1]:.2f}, {row['rmse'][2]:.2f}]  "
              f"peak {row['peak_err'][0]:5.2f}  hotspot {row['hotspot_mm'][0]:4.2f} mm  ({row['workloads']} workloads)")
    (ROOT / "results" / "compare.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", choices=["lowo", "rand", "k", "tune"], default="lowo")
    p.add_argument("--models", default="phys-layout,phys-pca,ridge170")
    p.add_argument("--sensors", default="1")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--folds", type=int, default=0)
    p.add_argument("--ks", default="1,3,5,10")
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.summarize:
        return summarize()
    import multiprocessing as mp

    RUN.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in load()}
    todo = [t for t in tasks(a) if key(t) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already saved)", flush=True)
    with mp.get_context("spawn").Pool(a.workers, initializer=init, initargs=(a.threads,)) as pool:
        for i, r in enumerate(pool.imap_unordered(run, todo), 1):
            with open(CACHE, "a") as f:
                f.write(json.dumps(r) + "\n")
            e = sum(v["rmse"] for v in r["per_workload"].values()) / len(r["per_workload"])
            print(f"[{i}/{len(todo)}] {r['key']:40s} {e:6.2f} C  {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
