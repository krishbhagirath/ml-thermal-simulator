"""The whole final evaluation, unattended and resumable (finished runs are skipped, long fits resume).

The only remaining choice, the transformer's settings, is made here by a fixed rule: lowest mean error on the DEV
tuning folds. The CONFIRM workloads are scored after that."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
TF = ("thermtf-w16-lr1e4", "thermtf-w16-lr1e3", "thermtf-w32-lr1e4")


def step(*a: str) -> None:
    t = time.time()
    print(f"=== {' '.join(a)}", flush=True)
    subprocess.run([sys.executable, "-u", "-W", "ignore", *a], cwd=ROOT, check=True)
    print(f"=== done in {(time.time() - t) / 60:.1f} min", flush=True)


def main() -> None:
    c = "scripts/compare.py"
    step(c, "--protocol", "tune", "--folds", "3", "--models", ",".join(TF))
    from compare import load

    err = {m: [v["rmse"] for r in load() if r["model"] == m and r["protocol"] == "tune" for v in r["per_workload"].values()] for m in TF}
    best = min(TF, key=lambda m: sum(err[m]) / len(err[m]))
    print("DEV tuning error:", {m: round(sum(e) / len(e), 2) for m, e in err.items()}, "->", best, flush=True)
    step(c, "--protocol", "lowo", "--models", "phys-layout,phys-pca,ridge170,mean,few-sim")
    step(c, "--protocol", "lowo", "--models", "phys-layout,phys-pca,ridge170", "--sensors", "0")
    step(c, "--protocol", "rand", "--models", "copy,ridge170,phys-layout,phys-pca,mean", "--seeds", "3")
    step(c, "--protocol", "k", "--models", "few-sim", "--ks", "0")
    step(c, "--protocol", "k", "--models", "few-sim,few-real", "--ks", "1,2,3,5,10")
    step(c, "--summarize")
    step("scripts/uncertainty.py", "--set", "all")
    step(c, "--protocol", "rand", "--models", best, "--seeds", "2")
    step(c, "--protocol", "lowo", "--models", best)
    step(c, "--summarize")
    step("scripts/make_figures.py")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
