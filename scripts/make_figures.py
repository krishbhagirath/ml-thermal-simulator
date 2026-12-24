"""Every figure in the README, drawn from results/*.json (and the local data for the example maps)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from thermal_research.viz import figures  # noqa: E402
from thermal_research.viz.figures import PALETTE, plt  # noqa: E402

FIG = ROOT / "results" / "figures"
NAMES = {"copy": "copy nearest frame\n(no model)", "thermtf": "ThermTransformer\n(rebuilt)", "ridge170": "linear,\nall 170 columns",
         "phys-pca": "ours, no layout", "phys-layout": "ours", "mean": "average map"}


def leakage(R: dict) -> None:
    order = [m for m in ("copy", "thermtf", "ridge170", "phys-layout")]
    figures.style()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for off, (proto, lab, col) in enumerate((("rand|all", "random frames (leaky)", PALETTE[5]), ("lowo|confirm", "unseen workload", PALETTE[0]))):
        for i, m in enumerate(order):
            r = next((v for k, v in R.items() if k.startswith(f"{proto}|sensors|{m}")), None)
            if r is None:
                if off:
                    ax.text(i + 0.2, 0.15, "not possible", rotation=90, ha="center", va="bottom", fontsize=7, color="#555")
                continue
            v, lo, hi = r["rmse"]
            ax.bar(i + (off - 0.5) * 0.4, v, 0.38, color=col, yerr=[[v - lo], [hi - v]], capsize=3, label=lab if i == 1 else None)
            ax.text(i + (off - 0.5) * 0.4, hi + 0.12, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(order)), [NAMES[m] for m in order])
    ax.set_ylabel("map error, RMSE (°C)")
    ax.set_title("Random-frame testing hides how models do on new programs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "leakage_vs_unseen.png")
    plt.close(fig)


def few_shot(R: dict) -> None:
    figures.style()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for m, lab, col in (("few-real", "real recordings only", PALETTE[1]), ("few-sim", "simulation + real", PALETTE[0])):
        pts = sorted((int(k.split("|")[0].lstrip("k")), v["rmse"]) for k, v in R.items() if k.startswith("k") and k.endswith(m))
        if pts:
            x, v = [p[0] for p in pts], np.array([p[1] for p in pts])
            ax.plot(x, v[:, 0], "o-", color=col, label=lab)
            ax.fill_between(x, v[:, 1], v[:, 2], color=col, alpha=0.15)
    ax.set_xlabel("real workloads used for training")
    ax.set_ylabel("error on 9 unseen workloads (°C)")
    ax.set_title("Simulation helps most when real data is scarce")
    ax.set_ylim(0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "few_shot.png")
    plt.close(fig)


def examples() -> None:
    from thermal_research.data import splits, ucr
    from thermal_research.models.levelpattern import BLOCKS, LevelPattern, physical_inputs

    cd = ucr.load_chip("i7")
    F, (_, conf) = physical_inputs(cd), splits.dev_confirm_workloads()
    spread = [np.ptp(cd.Y[cd.group == w][50]) for w in conf]
    pick = [conf[i] for i in np.argsort(spread)[::-1][:3]]  # three workloads with the strongest patterns
    figures.style()
    fig, ax = plt.subplots(3, 4, figsize=(9, 8))
    for r, w in enumerate(pick):
        m = LevelPattern("layout").fit(cd, F, np.flatnonzero(cd.group != w))
        i = np.flatnonzero(cd.group == w)[50]
        p, t = m.predict(F[[i]])[0], cd.Y[i]
        lo, hi = min(p.min(), t.min()), max(p.max(), t.max())
        for c, (img, title, kw) in enumerate(((t, f"{cd.workloads[w]}: camera", dict(cmap="inferno", vmin=lo, vmax=hi)),
                                              (p, "predicted (program never seen)", dict(cmap="inferno", vmin=lo, vmax=hi)),
                                              (p - t, "error", dict(cmap="RdBu_r", vmin=-5, vmax=5)))):
            im = ax[r, c].imshow(img, **kw)
            ax[r, c].set_title(title, fontsize=8)
            ax[r, c].axis("off")
            fig.colorbar(im, ax=ax[r, c], fraction=0.05)
        a = m.coefficients(F[[i]])[0]
        ax[r, 3].barh(BLOCKS, a / max(a.sum(), 1e-9), color=PALETTE[0])
        ax[r, 3].invert_yaxis()
        ax[r, 3].set_title("inferred share of heat (relative)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "examples.png")
    plt.close(fig)


if __name__ == "__main__":
    R = json.loads((ROOT / "results" / "compare.json").read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    leakage(R)
    few_shot(R)
    examples()
    print("figures written")
