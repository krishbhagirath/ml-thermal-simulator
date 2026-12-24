"""Fill the result tables in README.md and report/REPORT.md from results/*.json (nothing is typed by hand).
Text between <!-- auto:NAME --> and <!-- /auto --> is replaced."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def j(name: str) -> dict:
    return json.loads((RES / name).read_text())


R = j("compare.json")
TF = next((k.split("|")[3] for k in R if k.startswith("lowo|") and "thermtf" in k), None)
LABEL = {"phys-layout": "**Ours** (7 physical inputs, chip layout)", "phys-pca": "Ours without the chip layout",
         "ridge170": "Linear model, all 170 columns", "mean": "Average map", "copy": "Copy the nearest frame (no model)",
         TF: "ThermTransformer, rebuilt from the paper"}


def cell(proto: str, part: str, sens: str, model: str | None, key: str = "rmse", ci: bool = True) -> str:
    r = R.get(f"{proto}|{part}|{sens}|{model}")
    if r is None:
        return "–"
    v, lo, hi = r[key]
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]" if ci else f"{v:.2f}"


def main_table() -> str:
    rows = ["| Model | Unseen programs, map error (°C) | Hottest point error (°C) | Random frames (°C) |", "|---|---|---|---|"]
    for m in ("phys-layout", "phys-pca", "ridge170", TF, "mean", "copy"):
        if m:
            unseen = "not possible" if m == "copy" else cell("lowo", "confirm", "sensors", m)
            rows.append(f"| {LABEL[m]} | {unseen} | {cell('lowo', 'confirm', 'sensors', m, 'peak_err', False)} | "
                        f"{cell('rand', 'all', 'sensors', m, ci=False)} |")
    return "\n".join(rows)


def pair(a: str, b: str, part: str) -> tuple[float, float, float, int, int, float]:
    A = R[f"lowo|{part}|sensors|{a}"]["per_workload_rmse"]
    B = R[f"lowo|{part}|sensors|{b}"]["per_workload_rmse"]
    d = np.array([A[k] - B[k] for k in sorted(A)])
    s = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    return float(d.mean()), *map(float, np.quantile(s, [0.025, 0.975])), int((d < 0).sum()), len(d), float(wilcoxon(d).pvalue)


def pairs() -> str:
    out = ["| Comparison on the 9 confirmation programs | Difference (°C) | Better on | p (Wilcoxon) |", "|---|---|---|---|"]
    for b in ("ridge170", TF, "phys-pca"):
        if b:
            d, lo, hi, w, n, p = pair("phys-layout", b, "confirm")
            out.append(f"| Ours minus {LABEL[b].replace('**', '')} | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {w} of {n} | {p:.3f} |")
    return "\n".join(out)


def few() -> str:
    rows = ["| Real programs used for training | Real data only (°C) | Simulation + real (°C) |", "|---|---|---|"]
    for k in (0, 1, 2, 3, 5, 10):
        rows.append(f"| {k} | {'not possible' if k == 0 else cell(f'kk{k}', 'confirm', 'sensors', 'few-real')} | "
                    f"{cell(f'kk{k}', 'confirm', 'sensors', 'few-sim')} |")
    return "\n".join(rows)


def nosens() -> str:
    rows = ["| Model, no temperature sensors | Unseen programs (°C) |", "|---|---|"]
    return "\n".join(rows + [f"| {LABEL[m]} | {cell('lowo', 'confirm', 'no-sensors', m)} |" for m in ("phys-layout", "ridge170")])


def unc() -> str:
    u = j("uncertainty_all.json")
    rows = ["| How the 90% range is set | Width | Frames covered | Programs where it holds | Worst program |", "|---|---|---|---|---|"]
    for k, n in (("frame", "Every frame counted as independent (usual shortcut)"), ("workload", "Each program counted once (ours)")):
        a, b = u[f"dev_{k}"], u[f"confirm_{k}"]
        n1, n2 = a["of"], b["of"]
        rows.append(f"| {n} | ±{(a['mean_radius_c'] * n1 + b['mean_radius_c'] * n2) / (n1 + n2):.1f} °C | "
                    f"{(a['mean_coverage'] * n1 + b['mean_coverage'] * n2) / (n1 + n2):.0%} | "
                    f"{a['workloads_meeting_target'] + b['workloads_meeting_target']} of {n1 + n2} | "
                    f"{min(a['worst_coverage'], b['worst_coverage']):.0%} |")
    return "\n".join(rows)


def physics() -> str:
    v = j("physics_validation.json")
    t = [e for e in v["experiments"].values() if not e["used_for_fit"]]
    big = max(t, key=lambda e: e["steady_rmse_c"])
    rest = max(e["steady_rmse_c"] for e in t if e is not big)
    return (f"Constants fitted on {len(v['fitted_on'])} experiments, then {len(t)} unseen heater layouts predicted from measured watts: "
            f"**{v['test_steady_rmse_c']:.1f} °C** error once settled ({v['test_steady_percent_of_max_rise']:.1f}% of the largest rise), "
            f"{v['test_heating_rmse_c']:.1f} °C while heating up. {len(t) - 1} of {len(t)} layouts are within {rest:.1f} °C; the exception is "
            f"{big['power_step_w']:.0f} W across all heaters, off by {big['steady_rmse_c']:.1f} °C.")


def chip2() -> str:
    c = j("second_chip.json")
    return "\n".join(["| Model on the Intel i5-3337U (5 programs) | Unseen programs (°C) |", "|---|---|"] +
                     [f"| {n[0].upper() + n[1:]} | {np.mean([x['rmse'] for x in r.values()]):.2f} |" for n, r in c.items()])


BLOCKS = {"main": main_table, "pairs": pairs, "few": few, "nosens": nosens, "unc": unc, "physics": physics, "chip2": chip2}

if __name__ == "__main__":
    for f in (ROOT / "README.md", ROOT / "report" / "REPORT.md"):
        if f.exists():
            s = f.read_text(encoding="utf-8")
            for name, fn in BLOCKS.items():
                if f"<!-- auto:{name} -->" in s:
                    s = re.sub(rf"(<!-- auto:{name} -->\n).*?(<!-- /auto -->)", lambda m, t=fn(): f"{m[1]}{t}\n{m[2]}", s, flags=re.S)
            f.write_text(s, encoding="utf-8", newline="\n")
            print("updated", f.name)
