"""End-to-end check of the shipped browser engine (app/heat.js) on real logs from the thermal test chip.

The tool sees what a laptop would log: total watts and the hottest of 4 corner sensors over time, plus the layout and
how the watts split. It learns the cooling from that one log, then predicts all 16 measured spots at the moment the log ends."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import validate_physics as v  # noqa: E402

PITCH = 10.23 / 4
JS = """const H=require('./app/heat.js');const D=JSON.parse(require('fs').readFileSync(0));console.log(JSON.stringify(D.map(d=>{
const one=H.solve(d.chip,d.blocks,{air:0,resistance:0});const own=Math.max(...d.corners.map(s=>H.at(one,s[0],s[1])))/one.total;
const f=H.learnCooling(d.log,own);const r=H.solve(d.chip,d.blocks,{air:f.air,resistance:f.resistance,cooler:f.cooler});
const even=d.blocks.map(b=>({...b,watts:one.total/16}));
const w=H.inferWatts(d.chip,even,f.cooler,d.final.map((c,i)=>({block:i,celsius:c})),one.total,even.map((_,i)=>i));
return {f,w,T:d.spots.map(s=>H.at(r,s[0],s[1])),max:r.max}})))"""


def main() -> None:
    c = json.loads((ROOT / "results" / "physics_validation.json").read_text())["constants"]
    chip = {"width": 10.23, "height": 10.23, "sheet": c["die_W_per_K"], "contact": c["die_to_sink_W_per_K_cell"] / (PITCH * 1e-3) ** 2}
    raw, jobs, truth = v.load(), [], []
    spots = [[(j + 0.5) * PITCH, (i + 0.5) * PITCH] for i in range(4) for j in range(4)]
    for group in ("heatsink_with_fan", "heatsink"):
        for name in sorted(k.split("|")[1] for k in raw if k.startswith(group + "|")):
            x = raw[f"{group}|{name}"]
            e = v.phases(x, 10.0)
            s = (x[:, :16] * x[:, 16:32]).sum(1)
            use = slice(3, int(np.flatnonzero(s > 3.3)[-1]) - 2)
            jobs.append({"chip": chip, "spots": spots, "corners": [spots[i] for i in v.FOUR],
                         "blocks": [{"x": j * PITCH, "y": i * PITCH, "w": PITCH, "h": PITCH, "watts": float(e["high"][i, j])} for i in range(4) for j in range(4)],
                         "log": {"seconds": (np.arange(len(x)) * 2.0)[use].tolist(), "watts": s[use].astype(float).tolist(),
                                 "hottest": x[use, 32:][:, v.FOUR].max(1).astype(float).tolist()}})
            jobs[-1]["watt_truth"] = [float(q) for q in e["high"].ravel()]
            jobs[-1]["final"] = e["T"][-10:].mean(0).astype(float).tolist()
            truth.append((group, name, e["T"][-10:].mean(0), float(e["high"].sum()), float(e["t"][-1] / 60)))
    keep = [i for i, t in enumerate(truth) if t[3] > 6.5]  # smaller power changes are refused by the tool
    r = json.loads(subprocess.run(["node", "-e", JS], input=json.dumps([jobs[i] for i in keep]), capture_output=True, text=True, check=True, cwd=ROOT).stdout)
    out: dict = {}
    for i, a in zip(keep, r):
        group, name, T, w, mins = truth[i]
        out.setdefault("fan on" if "fan" in group else "fan off", {})[name] = {
            "watts": w, "minutes": mins, "learned_C_per_W": a["f"]["resistance"], "learned_air_C": a["f"]["air"], "log_error_c": a["f"]["error"], "settled": a["f"]["settled"],
            "map_rmse_c": float(np.sqrt(np.mean((np.array(a["T"]) - T) ** 2))), "hottest_error_c": float(max(a["T"]) - T.max()),
            "watts_rmse": float(np.sqrt(np.mean((np.array(a["w"]) - jobs[i]["watt_truth"]) ** 2))), "watts_even_rmse": float(np.std(jobs[i]["watt_truth"])),
            "hottest_sensor_only_c": float(T[v.FOUR].max() - T.max())}
    for g, d in out.items():
        print(g)
        for n, q in d.items():
            print(f"  {n:12s} {q['watts']:5.1f} W {q['minutes']:4.1f} min  cooling {q['learned_C_per_W']:.2f} C/W  air {q['learned_air_C']:5.1f} C  settled {q['settled']:4.0%}  "
                  f"map error {q['map_rmse_c']:5.2f} C  hottest spot {q['hottest_error_c']:+5.1f} C (4 sensors alone {q['hottest_sensor_only_c']:+5.1f})  watts per spot off by {q['watts_rmse']:.2f} (even split {q['watts_even_rmse']:.2f})")
        print(f"  average map error {np.mean([q['map_rmse_c'] for q in d.values()]):.2f} C, hottest spot {np.mean([abs(q['hottest_error_c']) for q in d.values()]):.2f} C vs {np.mean([abs(q['hottest_sensor_only_c']) for q in d.values()]):.2f} C from the sensors; watts per spot off by {np.mean([q['watts_rmse'] for q in d.values()]):.2f} W vs {np.mean([q['watts_even_rmse'] for q in d.values()]):.2f} W if split evenly")
    show = {"fan on": ("hotspot_4", "checkboard", "line_2"), "fan off": ("hotspot_1", "line_2")}
    names = {"hotspot_4": "one hot spot near the centre", "hotspot_1": "one hot spot at the edge", "checkboard": "checkerboard", "line_2": "one hot row"}
    cases = [{"name": f"{names[truth[i][1]].capitalize()}, {g}", "watts": [round(q, 2) for q in jobs[i]["watt_truth"]],
              "measured": [round(q, 1) for q in jobs[i]["final"]], "air": round(out[g][truth[i][1]]["learned_air_C"], 1),
              "resistance": round(out[g][truth[i][1]]["learned_C_per_W"], 2), "cooler": round(a["f"]["cooler"], 1)}
             for i, a in zip(keep, r) for g in show if (("fan on" if "fan" in truth[i][0] else "fan off") == g and truth[i][1] in show[g])]
    (ROOT / "app" / "testchip.js").write_text(
        "/* Measured data: Terraneo, Leva, Fornaciari, SAMOS 2019, doi:10.5281/zenodo.3345878, CC BY 4.0 (averaged from the raw logs).\n"
        "   Generated by scripts/validate_app.py. */\nconst TEST_CHIP = " + json.dumps({"chip": {k: round(q, 5) for k, q in chip.items()}, "cases": cases}) + ";\n",
        encoding="utf-8", newline="\n")
    (ROOT / "results" / "app_validation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
