"""Check the heat solver on a real chip with MEASURED power, then test whether it adapts to different cooling.

Data: thermal test chip of Terraneo, Leva and Fornaciari (SAMOS 2019; Zenodo 10.5281/zenodo.3345878, CC BY 4.0).
16 heaters and 16 sensors in a 4x4 grid under a copper heatsink; 13 heater patterns per group:
  heatsink_with_fan : fan on,  30 min at low power, then up to 30 min of the pattern, logged at 10 Hz
  heatsink          : fan off, same protocol; stops early when the chip gets too hot
  chip              : short pulses logged at 1 kHz (fast dynamics)
(The authors' plot.sce files give the sampling rates. An earlier version of this script read the 10 Hz files as 1 kHz.)

A. Learn five constants from 3 fan-on patterns, predict the other 10 (settled, and minute by minute).
B. Fast pulses: silicon heat storage is set from its size and material, never fitted.
C. New cooling: keep the chip constants, refit ONLY the cooling strength from what a laptop would log (total power
   and 4 of the 16 sensors, 2 patterns), then predict all 16 sensors for the other 11 fan-off patterns.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

RAW = ROOT / "data" / "raw" / "polimi_testchip" / "data" / "release"
CACHE = ROOT / "data" / "cache" / "ttc.npz"
RATE = {"chip": 1000.0, "heatsink": 10.0, "heatsink_with_fan": 10.0}
FIT, ADAPT = ("hotspot_1", "line_2", "four"), ("one", "line_1")
FOUR = [0, 3, 12, 15]  # corner sensors stand in for a laptop's few core sensors
C_CELL = (10.23e-3 / 4) ** 2 * 0.65e-3 * 1.66e6  # J/K per silicon cell: 10.23 mm die [paper], 0.65 mm thick [assumed]
CELL = 6


def load_one(a):
    d, f = a
    x = np.array([ln.split()[:48] for ln in open(RAW / d / f) if len(ln.split()) >= 48], dtype=np.float32)
    n = len(x) // 20 * 20
    return f"{d}|{f[:-4]}", x[:n].reshape(-1, 20, 48).mean(1)


def load() -> dict:
    if not CACHE.exists():
        if not RAW.exists():
            raise SystemExit(f"no data in {RAW}: get release.tar.gz from https://zenodo.org/records/3345878")
        with ProcessPoolExecutor(4) as ex:
            np.savez(CACHE, **dict(ex.map(load_one, [(d, f.name) for d in RATE for f in sorted((RAW / d).glob("*.csv"))])))
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


def ambient(group: str) -> dict:
    lines = (RAW / group / "tests.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    return {ln.split()[0]: float(ln.split("Tamb=")[1].split("°")[0].split("\ufffd")[0]) for ln in lines if "Tamb=" in ln and ln.split()[0][0] != "N"}


def phases(x: np.ndarray, rate: float) -> dict:
    """First low-power phase and first pattern phase, with the switch time resolved inside a sample."""
    dt = 20 / rate
    p, T = x[:, :16] * x[:, 16:32], x[:, 32:]
    s = p.sum(1)
    top = s > 0.5 * (2.95 + np.quantile(s[s > 3.3], 0.9))
    a = int(np.flatnonzero(top)[0])
    off = np.flatnonzero(~top[a:])
    b = a + int(off[0]) - 1 if len(off) else len(s) - 1
    start = int(np.flatnonzero(s > 1.5)[0])
    lo, hi = p[max(a - 50, 0) : a - 2].mean(0), p[a + 2 : max(b - 1, a + 3)].mean(0)
    part = float(np.clip((s[a - 1] - lo.sum()) / (hi.sum() - lo.sum()), 0, 1))
    t0 = a - part
    return {"low": lo.reshape(4, 4), "high": hi.reshape(4, 4), "low_s": (t0 - start) * dt, "before": T[max(a - 50, 0) : a - 2].mean(0),
            "t": (np.arange(a + 1, b - 1) + 0.5 - t0) * dt, "T": T[a + 1 : b - 1]}


def stack(G1, G2, g, h, C2):
    from thermal_research.physics.stack import StackParams, TwoLayerStack

    n2 = CELL**2
    return TwoLayerStack((4 * CELL, 4 * CELL), 1.0, StackParams(G1, G2, g / n2, h / n2, C_CELL / n2, C2 / n2))


def spread(P):
    return np.kron(P, np.ones((CELL, CELL))) / CELL**2


def sensors(m):
    c = CELL // 2
    return np.array([m[i * CELL + c - 1 : i * CELL + c + 1, j * CELL + c - 1 : j * CELL + c + 1].mean() for i in range(4) for j in range(4)])


def simulate(k, e, times, low_s=None):
    """Temperature rise above ambient at the 16 sensors: low power for low_s, then the pattern."""
    lo, hi, z = spread(e["low"]), spread(e["high"]), np.zeros((4 * CELL, 4 * CELL))
    seg = [(lo, e["low_s"] if low_s is None else low_s)] + [(hi, d) for d in np.diff(times, prepend=0.0)]
    m = [sensors(x) for x in stack(*k).run(z, seg)]
    return m[0], np.array(m[1:])


def pick(e, n=10, first=3.0):
    """Log-spaced check times inside the pattern phase, and the measurements there."""
    t = np.geomspace(max(first, e["t"][0]), e["t"][-1], n)
    return t, np.stack([np.interp(t, e["t"], e["T"][:, m]) for m in range(16)], 1)


def main() -> None:
    from scipy.optimize import least_squares

    raw = load()
    E = {g: {k.split("|")[1]: phases(x, RATE[g]) for k, x in raw.items() if k.startswith(g + "|")} for g in RATE}
    fan, still = E["heatsink_with_fan"], E["heatsink"]
    amb = ambient("heatsink")
    out: dict = {}

    def rise(e, k, t, T):  # rise above the settled low-power phase: ambient and sensor offsets drop out
        b, m = simulate(k, e, t, 1e5)
        return (m - b) - (T - e["before"])

    chk = {n: pick(e) for n, e in fan.items()}
    s = least_squares(lambda x: np.concatenate([rise(fan[n], np.exp(x), *chk[n]).ravel() for n in FIT]), np.log([0.03, 1.7, 0.2, 0.06, 6.0]),
                      bounds=(np.log(1e-4), np.log(100.0))).x  # above ~100 W/K the copper sink is simply one temperature
    k = np.exp(s)
    out["constants"] = dict(zip(("die_W_per_K", "sink_W_per_K", "die_to_sink_W_per_K_cell", "sink_to_air_W_per_K_cell", "sink_J_per_K_cell"), map(float, k)))
    A = {}
    for n, e in fan.items():
        d = rise(e, k, *chk[n])
        A[n] = {"used_for_fit": n in FIT, "watts": float(e["high"].sum()), "settled_c": float(np.sqrt((d[-1] ** 2).mean())),
                "heating_c": float(np.sqrt((d[:-1] ** 2).mean())), "max_rise_c": float((e["T"][-20:].mean(0) - e["before"]).max())}
    test = [v for v in A.values() if not v["used_for_fit"]]
    out["A_fan_on"] = {"patterns": A, "n_test": len(test), "settled_c": float(np.sqrt(np.mean([v["settled_c"] ** 2 for v in test]))),
                       "heating_c": float(np.sqrt(np.mean([v["heating_c"] ** 2 for v in test]))), "max_rise_c": max(v["max_rise_c"] for v in test)}

    kf, B = k.copy(), {}
    for n, e in E["chip"].items():
        t, T = pick(e, 8, 0.03)
        d = rise(e, kf, t, T)
        B[n] = float(np.sqrt((d**2).mean()))
    out["B_fast_pulses"] = {"patterns": B, "rmse_c": float(np.sqrt(np.mean(np.square(list(B.values())))))}

    def absolute(n, kk):
        e = still[n]
        t, T = pick(e)
        b, m = simulate(kk, e, t)
        return np.vstack([b + amb[n] - e["before"], m + amb[n] - T])

    h = float(np.exp(least_squares(lambda x: np.concatenate([absolute(n, [*k[:3], np.exp(x[0]), k[4]])[:, FOUR].ravel() for n in ADAPT]), [np.log(k[3] / 3)]).x[0]))
    ka = [*k[:3], h, k[4]]
    C = {}
    for n, e in still.items():
        t, T = pick(e)
        d0, d1 = absolute(n, k), absolute(n, ka)
        four = np.vstack([e["before"], T])
        guess = four[:, FOUR].mean(1, keepdims=True) - four  # no physics: every spot equals the average of the 4 sensors
        C[n] = {"used_to_adapt": n in ADAPT, "watts": float(e["high"].sum()), **{q: float(np.sqrt((v**2).mean())) for q, v in
                (("not_adapted_c", d0), ("adapted_c", d1), ("sensor_average_c", guess))},
                "hottest_adapted_c": float(np.abs((four + d1).max(1) - four.max(1)).mean()), "hottest_sensor_only_c": float(np.abs(four[:, FOUR].max(1) - four.max(1)).mean())}
    test = [v for v in C.values() if not v["used_to_adapt"]]
    out["C_new_cooling"] = {"cooling_fan_on": float(k[3]), "cooling_fan_off": h, "n_test": len(test), "patterns": C,
                            **{q: float(np.sqrt(np.mean([v[q] ** 2 for v in test]))) for q in ("not_adapted_c", "adapted_c", "sensor_average_c")},
                            **{q: float(np.mean([v[q] for v in test])) for q in ("hottest_adapted_c", "hottest_sensor_only_c")}}
    (ROOT / "results" / "physics_validation.json").write_text(json.dumps(out, indent=1))
    a, c = out["A_fan_on"], out["C_new_cooling"]
    print("constants:", {q: float(f"{v:.3g}") for q, v in out["constants"].items()})
    print(f"A. fan on, {a['n_test']} unseen patterns: settled {a['settled_c']:.2f} C, minute by minute {a['heating_c']:.2f} C (largest rise {a['max_rise_c']:.0f} C)")
    print(f"B. fast pulses (nothing fitted): {out['B_fast_pulses']['rmse_c']:.2f} C ", {n: round(v, 1) for n, v in B.items()})
    print(f"C. fan off, cooling refitted {k[3]:.4f} -> {h:.4f}; {c['n_test']} unseen patterns, all 16 spots: not adapted {c['not_adapted_c']:.1f} C, "
          f"ADAPTED {c['adapted_c']:.1f} C, average of 4 sensors {c['sensor_average_c']:.1f} C | hottest spot: ours {c['hottest_adapted_c']:.1f} C, hottest of 4 sensors {c['hottest_sensor_only_c']:.1f} C")
    for n, v in C.items():
        print(f"   {'adapt' if v['used_to_adapt'] else 'TEST '} {n:12s} {v['watts']:5.1f} W  adapted {v['adapted_c']:5.2f}  not adapted {v['not_adapted_c']:5.1f}")


if __name__ == "__main__":
    main()
