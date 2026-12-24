"""Check the heat solver against a real chip with MEASURED power: the thermal test chip of Terraneo, Leva and
Fornaciari (SAMOS 2019; Zenodo 10.5281/zenodo.3345878, CC BY 4.0). 16 heaters and 16 sensors on a 4x4 grid.

Five constants (four conductances, one heat capacity) are fitted on 3 experiments; the other 10 heater layouts are
then predicted from their measured watts. Everything is a rise above the preceding low-power phase, so ambient
temperature and sensor offsets drop out. Conductances are per square, so the die size is not needed.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

RAW = ROOT / "data" / "raw" / "polimi_testchip" / "data" / "release" / "heatsink_with_fan"
CACHE = ROOT / "data" / "cache" / "ttc_fan.npz"
FIT = ("hotspot_1", "line_2", "four")
C_CELL = (10.23e-3 / 4) ** 2 * 0.65e-3 * 1.66e6  # J/K: one silicon cell; 10.23 mm die [paper], 0.65 mm thick [assumed]
CELL = 6  # solver cells per heater side
TIMES = np.array([0.03, 0.06, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0])


def load_one(name: str):
    x = np.array([ln.split()[:48] for ln in open(RAW / f"{name}.csv") if len(ln.split()) >= 48], dtype=np.float32)
    n = len(x) // 20 * 20
    return name, x[:n].reshape(-1, 20, 48).mean(1)  # 1 kHz -> 50 Hz


def experiments() -> dict:
    if not CACHE.exists():
        names = sorted(p.stem for p in RAW.glob("*.csv"))
        if not names:
            raise SystemExit(f"no data in {RAW}: download release.tar.gz from https://zenodo.org/records/3345878")
        with ProcessPoolExecutor(4) as ex:
            np.savez(CACHE, **dict(ex.map(load_one, names)))
    z, out = np.load(CACHE), {}
    for k in z.files:
        x = z[k]
        p, T = x[:, :16] * x[:, 16:32], x[:, 32:]
        s = p.sum(1)
        on = np.flatnonzero(s > 0.8 * np.quantile(s, 0.95))
        a, b = on[0], on[-1]
        base = slice(max(a - 60, 0), a - 5)
        lo, hi = s[base].mean(), s[b - 60 : b - 10].mean()
        t0 = a - np.clip((s[a - 1] - lo) / (hi - lo), 0, 1)  # power-on instant, resolved inside a 20 ms sample
        clock = (np.arange(len(s)) + 0.5 - t0) / 50.0  # each sample is a 20 ms average centred at +0.5
        rise = T - T[base].mean(0)
        out[k] = {"P": (p[b - 60 : b - 10].mean(0) - p[base].mean(0)).reshape(4, 4),
                  "T": (T[b - 60 : b - 10].mean(0) - T[base].mean(0)).reshape(4, 4),
                  "trace": np.stack([np.interp(TIMES, clock[: b - 5], rise[: b - 5, m]) for m in range(16)], 1).reshape(-1, 4, 4)}
    return out


def stack(th):
    from thermal_research.physics.stack import StackParams, TwoLayerStack

    G1, G2, g, h, C1, C2 = np.exp(th)
    n2 = CELL**2
    return TwoLayerStack((4 * CELL, 4 * CELL), 1.0, StackParams(G1, G2, g / n2, h / n2, C1 / n2, C2 / n2))


def at_sensors(T: np.ndarray) -> np.ndarray:
    c = CELL // 2
    return np.array([[T[i * CELL + c - 1 : i * CELL + c + 1, j * CELL + c - 1 : j * CELL + c + 1].mean()
                      for j in range(4)] for i in range(4)])


def spread(P: np.ndarray) -> np.ndarray:
    return np.kron(P, np.ones((CELL, CELL))) / CELL**2


def steady(th, P):
    return at_sensors(stack(th).steady(spread(P))[0])


def heating(th, P):
    q = spread(P)
    return np.stack([at_sensors(m) for m in stack(th).run(np.zeros_like(q), [(q, dt) for dt in np.diff(TIMES, prepend=0)])])


def main() -> None:
    from scipy.optimize import least_squares

    D = experiments()
    s = least_squares(lambda t: np.concatenate([(steady([*t, 0, 0], D[n]["P"]) - D[n]["T"]).ravel() for n in FIT]),
                      np.log([0.05, 0.5, 0.5, 0.05])).x
    # Silicon heat capacity is set from physics, not fitted: left free, it goes to zero, because a two-layer model
    # cannot reproduce how fast this multi-layer heat sink setup first warms up. Only the base capacity is fitted.
    c = least_squares(lambda t: np.concatenate([(heating([*s, np.log(C_CELL), *t], D[n]["P"]) - D[n]["trace"]).ravel() for n in FIT]),
                      np.log([0.05])).x
    th = [*s, np.log(C_CELL), *c]
    names = ("die conductance W/K", "base conductance W/K", "die-to-base W/K per cell", "base-to-air W/K per cell",
             "die heat capacity J/K per cell", "base heat capacity J/K per cell")
    out = {"fitted_on": FIT, "constants": dict(zip(names, map(float, np.exp(th)))), "experiments": {}}
    for n, d in D.items():
        e, et = steady(th, d["P"]) - d["T"], heating(th, d["P"]) - d["trace"]
        out["experiments"][n] = {"used_for_fit": n in FIT, "power_step_w": float(d["P"].sum()), "max_rise_c": float(d["T"].max()),
                                 "steady_rmse_c": float(np.sqrt((e**2).mean())), "steady_bias_c": float(e.mean()),
                                 "heating_rmse_c": float(np.sqrt((et**2).mean()))}
    test = [v for v in out["experiments"].values() if not v["used_for_fit"]]
    for k in ("steady_rmse_c", "heating_rmse_c"):
        out[f"test_{k}"] = float(np.sqrt(np.mean([v[k] ** 2 for v in test])))
    late = TIMES >= 1.0
    out["test_heating_rmse_after_1s_c"] = float(np.sqrt(np.mean([((heating(th, D[n]["P"]) - D[n]["trace"])[late] ** 2).mean()
                                                                for n, v in out["experiments"].items() if not v["used_for_fit"]])))
    out["test_steady_percent_of_max_rise"] = 100 * out["test_steady_rmse_c"] / max(v["max_rise_c"] for v in test)
    print({k: float(f"{v:.2g}") for k, v in out["constants"].items()})
    for n, v in out["experiments"].items():
        print(f"{'fit ' if v['used_for_fit'] else 'TEST'} {n:12s} {v['power_step_w']:5.1f} W  steady {v['steady_rmse_c']:.2f} C (bias {v['steady_bias_c']:+.2f})  "
              f"while heating {v['heating_rmse_c']:.2f} C  of a {v['max_rise_c']:.0f} C rise")
    print(f"10 unseen layouts: steady {out['test_steady_rmse_c']:.2f} C ({out['test_steady_percent_of_max_rise']:.1f}% of the largest rise), while heating {out['test_heating_rmse_c']:.2f} C, after the first second {out['test_heating_rmse_after_1s_c']:.2f} C")
    (ROOT / "results" / "physics_validation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
