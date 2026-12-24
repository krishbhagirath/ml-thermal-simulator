import numpy as np

from thermal_research.data import pcm, splits
from thermal_research.physics.factor import factorise, source_operator


def test_factorise_recovers_nonnegative_sources():
    rng = np.random.default_rng(0)
    M = source_operator((24, 20), (12, 10), 50e-6, 0.075, 1.4e4)
    U = np.zeros((3, 120))
    U[0, [13, 14, 23, 24]] = 1
    U[1, [66, 67]] = 1
    U[2, [95, 96, 105]] = 1
    A = rng.gamma(1.0, 1.0, (80, 3))
    b = rng.uniform(35, 60, 80)
    Y = b[:, None] + A @ (U @ M) + rng.normal(0, 1e-3, (80, 480))
    f = factorise(Y, M, 3, 1.4e4, iters=80)
    assert f.a.min() >= 0 and f.U.min() >= 0
    # near-point sources converge slowly through the smoothing operator (~0.09 of the spread after 300 iters)
    assert f.rmse < 0.12 * (Y - Y.mean(1, keepdims=True)).std()
    rec = f.b[:, None] + f.a @ f.maps
    assert abs(np.sqrt(((rec - Y) ** 2).mean()) - f.rmse) < 1e-2  # reported error is the true one


def test_dev_and_confirm_are_disjoint_and_fixed():
    dev, conf = splits.dev_confirm_workloads()
    assert len(dev) == 10 and len(conf) == 9 and not set(dev) & set(conf)
    assert (dev, conf) == splits.dev_confirm_workloads()


def test_pcm_power_and_core_temperature():
    X = np.zeros((2, 170))
    X[:, 2] = pcm.TSC_HZ / 60 / 1e6  # one 60 Hz interval of ticks
    X[:, 15] = [0.25, 0.10]  # joules
    for t in range(8):
        X[:, pcm.thread_col(t, "TEMP")] = 40 + (t % 4)
    assert np.allclose(pcm.package_power_w(X), [15.0, 6.0])
    assert np.allclose(pcm.core_temp_c(X)[0], [60, 59, 58, 57])
    assert pcm.thread_col(7, "TEMP") == 169


def test_causal_mean_ignores_future_and_other_workloads():
    x = np.array([[0.0], [0.0], [10.0], [5.0], [5.0]])
    out = pcm.causal_mean(x, np.array([0, 0, 0, 1, 1]), np.array([0, 1, 2, 0, 1]), 2.0)
    assert np.allclose(out[:2], 0) and 0 < out[2, 0] < 10 and np.allclose(out[3:], 5)


def test_level_pattern_learns_and_keeps_block_powers_nonnegative():
    from thermal_research.data.ucr import ChipData
    from thermal_research.models.levelpattern import LevelPattern, fit_layout

    rng = np.random.default_rng(1)
    n, hw = 160, (185, 154)
    F = np.column_stack([rng.uniform(40, 95, (n, 4)), rng.uniform(1, 15, (n, 2))])
    F = np.column_stack([F, F[:, :4].max(1)])
    U, R = fit_layout(rng.uniform(40, 41, (8, hw[0] * hw[1])), hw, 50e-6, iters=1)
    powers = np.column_stack([(F[:, :4] - 35) / 60, F[:, 4] / 30, F[:, 5] / 30]) * 2
    Y = (F[:, :4].mean(1, keepdims=True) + powers @ R).reshape(n, *hw).astype(np.float32)
    cd = ChipData("i7", np.zeros((n, 1)), Y, np.repeat(np.arange(4), 40), np.tile(np.arange(40), 4), tuple("abcd"))
    m = LevelPattern("layout").fit(cd, F, np.arange(120))
    err = np.sqrt(((m.predict(F[120:]) - Y[120:]) ** 2).mean())
    assert err < 0.1 * Y[120:].std()
    assert m.coefficients(F).min() >= 0
