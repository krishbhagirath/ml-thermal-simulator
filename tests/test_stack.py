import numpy as np

from thermal_research.physics import fv
from thermal_research.physics.chip import simulate
from thermal_research.physics.stack import StackParams, TwoLayerStack

P = StackParams(G1=0.06, G2=0.05, g12=5e3, h2=2.5e3, C1=900.0, C2=2000.0)
PITCH = 50e-6


def _q(hw):
    q = np.zeros(hw)
    q[3:9, 4:10] = 5e5
    return q + 2e4


def test_steady_matches_sparse_two_layer_solver():
    hw = (18, 15)
    a = TwoLayerStack(hw, PITCH, P).steady(_q(hw))[0]
    b = fv.TwoLayer(P.G1, P.G2, P.g12, P.h2, hw, PITCH).solve(_q(hw))
    assert np.abs(a - b).max() / b.max() < 1e-10


def test_transient_is_exact_consistent_and_settles():
    hw = (18, 15)
    s = TwoLayerStack(hw, PITCH, P)
    q0, q1 = np.zeros(hw), _q(hw)
    one = s.run(q0, [(q1, 0.3)])[-1]
    many = s.run(q0, [(q1, 0.1)] * 3)[-1]
    assert np.allclose(one, many, rtol=1e-9)  # step size does not matter
    assert np.allclose(s.run(q0, [(q1, 1e3)])[-1], s.steady(q1)[0], rtol=1e-9)
    # first instants: heat stored equals energy put in (nothing has left yet)
    dt = 1e-6
    early = s.run(q0, [(q1, dt)])[-1]
    assert np.isclose((P.C1 * early).sum(), (q1 * dt).sum(), rtol=1e-2)


def test_simulator_is_deterministic_and_plausible():
    F, Y, g = simulate(3, 4, seed=1)
    F2, Y2, _ = simulate(3, 4, seed=1)
    assert np.array_equal(F, F2) and np.array_equal(Y, Y2)
    assert Y.shape == (12, 185, 154) and F.shape == (12, 7)
    assert 20 < Y.min() and Y.max() < 104 and F[:, :4].max() <= 100
