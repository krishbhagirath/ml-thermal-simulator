import numpy as np

from thermal_research.data.ucr import ChipData
from thermal_research.models.levelpattern import SimPriorModel
from thermal_research.uq.conformal import frame_radius, workload_radius


def test_workload_ranges_cover_new_workloads_where_frame_ranges_do_not():
    rng, hit_f, hit_w = np.random.default_rng(0), [], []
    for _ in range(300):  # each workload has its own bias shared by all of its frames
        w = [rng.normal(rng.normal(0, 2), 0.2, 100) for _ in range(16)]
        f, g = frame_radius(w[:-1], 0.1), workload_radius(w[:-1], 0.1)
        hit_f.append(np.mean(np.abs(w[-1]) <= f) >= 0.9)
        hit_w.append(np.mean(np.abs(w[-1]) <= g) >= 0.9)
    assert np.mean(hit_w) >= 0.88 and np.mean(hit_w) > np.mean(hit_f)


def test_sim_prior_works_with_no_real_data_and_moves_towards_real_data(tmp_path):
    rng, hw = np.random.default_rng(1), (6, 5)
    base = rng.normal(size=(7, 30))
    base[6] = 1.0  # the hottest-core input only moves the level: the pattern half ignores it by design

    def maps(F, k):
        return (50 + k * F @ base).reshape(-1, *hw).astype(np.float32)

    Fs, F = rng.normal(size=(400, 7)), rng.normal(size=(60, 7))
    np.savez(tmp_path / "sim.npz", F=Fs, Y=maps(Fs, 1.0))
    cd = ChipData("i7", np.zeros((60, 1)), maps(F, 1.2), np.repeat([0, 1], 30), np.tile(np.arange(30), 2), ("a", "b"))

    def err(rows):
        m = SimPriorModel(str(tmp_path / "sim.npz")).fit(cd, F, rows)
        return np.sqrt(((m.predict(F[30:]) - cd.Y[30:]) ** 2).mean())

    none, some = err(np.array([], dtype=int)), err(np.arange(30))
    assert none < 0.5 * cd.Y.std() and some < 0.5 * none
