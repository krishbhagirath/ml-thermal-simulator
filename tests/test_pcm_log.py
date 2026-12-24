import numpy as np
import pytest

from thermal_research.data.pcm_log import model_inputs, read_pcm_log


def _log(path, sep, repeat):
    g, n = ["System", "" if not repeat else "System"], ["Date", "Time"]
    g += ["System" if repeat else ""] * 2
    n += ["TIME(ticks)", "Proc Energy (Joules)"]
    for t in range(8):
        g += [f"Core{t} (Socket 0)", f"Core{t} (Socket 0)" if repeat else ""]
        n += ["EXEC", "TEMP"]
    row = ["2026-01-01", "10:00", "35.2", "0.25"] + [v for t in range(8) for v in ("0.5", str(40 + t % 4))]
    bad = row[:5] + ["N/A"] + row[6:]
    path.write_text("\n".join(sep.join(r) for r in (g, n, row, bad, row)))


@pytest.mark.parametrize("sep,repeat", [(";", False), (",", True)])
def test_reads_pcm_logs_by_column_name(tmp_path, sep, repeat):
    _log(tmp_path / "log.csv", sep, repeat)
    T, P = read_pcm_log(tmp_path / "log.csv")
    assert np.allclose(T[0], [60, 59, 58, 57]) and np.allclose(P, 15.0, rtol=1e-3)
    assert model_inputs(T, P).shape == (len(P), 7)


def test_rejects_other_files(tmp_path):
    (tmp_path / "x.csv").write_text("a,b\n1,2\n3,4\n")
    with pytest.raises(ValueError, match="not found"):
        read_pcm_log(tmp_path / "x.csv")
