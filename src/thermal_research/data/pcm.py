"""Named, physical telemetry features decoded from the i7-8650U's 170 unnamed columns.

The column order matches Intel PCM's CSV writer (`print_csv_header`, intel/pcm). Checks on the data:
  * columns 42..169 are 8 blocks of 16 (one per hardware thread) ending in TEMP;
  * TEMP is identical (99%) for thread pairs (0,4) (1,5) (2,6) (3,7), i.e. 4 physical cores;
  * TIME(ticks) / 2.112 GHz = 16.67 ms on every row, i.e. the 60 Hz sampling interval.
So package power in watts is Proc Energy (J) / elapsed time (s).

TEMP is thermal headroom (degrees below TjMax). It saturates at 0 when a core throttles, so a zero only
says "at or above TjMax".
"""
from __future__ import annotations

import numpy as np

TSC_HZ = 2.112e9
TJMAX_C = 100.0
N_CORES = 4
_THREAD0 = 42
THREAD_COLS = ("EXEC", "IPC", "FREQ", "AFREQ", "L3MISS", "L2MISS", "L3HIT", "L2HIT", "L3MPI", "L2MPI",
               "C0", "C1", "C3", "C6", "C7", "TEMP")
_SUMMED = ("EXEC", "FREQ", "L3MISS", "L2MISS", "C0", "C1")  # added over the two threads of a core
CORE_ACTIVITY = _SUMMED + ("AFREQ", "IPC", "C6C7")


def thread_col(thread: int, name: str) -> int:
    return _THREAD0 + 16 * thread + THREAD_COLS.index(name)


# i5-3337U (2 cores, 80 columns; official names in the dataset's DATASET_NOTES.md)
I5_TEMP_COLS, I5_SOCKET_TEMP, I5_ENERGY_COL, I5_TJMAX_C = (39, 67), 23, 22, 105.0


def i5_core_temp_c(X: np.ndarray) -> np.ndarray:
    return I5_TJMAX_C - X[:, list(I5_TEMP_COLS)]


def i5_package_power_w(X: np.ndarray) -> np.ndarray:
    """The i5 log has no clock-tick column, so the documented 60 Hz interval is assumed."""
    return X[:, I5_ENERGY_COL] * 60.0


def interval_s(X: np.ndarray) -> np.ndarray:
    return X[:, 2] * 1e6 / TSC_HZ


def package_power_w(X: np.ndarray) -> np.ndarray:
    return X[:, 15] / interval_s(X)


def core_headroom(X: np.ndarray) -> np.ndarray:
    """(n, 4) degrees below TjMax per physical core; 0 means saturated."""
    return np.column_stack([np.minimum(X[:, thread_col(c, "TEMP")], X[:, thread_col(c + 4, "TEMP")])
                            for c in range(N_CORES)])


def core_temp_c(X: np.ndarray) -> np.ndarray:
    return TJMAX_C - core_headroom(X)


def core_activity(X: np.ndarray) -> np.ndarray:
    """(n, 4, F) per-core activity with the same feature meaning for every core (shared weights)."""
    out = np.empty((len(X), N_CORES, len(CORE_ACTIVITY)))
    for c in range(N_CORES):
        t = (c, c + 4)
        cols = [sum(X[:, thread_col(i, k)] for i in t) for k in _SUMMED]
        cols.append(np.mean([X[:, thread_col(i, "AFREQ")] for i in t], axis=0))
        cols.append(np.mean([X[:, thread_col(i, "IPC")] for i in t], axis=0))
        cols.append(np.mean([X[:, thread_col(i, "C6")] + X[:, thread_col(i, "C7")] for i in t], axis=0))
        out[:, c] = np.column_stack(cols)
    return out


def package_activity(X: np.ndarray) -> np.ndarray:
    """(n, 5): package power [W], memory reads, memory writes [GB], C0 residency, package C2 residency."""
    return np.column_stack([package_power_w(X), X[:, 26], X[:, 27], X[:, 29], X[:, 34]])


def causal_mean(x: np.ndarray, group: np.ndarray, frame: np.ndarray, tau_frames: float) -> np.ndarray:
    """Exponential moving average over past frames of the same workload (starts at the first frame)."""
    out = np.empty_like(x, dtype=np.float64)
    a = 1.0 - np.exp(-1.0 / tau_frames)
    for g in np.unique(group):
        ii = np.flatnonzero(group == g)
        ii = ii[np.argsort(frame[ii])]
        s = x[ii[0]].astype(np.float64)
        for i in ii:
            s = s + a * (x[i] - s)
            out[i] = s
    return out
