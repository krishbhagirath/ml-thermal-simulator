"""Prediction ranges for unseen workloads.

Frames within a workload are nearly copies of each other, so thousands of frames are not thousands of independent
errors. `workload_radius` therefore treats each workload as ONE sample; `frame_radius` is the common shortcut that
pools frames, kept as the control.
"""
from __future__ import annotations

import numpy as np


def frame_radius(errors_by_workload: list[np.ndarray], alpha: float) -> float:
    e = np.sort(np.abs(np.concatenate(errors_by_workload)))
    k = int(np.ceil((len(e) + 1) * (1 - alpha)))
    return float(e[min(k, len(e)) - 1])


def workload_radius(errors_by_workload: list[np.ndarray], alpha: float) -> float:
    """Radius that covers (1 - alpha) of frames in at least (1 - alpha) of new workloads, if workloads are
    exchangeable. With n workloads, alpha below 1/(n+1) cannot be certified and the largest score is used."""
    s = np.sort([np.quantile(np.abs(e), 1 - alpha) for e in errors_by_workload])
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float(s[min(k, len(s)) - 1])
