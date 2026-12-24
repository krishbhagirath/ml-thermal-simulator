"""Read an Intel PCM CSV log (`pcm 0.0167 -csv=log.csv`) from a 4-core / 8-thread i7-8650U into model inputs.

PCM writes two header rows: a group ("System", "Socket 0", "Core0 (Socket 0)", ...) shown once or repeated, and the
column name. Columns are found by name, so extra or reordered columns do not matter.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from .pcm import TJMAX_C, TSC_HZ


def read_pcm_log(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (core temperatures in deg C (n, 4), package power in W (n,))."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError("not a PCM log: expected two header rows and at least one data row")
    sep = ";" if lines[1].count(";") > lines[1].count(",") else ","
    rows = list(csv.reader(lines, delimiter=sep))
    group, names = rows[0], [c.strip() for c in rows[1]]
    group = [g.strip() for g in group] + [""] * (len(names) - len(group))
    for i in range(1, len(names)):  # blank group cells continue the previous group
        group[i] = group[i] or group[i - 1]

    def find(name: str, g: str) -> int:
        for i, (a, b) in enumerate(zip(group, names)):
            if re.fullmatch(name, b, re.I) and re.match(g, a, re.I):
                return i
        raise ValueError(f"column {name!r} in group {g!r} not found: is this an i7-8650U log from Intel PCM?")

    temp = [find("TEMP", rf"Core\s*{t}\b") for t in range(8)]
    energy, ticks = find(r"Proc Energy \(Joules\)", ""), find(r"TIME\(ticks\)", "")

    def col(i: int) -> np.ndarray:
        return np.array([float(r[i]) if i < len(r) and re.match(r"\s*-?[\d.]", r[i]) else np.nan for r in rows[2:]])

    head = np.column_stack([np.fmin(col(temp[c]), col(temp[c + 4])) for c in range(4)])
    power = col(energy) / (col(ticks) * 1e6 / TSC_HZ)
    ok = np.isfinite(head).all(1) & np.isfinite(power)
    if not ok.any():
        raise ValueError("no usable rows: temperature or energy readings are missing")
    return TJMAX_C - head[ok], power[ok]


def model_inputs(temps: np.ndarray, power: np.ndarray, frames: float = 12.0) -> np.ndarray:
    """Same 7 inputs as `physical_inputs`."""
    ema, s = np.empty(len(power)), power[0]
    for i, p in enumerate(power):
        s += (1 - np.exp(-1 / frames)) * (p - s)
        ema[i] = s
    return np.column_stack([temps, power, ema, temps.max(1)])
