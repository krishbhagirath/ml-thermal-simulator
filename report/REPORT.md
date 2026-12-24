# Technical report: chip heat maps from telemetry, tested on unseen programs

All tables are generated from `results/` by `scripts/make_report.py`. Numbers are measured in this repository unless marked *paper-reported*.

## 1. Question

Published models predict a processor's infrared heat map from its telemetry with errors of 0.25-0.6 °C (*paper-reported*: ThermTransformer 0.360 °C, TherMapNet 0.251 °C on an AMD Ryzen 7 4800U). The papers give train/test counts, but not how frames were assigned. We ask how such models do on **programs they have never seen**, and whether physics helps.

## 2. Data

- **Infrared maps:** the public excerpt of UC Riverside's dataset for the Intel i7-8650U. 19 programs, 100 frames each, 185 x 154 pixels at 50 µm.
- **Timing:** telemetry and camera run at 60 Hz. Heating rates fit consecutive frames (about 1.7 s per program). The dataset does not state this outright, so it is an inference.
- **Telemetry:** 170 Intel PCM columns. We decoded them from PCM's column order, and the official names, published later, agree. Package power is energy divided by elapsed time.
- **Split:** 10 development programs for every design choice, 9 confirmation programs scored after all choices were fixed. Caveat: an early audit had already reported a simple linear model on all 19.

## 3. Models

**Ours.** Inputs: four core temperatures, their maximum, package power and power smoothed over 0.2 s. Two ridge regressions, tuned by leaving out training programs, predict:
1. the map's average temperature;
2. its pattern, as six non-negative heat sources (4 cores, ring, rest) tied to the published floorplan and spread by a heat-conduction solver.

**Simulation prior.** `physics/chip.py` simulates the whole die on its package with random activity, materials, layout shifts and sensor errors, all from published ranges and none fitted to our maps. A linear model trained on 3,000 simulated samples is the starting point; real recordings pull it away from there.

**ThermTransformer, rebuilt.** Six encoder layers, model width equal to the number of inputs, a two-layer output network, L2 loss. The paper does not state the attention heads, output width, learning rate or dropout, so those are ours, partly tuned on development programs. Two differences from the original matter:
- the chip, because the public AMD file is one continuous recording and holds no unseen program;
- the window: 16 frames at 60 Hz instead of 100 at 10 Hz, because our recordings are short.

So this tests the *architecture on our data*. It is not a reproduction of the 0.360 °C result. Its inputs were clipped at five standard deviations, without which it did worse. Unseen-program results use one training run per program; the random-frame result averages two.

## 4. Results

<!-- auto:main -->
| Model | Unseen programs, map error (°C) | Hottest point error (°C) | Random frames (°C) |
|---|---|---|---|
| **Ours** (7 physical inputs, chip layout) | 1.39 [0.98, 1.85] | 1.60 | 1.07 |
| Ours without the chip layout | 1.40 [1.01, 1.86] | 1.65 | 1.02 |
| Linear model, all 170 columns | 1.84 [1.39, 2.29] | 2.40 | 0.75 |
| ThermTransformer, rebuilt from the paper | 5.85 [3.89, 8.29] | 7.19 | 0.89 |
| Average map | 19.60 [16.01, 23.50] | 24.60 | 15.28 |
| Copy the nearest frame (no model) | not possible | – | 0.22 |
<!-- /auto -->

<!-- auto:pairs -->
| Comparison on the 9 confirmation programs | Difference (°C) | Better on | p (Wilcoxon) |
|---|---|---|---|
| Ours minus Linear model, all 170 columns | -0.44 [-0.72, -0.19] | 8 of 9 | 0.020 |
| Ours minus ThermTransformer, rebuilt from the paper | -4.45 [-6.73, -2.60] | 9 of 9 | 0.004 |
| Ours minus Ours without the chip layout | -0.00 [-0.04, +0.04] | 5 of 9 | 0.820 |
<!-- /auto -->

![Random frames vs unseen programs](../results/figures/leakage_vs_unseen.png)

### Few real recordings

<!-- auto:few -->
| Real programs used for training | Real data only (°C) | Simulation + real (°C) |
|---|---|---|
| 0 | not possible | 5.52 [4.25, 6.91] |
| 1 | 9.03 [8.35, 9.75] | 4.50 [4.24, 4.83] |
| 2 | 4.23 [3.66, 4.93] | 2.65 [2.24, 3.18] |
| 3 | 2.77 [2.16, 3.53] | 2.26 [1.83, 2.74] |
| 5 | 2.11 [1.68, 2.58] | 1.94 [1.53, 2.40] |
| 10 | 1.78 [1.23, 2.38] | 1.63 [1.17, 2.14] |
<!-- /auto -->

Both columns use the same model form and their own best development setting. Simulation roughly halves the error with one program, and the benefit shrinks as real data grows.

### Without temperature sensors

<!-- auto:nosens -->
| Model, no temperature sensors | Unseen programs (°C) |
|---|---|
| **Ours** (7 physical inputs, chip layout) | 4.74 [3.47, 6.19] |
| Linear model, all 170 columns | 7.74 [5.16, 10.90] |
<!-- /auto -->

Counters cannot reveal how hot the chip already was when a recording starts, so part of this error cannot be removed.

### Prediction ranges for the hottest point

<!-- auto:unc -->
| How the 90% range is set | Width | Frames covered | Programs where it holds | Worst program |
|---|---|---|---|---|
| Every frame counted as independent (usual shortcut) | ±3.8 °C | 90% | 14 of 19 | 48% |
| Each program counted once (ours) | ±10.9 °C | 99% | 18 of 19 | 85% |
<!-- /auto -->

Counting each program once gives ranges that hold far more often, but they are wide. With 18 calibration programs, a 90% guarantee needs the worst one, so a single hard program sets the width.

### Against the chip's own hottest sensor

<!-- auto:sensor -->
| Hottest point, 9 confirmation programs | Error (°C) |
|---|---|
| Chip's hottest sensor as read | 5.7 |
| Hottest sensor after a straight-line correction | 1.9 |
| Ours | 1.6 |
<!-- /auto -->

### Physics check, and adapting to new cooling

<!-- auto:physics -->
| Check on a chip with measured power | Error (°C) |
|---|---|
| 10 unseen heater patterns, settled (rises up to 71 °C) | 2.7 |
| The same patterns while heating up, seconds to minutes | 1.6 |
| Fast pulses, 0.03 to 2 seconds, nothing refitted | 0.9 |
| **Fan switched off, only the cooling strength relearned**, 11 unseen patterns | **3.8** |
| Fan switched off, not adapted | 22.0 |
| Fan switched off, average of the 4 sensors instead of physics | 7.2 |
<!-- /auto -->

Constants come from 3 fan-on patterns. Silicon heat storage is set from its size and material, not fitted. For the fan-off rows only the cooling strength is refitted, from total power and the 4 corner sensors on 2 patterns; errors cover all 16 sensors. It is the same chip and heatsink with different airflow, so this supports adapting to weaker or stronger cooling, not to an entirely different cooler design.

**Correction:** an earlier version of this section reported 4.2 °C while heating and blamed a two-layer model. That was a data-reading mistake (10 Hz files read as 1 kHz). The settled result was not affected.

### Second chip

<!-- auto:chip2 -->
| Model on the Intel i5-3337U (5 programs) | Unseen programs (°C) |
|---|---|
| Ours | 5.15 |
| Linear, all 80 columns | 5.15 |
| Average map | 6.57 |
<!-- /auto -->

Nothing was tuned on this chip. Its hottest sensor tracks the hottest camera pixel poorly (correlation 0.62, against 0.99 on the i7), and only four programs are available for training each time.

## 5. What did not work

- The chip layout did not improve accuracy.
- One power rule shared by all four cores doubled the pattern error on development programs.
- Per-core activity, longer heat history and nonlinear regression did not help.
- A small neural network trained on simulation transferred worse than a linear model (5.7 against 4.7 °C on development programs with no real data).
- An earlier version of the physics fit was stuck at 4.5 °C. We first blamed the model; it was the optimiser.

## 6. Limitations

- **One physical chip** in a rig with no heatsink, cooled from below. Camera calibration is not published.
- **Coverage is unclear.** The dataset says the maps show the processor region including the GPU. Our geometry suggests they cover about half the die width.
- **Small sample.** 19 short recordings, so intervals are wide.
- **The transformer gets little data here** (about 1,400 training frames). With the full dataset it would probably do better.

## 7. Reproduce

`scripts/gen_sim.py`, `scripts/run_final.py`, `scripts/second_chip.py`, `scripts/validate_physics.py`, `scripts/make_report.py`. Decisions, including reversed ones, are in `DECISIONS.md`.
