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

So this tests the *architecture on our data*. It is not a reproduction of the 0.360 °C result.

## 4. Results

<!-- auto:main -->
<!-- /auto -->

<!-- auto:pairs -->
<!-- /auto -->

![Random frames vs unseen programs](../results/figures/leakage_vs_unseen.png)

### Few real recordings

<!-- auto:few -->
<!-- /auto -->

Both columns use the same model form and their own best development setting. Simulation roughly halves the error with one program, and the benefit shrinks as real data grows.

### Without temperature sensors

<!-- auto:nosens -->
<!-- /auto -->

Counters cannot reveal how hot the chip already was when a recording starts, so part of this error cannot be removed.

### Prediction ranges for the hottest point

<!-- auto:unc -->
<!-- /auto -->

Counting each program once gives ranges that hold far more often, but they are wide. With 18 calibration programs, a 90% guarantee needs the worst one, so a single hard program sets the width.

### Physics check on a chip with measured power

<!-- auto:physics -->
<!-- /auto -->

Heating is less accurate because two layers cannot reproduce how quickly this chip and heat sink first warm up. Left free, the fitted silicon heat capacity went to zero, which is impossible, so it is fixed at its physical value.

### Second chip

<!-- auto:chip2 -->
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
