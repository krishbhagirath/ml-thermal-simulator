# Predicting a processor's heat map from its own telemetry

Given what an Intel i7-8650U reports about itself (four core temperatures and its power draw), this project predicts the temperature at every point on the chip, as an infrared camera would see it. Models are tested on **programs they have never seen**, using real infrared recordings.

![Camera vs prediction](results/figures/examples.png)

*The three confirmation programs with the strongest heat patterns (not the lowest errors), one frame each. The predicted maps come from models that never saw that program.*

## Results

Nine programs were locked away while the models were designed, then scored once. Brackets are 95% intervals over programs.

<!-- auto:main -->
| Model | Unseen programs, map error (°C) | Hottest point error (°C) | Random frames (°C) |
|---|---|---|---|
| **Ours** (7 physical inputs, chip layout) | 1.39 [0.98, 1.85] | 1.60 | 1.07 |
| Ours without the chip layout | 1.40 [1.01, 1.86] | 1.65 | 1.02 |
| Linear model, all 170 columns | 1.84 [1.39, 2.29] | 2.40 | 0.75 |
| Average map | 19.60 [16.01, 23.50] | 24.60 | 15.28 |
| Copy the nearest frame (no model) | not possible | – | 0.22 |
<!-- /auto -->

- **Random-frame testing is misleading.** Frames are recorded 60 times a second, so neighbours are nearly identical, and copying the nearest one "wins" without any model.
- **Seven meaningful inputs beat 170 raw ones.** Decoding the telemetry into core temperatures and watts matters more than model size.
- **The chip layout adds an explanation, not accuracy.** It shows where heat is being produced, but the same model without it does equally well.

<!-- auto:pairs -->
| Comparison on the 9 confirmation programs | Difference (°C) | Better on | p (Wilcoxon) |
|---|---|---|---|
| Ours minus Linear model, all 170 columns | -0.44 [-0.72, -0.19] | 8 of 9 | 0.020 |
| Ours minus Ours without the chip layout | -0.00 [-0.04, +0.04] | 5 of 9 | 0.820 |
<!-- /auto -->

### Simulation helps when real recordings are scarce

A physics simulator of the chip generates training examples, so the model starts from physics and is corrected by whatever real data exists.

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

![Error vs number of real programs](results/figures/few_shot.png)

### How sure is it?

<!-- auto:unc -->
| How the 90% range is set | Width | Frames covered | Programs where it holds | Worst program |
|---|---|---|---|---|
| Every frame counted as independent (usual shortcut) | ±3.8 °C | 90% | 14 of 19 | 48% |
| Each program counted once (ours) | ±10.9 °C | 99% | 18 of 19 | 85% |
<!-- /auto -->

### Is the physics right?

Checked against a separate [thermal test chip](https://zenodo.org/records/3345878) whose heaters have measured power. <!-- auto:physics -->
Constants fitted on 3 experiments, then 10 unseen heater layouts predicted from measured watts: **2.2 °C** error once settled (3.2% of the largest rise), 4.2 °C while heating up. 9 of 10 layouts are within 1.6 °C; the exception is 44 W across all heaters, off by 6.5 °C.
<!-- /auto -->

## Limitations

- **One chip, in a lab rig.** The heatsink was removed and the chip was cooled from below, so temperatures do not describe a boxed laptop.
- **It did not carry over to a second chip.** On an older i5 the method only ties a plain linear model (see the [report](report/REPORT.md)). That chip's sensors track the camera poorly.
- **It needs the on-chip temperature sensors.** Without them, error roughly triples.
- **Short recordings.** 19 programs, about 1.7 seconds each. That is the only public infrared data of this kind we found.

## Use it

```bash
pip install numpy scipy matplotlib torch pytest
git clone https://github.com/sheldonucr/commercial_thermal_map_dataset.git data/raw/ucr_commercial_thermal
python scripts/gen_sim.py                                          # simulated chips, about 1 minute
python scripts/predict.py --workload gimp --out heat.png           # recorded example, scored against the camera
python scripts/predict.py --log my_pcm_log.csv --out heat.png      # your own Intel PCM log from an i7-8650U
```

Reproduce everything with `python scripts/run_final.py`, then `python scripts/make_report.py`. It runs on a laptop CPU. Most of the time goes to the transformer baseline.

## Credits

- **Infrared data:** Jincong Lu and Sheldon X.-D. Tan, *Thermal Map Dataset for Commercial Multi/Many Core CPU/GPU/TPU*, MLCAD 2024 ([DOI](https://doi.org/10.1145/3670474.3685963)), [CC BY-NC 4.0](https://github.com/sheldonucr/commercial_thermal_map_dataset). Not redistributed here. The pickles are loaded only through a whitelist loader.
- **Reference model:** ThermTransformer, Lu, Zhang and Tan, ICCAD 2023 ([DOI](https://doi.org/10.1109/ICCAD57390.2023.10323817)). Rebuilt from the paper's description, because no code is public.
- **Test chip data:** Terraneo, Leva and Fornaciari, *An Open-hardware Platform for MPSoC Thermal Modeling*, SAMOS 2019 ([data](https://zenodo.org/records/3345878), CC BY 4.0).
