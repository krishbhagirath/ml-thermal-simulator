# Chip heat maps from what a laptop already reports

Where does a processor get hot, and how hot, without a thermal camera? This project answers that in two ways:

1. **A tool** that draws a chip's heat map from its layout, its power and how well it is cooled. It learns the cooling from a laptop's own sensor log.
2. **A study** of how well heat maps can be predicted for programs a model has never seen, checked against real infrared recordings.

## The tool

**[Try it in your browser](https://krishbhagirath.github.io/ml-thermal-simulator/)**, or open `app/index.html` locally. Nothing to install, and logs stay on your computer.

![The tool on a real test chip: predicted temperatures, with measured ones in brackets](results/figures/tool.jpg)

*Predicted temperatures, with the measured ones in brackets. The cooling was learned from this experiment's own log.*

- **Design:** drag blocks, change watts, compare against a reference, or let it search for a cooler arrangement.
- **Your laptop:** open an HWiNFO or Intel PCM log. It works out how strong your cooling is and how many watts each core is using.

The heat engine solves for the temperature at which every point gains as much heat as it loses. The learning part supplies what physics cannot know: the cooling, and where the power goes.

<!-- auto:app -->
| Checked on the test chip's real logs | Settled recordings (fan on) | Cut short by overheating (fan off) |
|---|---|---|
| Whole map | 1.3 °C | 3.3 °C |
| Hottest spot | 0.9 °C | 3.7 °C |
| Hottest spot from the 4 sensors alone | 7.7 °C | 9.0 °C |
| Watts in each spot, worked out from all 16 sensors | 0.15 W | 0.26 W |
<!-- /auto -->

It is an early-design estimate, not sign-off software. Layouts are approximate, and on a laptop only the sensors can be checked.

## The study

Given what an Intel i7-8650U reports about itself (four core temperatures and its power draw), predict the temperature at every point on the chip, as an infrared camera would see it.

![Camera vs prediction](results/figures/examples.png)

*The three confirmation programs with the strongest heat patterns (not the lowest errors), one frame each. The predicted maps come from models that never saw that program.*

### Results

Nine programs were locked away while the models were designed, then scored once. Brackets are 95% intervals over programs.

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

![Error on random frames vs unseen programs](results/figures/leakage_vs_unseen.png)

- **Random-frame testing is misleading.** Frames are recorded 60 times a second, so neighbours are nearly identical, and copying the nearest one "wins" without any model. The transformer looks excellent this way and is several times worse on new programs.
- **This is not the transformer's published result.** We rebuilt it from the paper's description, and it had only about 1,400 training frames from 18 programs, one training run each. The authors had far more data on a different chip, and with that it may do much better.
- **Seven meaningful inputs beat 170 raw ones.** Decoding the telemetry into core temperatures and watts matters more than model size.
- **The chip layout adds an explanation, not accuracy.** It shows where heat is being produced, but the same model without it does equally well.

<!-- auto:pairs -->
| Comparison on the 9 confirmation programs | Difference (°C) | Better on | p (Wilcoxon) |
|---|---|---|---|
| Ours minus Linear model, all 170 columns | -0.44 [-0.72, -0.19] | 8 of 9 | 0.020 |
| Ours minus ThermTransformer, rebuilt from the paper | -4.45 [-6.73, -2.60] | 9 of 9 | 0.004 |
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

### Is it better than just reading the sensor?

<!-- auto:sensor -->
| Hottest point, 9 confirmation programs | Error (°C) |
|---|---|
| Chip's hottest sensor as read | 5.7 |
| Hottest sensor after a straight-line correction | 1.9 |
| Ours | 1.6 |
<!-- /auto -->

Barely, for the single hottest number. The value of the map is showing *where* the heat is and how the rest of the chip looks, which sensors cannot.

### Is the physics right, and does it adapt to other cooling?

Checked on a separate [thermal test chip](https://zenodo.org/records/3345878) whose 16 heaters have measured power. The solver learns the chip from 3 patterns with the fan on. For the fan-off test it relearns one number, the cooling strength, from total power and 4 of the 16 sensors, as a laptop could.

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
