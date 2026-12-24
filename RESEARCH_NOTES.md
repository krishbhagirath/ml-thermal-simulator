# Research notes

## Dataset and prior work (verified by reading full texts or abstracts; see the plan history for details)
- **Dataset:** Lu & Tan, "Thermal Map Dataset for Commercial Multi/Many Core CPU/GPU/TPU", MLCAD 2024, DOI 10.1145/3670474.3685963. Repo: https://github.com/sheldonucr/commercial_thermal_map_dataset. Public files are excerpts of 100 samples each; the full data is on request; CC BY-NC 4.0 since December 2026.
- **ThermTransformer** (Lu, Zhang & Tan, ICCAD'23, DOI 10.1109/ICCAD57390.2023.10323817): R7 4800U, 158 uProf metrics, window of 100 at 10 Hz, 223×280 maps. 0.360 °C mean per-map RMSE [paper-reported]. **Split method not stated.**
- **ThermGAN** (Jin et al., ICCAD'20; NSF PAR 10393031): i7-8650U, 170 PCM inputs, random 25% test 0.47 °C, held-out Gimp 0.83 °C [paper-reported]. Core temperature inputs are the most important.
- **RealMaps** (Sadiqbatcha et al., IEEE TC 2021; NSF PAR 10324767) and the ASP-DAC'20 LSTM (NSF PAR 10195478): LSTM + DCT output; tested on 17 newly recorded unseen workloads (not public).
- **Power-density maps** (Zhang et al., DATE'20; NSF PAR 10195484): steady Laplacian inversion p = κΔz(−∇²T)₊, κ ≈ 174 W/m·K; COMSOL validation 1.8 °C RMSE, h ≈ 600 W/m²K [paper-reported].
- **Lu PhD dissertation** (UCR 2026, https://escholarship.org/uc/item/2bh104zn): warns about random-shuffle leakage; proposes a decoupled counters → power map → steady spectral solver pipeline (simulated only); transient modelling left as future work.
- **TherMapNet** (arXiv 2608.21887, Aug 2026): Transformer + dual CBAM CNN, 0.251 °C R7 [paper-reported]; split not stated; no code, no UQ, no held-out workloads.
- **Closest physics-inverse prior art:** TCPMT'26 transient inverse with a frozen U-Net surrogate (abstract only, DOI 10.1109/TCPMT.2026.3667684). Not telemetry-driven.

## Sim-to-real and physics background
- Domain randomisation is the standard sim-to-real remedy: train on randomised simulator parameters so the real system falls inside the training range.
- FNO (Li et al., arXiv 2010.08895). PDEBench (arXiv 2210.07182) reports U-Net > FNO on 128² Darcy [paper-reported].
- McGreivy & Hakim 2024 (arXiv 2407.07218): weak baselines are common in ML-for-PDE work, so we use strong, tuned baselines.

## Hypotheses (from PROJECT_PLAN.md)
1. Random-frame splits hide most of the error (leakage).
2. A simulation-trained physics model can represent real maps to within a small floor (G1).
3. With k ≤ 5 real workloads, the hybrid beats pure ML on unseen workloads.
4. Pure ML needs many more real workloads to catch up.
5. Workload-level conformal intervals are calibrated on unseen workloads; frame-level ones are not.

## Open questions
- Whether the i7 maps show the whole die (upstream wording) or about half of it (our geometry argument, D-014).
- Camera emissivity setting and die thickness: not published.

## Negative results
- One power rule shared by all four cores: pattern error doubled (DEV).
- Per-core activity, heat-history and nonlinear (kernel) inputs: no better or worse than 7 plain inputs (DEV).
- The physics floorplan does not improve accuracy over plain regression; it adds readable per-block heat (DEV).
- A small neural net trained on simulation transfers worse than a linear model (DEV).
- On the i5-3337U the recipe only ties an all-columns linear model (5.15 vs 5.15 °C, 5 workloads). Its hottest sensor tracks the hottest camera pixel poorly (correlation 0.62 vs 0.99 on the i7).

## Physical values used by the chip simulator (`physics/chip.py`)
Gathered from published sources; none are fitted to our infrared maps. "Estimate" marks our own reasoning.

| Value | Range used | Source |
|---|---|---|
| Die | 13.6 x 9.25 mm | about 13.6 x 9.1 mm reported for this die (search extracts of AnandTech 11738, WikiChip); height set to the 185-pixel map |
| Floorplan | 4 cores, ring, system agent, GPU, DDR | DATE'20 Fig. 10a (https://par.nsf.gov/servlets/purl/10195484), digitised, about ±0.03 of the die |
| Die thickness | 0.4-0.8 mm | 0.5 mm in DATE'20's model; range is an estimate |
| Silicon conductivity | 95-150 W/m/K | 148 (T/300)^-1.3 (https://www.iue.tuwien.ac.at/phd/palankovski/node34.html); low end for doped silicon |
| Silicon heat capacity | 1.75 MJ/m3/K | https://www.iue.tuwien.ac.at/phd/palankovski/node35.html |
| Package sheet conductance | 0.015-0.13 W/K | estimate from substrate and board values. The earlier plan's 0.5-20 W/K was 10-100x too high |
| Die to package | 1.5e3-2e4 W/m2/K | estimate from HotSpot defaults and DATE'20 |
| Package to cooler | 1.5e3-6e3 W/m2/K (die area) | estimate around 600 W/m2/K over the 42 x 24 mm package (DATE'20) |
| Three hot spots per core | random position and size | Hot-Trim (https://par.nsf.gov/servlets/purl/10410016) |
| Sensor error | ±2 °C offset, 1 °C steps, stops at 100 °C | Intel datasheet: up to ±5 °C; PCM reports degrees below TjMax |

## Core Ultra 7 155U layout (`app/presets.js`)
Third-party readings, not Intel figures. Tile edges about ±0.15 mm; enthusiasts' labels may be wrong; core numbering is a guess.
- Base tile 23.1 x 11.5 mm: https://wccftech.com/intel-could-dish-out-an-estimated-365000-next-gen-meteor-lake-cpu-tiles-per-month/
- Tile sizes: https://wccftech.com/intel-core-ultra-meteor-lake-cpu-die-shots-closer-look-at-various-cpu-gpu-io-chiplets/
- 2P+8E compute tile: https://www.techpowerup.com/294799/intel-meteor-lake-2p-8e-silicon-annotated (Locuza), https://cdn.nemez.net/die/ (Nemez)
- 15 W base, 57 W turbo, 110 °C limit: https://www.intel.com/content/www/us/en/products/sku/237327/intel-core-ultra-7-processor-155u-12m-cache-up-to-4-80-ghz/specifications.html
- Open questions: which graphics tile the 155U carries, and which side the E-cores face (inferred from the tile links lining up).
- Starting watts per block are our guess; no published split was found.

