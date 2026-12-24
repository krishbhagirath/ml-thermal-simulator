# Tasks

Status: `[ ]` pending · `[~]` active · `[x]` done · `[!]` blocked

## RESUME HERE (2026-12-24)
- Study: DONE. All tables and figures are generated (`scripts/make_report.py`, `scripts/make_figures.py`).
- Tool: live at https://krishbhagirath.github.io/ml-thermal-simulator/ from `app/`. Publish with `sh scripts/publish_app.sh`.
- Validated on the thermal test chip: `scripts/validate_physics.py`, `scripts/validate_app.py`. Tests: `tests/test_app_engine.py`.
- NEXT: the owner records an HWiNFO log on their Core Ultra 7 155U (5 min idle, 10 min heavy). Check the column names for the
  low-power cores and power columns, compare the prediction with sensors left out of the fit, then report honestly.
- `main` is updated only with the owner's OK.
- The older checklist below describes the superseded first design (see D-010 to D-022).

## M0: scaffold, data, splits, metrics, baselines
- [x] T0.1 pyproject, package skeleton, pytest config, CI (CPU)
- [x] T0.2 `data/safe_pickle.py` (whitelist unpickler) + malicious-pickle test
- [x] T0.3 `data/ucr.py`: load the i7/i5 excerpts → cached `.npz` in `data/cache/`
- [x] T0.4 `data/splits.py`: S-RAND, S-CAL-k (fixed seed draws), S-LOWO, calibration validation tail; overlap tests
- [x] T0.5 `data/features.py`: calibration-only z-score, sensor-column rule (D-004)
- [x] T0.6 `evaluation/metrics.py` (per-map RMSE, peak, hotspot location, IoU, corr) + `stats.py` (hierarchical bootstrap)
- [x] T0.7 `models/baselines.py`: B-MEAN, B-COPY, B-RIDGE (inner-CV λ and k)
- [x] T0.8 `scripts/audit_data.py` → `results/leakage.json` + leakage figure

## M1: physics
- [x] T1.1 `physics/dct.py` (torch DCT-II/III via FFT) + scipy cross-check
- [x] T1.2 `physics/spectral.py` H-spec steady and transient
- [x] T1.3 `physics/fv.py` 1-layer and 2-layer FV assembly + solve; FV == H-spec test
- [x] T1.4 `physics/inversion.py` Laplacian inversion with denoising
- [x] T1.5 `physics/powermaps.py` random simulation power maps

## M2: gates
- [x] T2.1 G1 representation floor (per-frame non-negative fit) on calibration frames
- [x] T2.2 G2 layout consistency of inverted maps
- [x] T2.3 record outcomes in DECISIONS.md

## M3: hybrid (H-spec) + baselines + protocol
- [x] T3.1 `models/translator.py` (basis maps + coefficients + T_base)
- [x] T3.2 `training/calibrate.py` through the frozen heat model
- [x] T3.3 B-MLP, B-CNN, B-TF
- [~] T3.4 `evaluation/protocol.py` S-CAL-k runner, k ∈ {1, 3, 5, 10} × 20 draws, ± sensors
- [ ] T3.5 REF-ALL (S-LOWO) for the pure-ML baselines

## M4: H-net
- [ ] T4.1 `scripts/gen_sim.py` domain-randomised 2-layer simulation dataset
- [ ] T4.2 `models/heatnet.py` FNO / U-Net + `scripts/train_heatnet.py` (resumable)
- [ ] T4.3 measure local training speed → local or DGX (G3)
- [ ] T4.4 hybrid with H-net through the protocol

## M5: UQ, ablations, latency
- [ ] T5.1 translator ensembles; workload-level conformal; coverage and AUROC
- [ ] T5.2 ablations: window w, K basis maps, transient H-spec
- [ ] T5.3 latency (CPU single-sample)

## M6: report
- [ ] T6.1 figures from `results/`
- [ ] T6.2 README results + technical report

## Blocked / waiting on owner
- (none)
