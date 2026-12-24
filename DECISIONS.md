# Decisions log

Format: ID · date · decision · alternatives · why · trade-offs.

**D-001 · 2026-11-20 · Drop the synthetic-only layout plan (v0).**
- Alternatives: keep synthetic chiplet layouts plus surrogate optimization.
- Why: the owner wants real measured data as the evidence. Synthetic-only results support method claims, not hardware claims.
- Trade-off: lose the optimization study. The verified FV solver from v0 is reused.

**D-002 · 2026-11-21 · Don't depend on the full dataset or the authors (v1 superseded).**
- Alternatives: request the full R7 data and reproduce ThermTransformer.
- Why: the public excerpt has 100 samples per file, and there is no response channel the owner wants to rely on.
- Trade-off: no faithful reproduction of the 0.36 °C R7 result.

**D-003 · 2026-11-21 · Sim-to-real hybrid on the public i7 excerpt.**
- Design: physics (simulation-trained) heat model plus a tiny translator calibrated on k real workloads; test on the remaining workloads.
- Alternatives: pure ML on 1,900 frames; switch to a battery dataset.
- Why: real data is mostly kept for testing; physics supplies spatial structure; it answers a clear sim-to-real question.
- Trade-off: depends on how well simulation matches the rig (Gate G1).

**D-004 · 2026-11-21 · On-die temperature-sensor columns are detected by a data rule** (integer-valued, range ≤ 110, |corr| > 0.8 with mean map temperature), computed on calibration workloads only. Every headline result is reported with and without them.
- Why: about 9 columns correlate at −0.98 with the mean map temperature [measured locally]; ThermGAN found sensors to be the top inputs [paper-reported].

**D-005 · 2026-11-21 · The audit's "ridge LOWO 8.0 °C" number is retracted as a baseline.**
- Why: it used fixed λ = 10·n, which is excessive. M0's ridge tunes λ and the PCA rank by inner CV on calibration workloads.

**D-006 · 2026-11-21 · H-spec uses relative power without an absolute anchor on the i7.**
- Why: the column names are unknown, so no reliable power column exists. Only q/h and √(G/h) affect θ. G is fixed and h and q's scale are fitted.
- Trade-off: power maps are relative, not in watts.

**D-007 · 2026-11-21 · Pixel pitch is fixed at 50 µm** for the i7 maps [paper-reported], giving a map of 9.25 × 7.70 mm.

**D-008 · 2026-11-21 · Work on branch `dev`; author `krishbhagirath`; no co-author trailers anywhere.** The repo-local git identity is set to `krishbhagirath`.

**D-009 · 2026-11-22 · Gates G1 and G2 passed; the shared-layout factorisation needs more capacity.**
- G1: per-frame physics floor about 0.50 °C at both 37×31 and 19×16 basis resolution, against a 1.0 °C threshold, so H-spec is adequate.
- G2: per-workload power maps share hot regions (mean cosine 0.81), but some differ (min 0.51), for example single-core vs all-core workloads.
- Action: raise the factorisation's K from 8 to 16 or more, and initialise h near the G1 fit scale (~1e4, a generic prior, not fitted to test data). The 4.6 °C shared-basis error is a capacity/initialisation issue, not a physics failure.

**D-010 · 2026-12-24 · Corrections to earlier conclusions.**
- D-009 blamed "too few shared blocks" for the hybrid's 4.5 °C fit error. That was wrong: the Adam optimiser had not converged. An alternating non-negative least-squares solver (`physics/factor.py`) fits the same K = 8 to about 0.3 °C, and K = 4 to about 0.5 °C [measured locally, dev workloads].
- The excerpt frames are consecutive at 60 Hz (about 1.7 s per workload), not subsampled over minutes. Evidence: every telemetry row spans 16.67 ms, and the heat capacity implied by the heating rates (0.1-0.5 J/K) matches a bare die plus substrate. No paper states this, so it stays an inference.
- D-006 is superseded: the 170 columns are Intel PCM's CSV layout, so names and real package power in watts are available (`data/pcm.py`).
- The maps cover the full 9.1 mm die height but only about half of the 13.6 mm width; the right edge cuts through two cores. The zero-flux edge assumption is wrong there.

**D-011 · 2026-12-24 · Development / confirmation split of workloads.** Models are designed and tuned on 10 fixed DEV workloads; the 9 CONFIRM workloads are scored once at the end. Caveat: the earlier audit already reported linear-model errors on all 19 workloads, so CONFIRM is untouched for every model designed after this date, not for that audit.

**D-012 · 2026-12-24 · Physical inputs and a direct level prediction.** Six named inputs (4 core temperatures, package power, smoothed package power) beat all 170 raw columns, and predicting the map's mean separately from its pattern removes most of the remaining level error. On DEV the physics layout and a PCA pattern then tie, so the gain is NOT attributed to the physics. A single power rule shared by all cores was tried and rejected (pattern error doubled).

**D-013 · 2026-12-24 · Reference model rebuilt on the i7, not the R7.** The public R7 file is one continuous recording (100 windows, each shifted by one step), so it holds no unseen data. ThermTransformer is rebuilt from its published description and trained on the i7's 19 workloads. Unstated settings are chosen on DEV only.

**D-014 · 2026-12-24 · Dataset facts updated from upstream** (checked in the source repo): licence CC BY-NC 4.0; official column names match `data/pcm.py`; metrics and images captured synchronously at 60 Hz; 50 µm per pixel. Open conflict: upstream says the integrated GPU is inside the captured region, while a 9.25 x 7.70 mm window cannot hold a 13.6 x 9.1 mm die and our maps show heat crossing the right edge.

**D-015 · 2026-12-24 · No additional measured chip heat maps were found publicly** (search covered Zenodo, DataCite, Hugging Face, Kaggle, GitHub, Figshare, OSF and lab pages). One IEEE DataPort set (i7-6600U, 25 Hz infrared, DOI 10.21227/95m0-wj49) is unverified because the page blocks automated access.

**D-016 · 2026-12-24 · Simulation is used as a prior, and only matters with few real recordings.** A physics simulator of the chip (`physics/chip.py`: full die, two layers, transient, published floorplan and material ranges, imperfect sensors) generates (sensor readings, power) -> map pairs. On DEV, with both arms at their best fixed setting, simulation + real vs real only: 3.89 vs 7.85 °C with 1 workload, 2.06 vs 3.28 with 2, 1.96 vs 2.31 with 3, 1.37 vs 1.47 with 5, and no gain at 9 (1.25 vs 1.22). Simulation alone (zero real maps): 4.74 °C [measured locally].

**D-017 · 2026-12-24 · No neural heat surrogate and no A100 job.** A small neural net trained on the simulation transferred worse than a linear model (5.74 vs 4.74 °C on DEV with zero real maps), and the exact solver takes about 25 ms per sample, so there is nothing for a surrogate to speed up. Only one small network was tried, so this is a cost-benefit call, not proof that no network could help.

**D-018 · 2026-12-24 · Neural baselines get inputs clipped to ±5 standard deviations.** Without it the rebuilt ThermTransformer reached 22.7 °C on an unseen workload whose inputs lay up to 20 standard deviations out. Clipping is applied to all neural baselines so they are not weakened unfairly.

**D-019 · 2026-12-24 · Direction: a physics tool that adapts to a laptop's own cooling.** The trained i7 model is tied to one chip in one rig. The heat solver is not: it needs a layout, watts and one cooling number, which sensors can supply. The go/no-go test passed on the thermal test chip: fan off, 11 unseen patterns, 22.0 °C error without adapting, 3.8 °C after refitting one number from total power and 4 sensors, 7.2 °C for a plain sensor average.

**D-020 · 2026-12-24 · Correction: sampling rate of the test-chip files.** The heatsink files are 10 Hz (the authors' plot scripts and the paper's 30-minute steps); we had read them as 1 kHz. The "4.2 °C while heating, two layers are not enough" conclusion is withdrawn: with the right clock it is 1.6 °C, and 0.9 °C on the 1 kHz pulses with nothing refitted.

**D-021 · 2026-12-24 · The map's value is location, not the hottest number.** On the i7's confirmation programs a straight-line-corrected hottest sensor is 1.9 °C off, the model 1.6 °C.

**D-022 · 2026-12-24 · Final comparison complete.** On the 9 confirmation programs: ours 1.39 °C, linear model on 170 columns 1.84 °C, rebuilt ThermTransformer 5.85 °C (0.89 °C on random frames). Ours is better than the transformer on 9 of 9 programs. This is evidence about small, honestly split data, not about the published model with its full dataset.

