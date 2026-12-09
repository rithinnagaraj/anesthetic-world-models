# Implementation Plan — VitalDB Anesthesia World Models (for a coding agent)

Oct 6, 2026 · @Rithin Nagaraj

## Feasibility

Yes: one preprocessing script, shared Python modules and one notebook per experiment fit this project. Two conditions make it work, and one design change is required.

**Condition 1 — training lives in shared code and runs from scripts, not inside notebooks.** Training is roughly 100 GPU-hours across 75+ runs, and E2–E6 reuse the same trained models. A notebook kernel restart would lose hours of work, and retraining per notebook would multiply the cost. Notebooks therefore load models from a checkpoint registry and only report what is missing.

**Condition 2 — notebooks run in a fixed order.** Later experiments consume earlier outputs:

- E3 reuses E2's probe responses.
- E4 needs the trained world models.
- E5 reruns E1, E2 and E4's library functions on ablation variants.
- E6 needs E4's behavior-cloning policy.

**Required design change — policies must act on observations, not latent states.** A Dreamer-style actor normally reads its own world model's latent state, which no other model can produce. E4 evaluates every policy inside every other world model and on real data. So the actor's input is a model-agnostic observation-history vector (recent BIS, MAP, HR, recent doses, covariates). The critic may still use the training model's latent state, because it is used only during training.

**How to use this document:** give it to the coding agent as Markdown. The research plan defines the science; this document defines the code. Where they differ, the research plan wins and the agent should flag the conflict.

## Repository layout

All reusable logic lives in an installable package, `awm`; notebooks and scripts only call it. Create this tree first.

```
vitaldb-wm/
├── README.md                     # setup, run order, how to reproduce
├── pyproject.toml                # package "awm", pinned dependencies
├── configs/
│   ├── data.yaml                 # cohort filters, thresholds, split seed
│   ├── models/                   # one YAML per world model
│   │   ├── gru.yaml
│   │   ├── transformer.yaml
│   │   ├── rssm.yaml
│   │   ├── rssm_ensemble.yaml
│   │   ├── hybrid.yaml
│   │   ├── phase/                # E3 phase-input variants
│   │   └── ablations/            # E5 variants
│   ├── reward.yaml
│   ├── policy.yaml
│   ├── probes.yaml               # probe arms, tolerances, horizons
│   └── criteria.yaml             # pre-registered hypothesis thresholds
├── scripts/
│   ├── preprocess.py             # the single data pipeline
│   ├── train_world_model.py      # CLI: --model rssm --seed 0
│   ├── train_policy.py           # CLI: --world-model rssm --seed 0
│   ├── train_all.sh              # queues every training run
│   └── generate_semisynth.py     # E6 only
├── src/awm/
│   ├── data.py                   # load processed data, datasets, features
│   ├── pkpd.py                   # Schnider, Minto, interaction model (torch)
│   ├── models.py                 # all world-model architectures
│   ├── train.py                  # world-model training loop
│   ├── registry.py               # checkpoint save/load by config hash
│   ├── reward.py
│   ├── policy.py                 # actor-critic in imagination, MOPO penalty
│   ├── baselines.py              # BC, CQL, FQE via d3rlpy
│   ├── evaluation.py             # open-loop metrics, cross-evaluation
│   ├── probes.py                 # intervention arms and scoring
│   ├── stats.py                  # patient bootstrap, correlations, regression
│   ├── pas_env.py                # E6 only: PAS closed-loop wrapper
│   ├── plotting.py
│   └── utils.py                  # seeding, config hashing, paths
├── notebooks/
│   ├── E1_predictive_benchmark.ipynb
│   ├── E2_intervention_probes.ipynb
│   ├── E3_incision_confounding.ipynb
│   ├── E4_policy_cross_eval.ipynb
│   ├── E5_ablations.ipynb
│   └── E6_semisynthetic_oracle.ipynb
├── tests/
├── data/                         # gitignored: raw/, processed/, semisynth/
└── artifacts/                    # gitignored: checkpoints/, results/, figures/
```

If one `models.py` grows past about 1,000 lines, the agent may split it into a `models/` subpackage, keeping `from awm.models import ...` working.

## Run order

The preprocessing script runs once, training scripts run next, and the notebooks run in the order below.

&#91;embedded content: Run order · 1 data script, training scripts, 6 notebooks\]

Run top to bottom; notebooks in the same row are independent of each other. E5 also reruns E4's policy code on the ablation variants (not drawn as an arrow). E6 is dashed because it is optional.

## Rules for the coding agent

These rules apply to every file. Breaking rules 1, 5 or 6 invalidates results, so treat them as hard constraints.

1. **Notebooks orchestrate only.** They load data and checkpoints, call `awm` functions, plot and check hypotheses. No model class, training loop or metric is defined inside a notebook.
2. **Parameterized notebooks.** The first code cell is tagged `parameters` so each notebook runs headless with papermill, for example `papermill notebooks/E2_intervention_probes.ipynb out.ipynb -p QUICK True`. Standard parameters: `QUICK` (20 cases, 1 seed, few steps, for smoke tests), `FINAL` (use the test split), `DATA_VERSION`.
3. **Training runs from scripts.** Notebooks call `registry.get_or_train(cfg, seed, allow_train=False)`. If a checkpoint is missing it raises an error that prints the exact command to run. `allow_train=True` is permitted only in `QUICK` mode.
4. **Everything is keyed.** Checkpoints and results are keyed by model name, config hash, seed and data version. Results go to `artifacts/results/E{n}/` as Parquet; figures to `artifacts/figures/E{n}/` as PNG and PDF.
5. **Test split is locked.** Only `data.load_split("test", final=True)` returns test data. All development uses validation data; final numbers come from one run with `FINAL=True`.
6. **No pump concentrations as inputs.** The Orchestra `_CE` and `_CP` tracks are stored separately and used only to validate `pkpd.py`. No model, policy or feature may read them.
7. **Seeds everywhere.** Call `utils.seed_everything(seed)` at the start of every run. Stochastic rollouts take an explicit `seed` argument.
8. **Hypothesis checks are code.** Each notebook ends with a cell that reads `configs/criteria.yaml`, computes the pre-registered quantities and prints each hypothesis as supported or not supported, with numbers and confidence intervals.
9. **Dependencies.** Python 3.11, PyTorch 2.x, `vitaldb`, `python-anesthesia-simulator`, `d3rlpy` 2.x, pandas, pyarrow, numpy, scipy, statsmodels, `properscoring` (for CRPS), matplotlib, papermill, pytest. Pin exact versions in `pyproject.toml` after the first working install.
10. **Report at milestones.** After each milestone in the checklist below, stop and report what was built, test results, and any deviation from this plan.

### Agent scope: code and CPU tests only

The agent writes all code and runs only CPU-bound checks. I run everything that needs a GPU, a long download or hours of compute.

- **The agent may run:** `pytest -m "not gpu"`, `preprocess.py --limit 20`, and any script or notebook in quick mode on CPU (`--quick --device cpu`, or papermill with `-p QUICK True -p DEVICE cpu`).
- **The agent must not run:** the full `preprocess.py`, `train_all.sh`, any full training run, or any notebook with `QUICK=False`.
- **Every script and notebook takes a device setting** (`--device`, `DEVICE`), defaulting to GPU when available. Quick mode must finish on CPU within 15 minutes using tiny configs (`configs/models/*_quick.yaml`).
- **Tests that need a GPU** carry `@pytest.mark.gpu` so CPU runs skip them.
- **When work needs a GPU run,** the agent stops and tells me the exact command to run, then waits for my results before continuing.

## Step 1 — Data preprocessing script

`scripts/preprocess.py` is the only code that touches raw VitalDB. It produces one versioned dataset in `data/processed/` that every notebook uses. It must be resumable and deterministic.

**Command:** `python scripts/preprocess.py --config configs/data.yaml --workers 8 [--limit 50]`. Use `--limit 50` for the first end-to-end run.

### Steps

1. **Fetch metadata.** Download the clinical table (`https://api.vitaldb.net/cases`) and the track list (`https://api.vitaldb.net/trks`, one row per case and track name). Cache both in `data/raw/`.
2. **Select candidates from metadata only.** Keep cases where `ane_type` is General, anesthesia lasts at least 60 minutes, and these tracks exist: `BIS/BIS`, `BIS/SQI`, `Orchestra/PPF20_RATE` or `Orchestra/PPF20_VOL`, `Orchestra/RFTN20_RATE` or `Orchestra/RFTN20_VOL`, `Solar8000/ART_MBP` or `Solar8000/NIBP_MBP`, and `Solar8000/HR`. Print every track name containing `SEVO` or `DES` and add the confirmed volatile-agent tracks to `data.yaml`.
3. **Download signals.** For each candidate, call `vitaldb.load_case(caseid, tracks, 1)` at 1 s resolution, including the pump `_CE`/`_CP` tracks and the volatile tracks. Save as `data/raw/cases/{caseid}.parquet`. Use a thread pool with retries; skip cases already cached.
4. **Apply signal-level filters.** Drop cases where either drug infuses for under 30 minutes in total, any volatile agent track exceeds the threshold in `data.yaml` (start at 0.1%), or under 50% of BIS samples are valid.
5. **Crop** to the interval from `anestart` to `aneend`, clipped to the recording. `anestart` can be negative (before recording start).
6. **Mask invalid samples at 1 s:** BIS where SQI < 50 or outside 0–100; MAP outside 20–200 mmHg; HR outside 20–200 bpm.
7. **Resample to 10 s bins.** Observations: median of valid samples in the bin; mask = 1 if any valid sample exists. Store no interpolated values; analysis code may interpolate gaps of 60 s or less for plots only.
8. **Compute actions per bin.**
   - Drug delivered = difference of the cumulative volume track × concentration (propofol 20 mg/mL, remifentanil 20 µg/mL). This captures boluses.
   - If the difference is negative (syringe change or reset) or the volume track is missing, use rate × 10 / 3600 instead.
   - Convert: propofol mg/kg/h = mg per bin ÷ weight × 360; remifentanil µg/kg/min = µg per bin ÷ weight × 6.
   - Log, per case, how far volume-based and rate-based amounts disagree in bins without a bolus.
9. **Phase features,** in minutes from `anestart`: `t_since_anestart`, `post_incision` (1 from `opstart` onward), `t_since_opstart` (0 before incision), and `maintenance` (1 from `anestart` + 15 min to `opend`).
10. **Split by `subjectid`** into 70% train, 15% validation and 15% test, using the seed in `data.yaml`.
11. **Normalization statistics from training cases only:** mean and SD per observation; 99.5th percentile per action for scaling to \[0, 1\].
12. **Frozen evaluation sets,** with a fixed seed:
    - E1 anchors: every 30 steps (5 min) in maintenance, in validation and test cases, with at least 10 min of history and 15 min of future.
    - E2 probe states: 500 per split from maintenance, with BIS 40–60 and valid MAP at the probe step. Store `stratum` (`pre_incision` if before `opstart`, otherwise `post_incision`) for E3.
13. **Write the manifest and QC report:** library versions, git commit, config hash, file checksums, counts after each filter, missingness per signal, and distribution summaries.

### Output files

| File | One row per | Key columns |
| --- | --- | --- |
| `cohort.parquet` | Case | caseid, subjectid, split, age, sex, height, weight, asa, anestart, opstart, opend, aneend, map\_source, n\_steps |
| `timeseries.parquet` | Case × 10 s step | caseid, step, t\_min, bis, map, hr, m\_bis, m\_map, m\_hr, prop\_mgkgh, remi\_ugkgmin, t\_since\_anestart, post\_incision, t\_since\_opstart, maintenance |
| `pump_ce.parquet` | Case × 10 s step | caseid, step, ppf\_cp, ppf\_ce, rftn\_cp, rftn\_ce (validation of `pkpd.py` only) |
| `norm_stats.json` | — | Observation mean and SD; action scale (training split only) |
| `anchors_e1.parquet` | Anchor | caseid, step, split |
| `probe_states.parquet` | Probe state | probe\_id, caseid, step, split, stratum |
| `cohort_flow.csv` | Filter step | step, n\_cases, n\_subjects |
| `manifest.json`, `qc_report.md` | — | Versions, seeds, checksums, QC tables |

### Acceptance checks

- No `subjectid` appears in more than one split.
- Normalization statistics come from training cases only: assert that dropping all validation and test cases leaves them unchanged.
- Volume-based and rate-based drug amounts agree within 5% in bins without a bolus, for at least 95% of cases; list the exceptions.
- Rerunning the script produces byte-identical outputs (same checksums).
- `cohort_flow.csv` counts decrease monotonically and are reported in the QC report.

## Step 2 — Shared library modules

The `awm` package holds every piece of logic that more than one notebook needs. Build modules in the order listed; each has a unit test before the next starts.

### `utils.py` and `registry.py`

- `seed_everything(seed)`; `config_hash(cfg)`: SHA-1 of the sorted YAML dump, first 10 characters.
- Checkpoint path: `artifacts/checkpoints/{name}/{config_hash}/seed{n}/` containing `model.pt`, `config.yaml`, `metrics.json` and the data version.
- `registry.get_or_train(cfg, seed, allow_train)`, `registry.load(name, seed, data_version)`, `registry.list(filter)`. `list` must return every trained world model, because E2 and E5 compute correlations across all of them.

### `data.py`

- `load_cohort()`, `load_split(name, final=False)`, `load_norm_stats()`.
- `SequenceDataset`: windows of 96 steps with stride 48 from training cases. Returns normalized observations, masks, scaled actions, covariates and phase features as tensors.
- `obs_features(history)`: the model-agnostic policy input. The last 6 steps (1 min) of BIS, MAP and HR, the last 6 actions, and the covariates, flattened. The same function is used in imagination, on real data, and by the baselines.

### `pkpd.py`

- Batched PyTorch implementation of the Schnider (propofol) and Minto (remifentanil) models: covariates → rate constants, volumes and ke0.
- Exact zero-order-hold discretization over 10 s with `torch.linalg.matrix_exp`; `effect_site(doses, params) -> Ce trajectories`.
- Propofol–remifentanil interaction model for BIS (the Bouillon response surface). Port the equations from the PAS source code rather than retyping them from papers.
- `PKPDReference`: a `WorldModel` (interface below) that predicts BIS from pharmacology alone. Before any probe, it is initialized by replaying the case's real dose history up to the probe step.
- **Tests:** match PAS outputs on the same inputs to 1e-3 relative error. Report the median error of computed Ce against the pump's `_CE` tracks; a large error means the pump used a different PK model, which must be noted, not "fixed".

### `models.py`

One abstract class and six implementations.

```python
class WorldModel(nn.Module):
    def observe(self, obs, mask, act, ctx, phase=None) -> State: ...
    def imagine(self, state, future_act, n_samples, seed) -> Tensor: ...  # [n_samples, H, 3]
    def loss(self, batch) -> dict: ...  # 'total' plus logged components
```

| Class | Key settings (from config) |
| --- | --- |
| `GRUWorldModel` | Hidden 256, Gaussian head, teacher forcing with scheduled sampling |
| `TransformerWorldModel` | Causal, 4 layers, width 128, 360-step context |
| `RSSMWorldModel` | GRU state 256, Gaussian stochastic state 32, 2-layer MLP encoder and decoder of 256, KL balance 0.8, free bits 1 nat |
| `EnsembleWorldModel` | Wraps 5 RSSMs; `imagine` also returns the across-member SD |
| `HybridWorldModel` | PK block, patient-latent encoder (first 20 min), PD block, residual RSSM, L2 residual penalty |
| `PKPDReference` | Defined in `pkpd.py`, registered here for uniform loading |

`HybridWorldModel` exposes ablation flags so E5 needs no new classes: `use_pk`, `use_patient_latent`, `stochastic_residual`, `use_phase`, `residual_sees_dose`. Black-box models take `use_phase` too, for E3. Missing observations contribute no likelihood, and the RSSM posterior falls back to the prior.

### `train.py`

- `train_world_model(cfg, seed)`: Adam at 3e-4, batch 64, gradient clipping at 100, up to 100k steps, bf16 autocast on GPU.
- Every 2k steps: validation 15-minute open-loop NLL; keep the best checkpoint; stop after 10 checks without improvement.
- `scripts/train_world_model.py` is a thin CLI over this function. `scripts/train_all.sh` runs one group of jobs at a time, chosen with `--group` (`main`, `phase`, `policies`, `ablations`, `semisynth`). Jobs run sequentially, log to files so they survive a closed terminal, and skip checkpoints that already exist; `--dry-run` prints the commands without running them. `main` is the 25 core runs (5 models × 5 seeds).
  - `scripts/status.py` prints, per group, which checkpoints exist and which are still missing, so I can see what to run next.

### `reward.py`

`reward(obs, act, prev_act, cfg)`, vectorized in torch: zero inside BIS 40–60; linear penalties outside the band, for MAP below 65 mmHg, for dose, and for rate changes. All weights come from `reward.yaml`. The identical function scores imagination, real data and E6.

### `policy.py`

- Actor: 2-layer MLP of 256 on `obs_features`, tanh-squashed Gaussian over scaled rates.
- Critic: MLP on the world model's latent state plus `obs_features`, with an EMA target network (0.98).
- `imagine_rollout(world_model, start_states, actor, H=60)`: at each step, sample observations from the model, build `obs_features`, and act.
- λ-returns with γ = 0.99 and λ = 0.95; entropy regularization; about 50k updates; world model frozen.
- MOPO option: reward minus β × ensemble SD of predicted BIS.
- `scripts/train_policy.py --world-model <name> --seed <n> [--mopo-beta 1.0]` saves through the registry.

### `baselines.py`

- Build a d3rlpy `MDPDataset` from training maintenance segments using `obs_features` and `reward`.
- Behavior cloning (MSE on clinician actions), continuous CQL, and fitted Q evaluation (FQE).
- Wrap each trained baseline so it exposes the same `act(obs_features)` method as `policy.py` actors.

### `evaluation.py`, `probes.py`, `stats.py`, `plotting.py`

- `evaluation.evaluate_openloop(model, anchors, horizon=90, n_samples=50)`: long-format table of RMSE, MAE, CRPS and 90% interval coverage at 1, 5 and 15 minutes.
- `evaluation.cross_evaluate(policies, judges, start_states, horizon=180)`: returns a policy × judge matrix of mean returns; `exploitation_gap(matrix)`.
- `probes.load_arms("probes.yaml")`, `probes.probe(model, state, arm, seed)` using common random numbers for baseline and intervention arms, and `probes.score(responses, reference)`, returning sign-violation rate, Kendall's τ, time-to-peak error, magnitude ratio and interaction consistency.
- `stats.patient_bootstrap(df, fn, n=1000)` (resample patients, not rows), `stats.spearman`, `stats.cluster_ols` (statsmodels with patient-clustered standard errors).
- `plotting.py`: one consistent style, model colours fixed across all figures.

## Step 3 — Experiment notebooks

Each experiment is one notebook with the same skeleton: a parameters cell, a load cell, analysis sections, a save cell and a hypothesis-check cell. Each must run end to end with `QUICK=True` in under 15 minutes before any full run.

### E1 — `E1_predictive_benchmark.ipynb`

**Needs:** processed data; checkpoints for GRU, Transformer, RSSM, ensemble and hybrid (5 seeds each); `PKPDReference`.

**Cells**

1. Parameters: `QUICK`, `FINAL`, `MODELS`, `SEEDS`, `N_SAMPLES=50`.
2. Load cohort, anchors (`anchors_e1.parquet`) and models from the registry; stop with run commands if any are missing.
3. For each model and seed, run `evaluate_openloop` on all anchors.
4. Aggregate per model with patient-bootstrap 95% CIs.
5. Figures: error versus horizon (1, 5, 15 min) for BIS and MAP; 90% interval coverage per model; three example rollouts with clinician doses overlaid.

**Saves:** `results/E1/openloop.parquet`, `results/E1/summary.csv`.

**Check:** prints the best black-box and the hybrid 5-minute BIS RMSE, and whether the hybrid is within the H2 accuracy margin.

### E2 — `E2_intervention_probes.ipynb`

**Needs:** E1's checkpoints, `probe_states.parquet`, `configs/probes.yaml`.

**Cells**

1. Parameters: as E1, plus `ARMS` (default: all arms in `probes.yaml`).
2. For each probe state, filter 10 minutes of history into each model and run the baseline arm and every intervention arm with the same seed, 50 samples, 15-minute horizon.
3. Run the identical arms through `PKPDReference`.
4. Save raw responses: one row per model, seed, probe, arm and step, with ΔBIS and ΔMAP.
5. Score with `probes.score`; bootstrap CIs by patient.
6. Figures: sign-violation rate by model and arm (propofol and remifentanil panels); dose-ladder curves; bolus time course versus the reference; magnitude-ratio box plots.
7. Preliminary H1a: Spearman ρ between E1 RMSE and E2 sign-violation rate across available models. The final value is computed in E5.

**Saves:** `results/E2/responses.parquet`, `results/E2/scores.parquet`.

**Check:** H1 and the H2 probe criterion, from `criteria.yaml`.

### E3 — `E3_incision_confounding.ipynb`

**Needs:** processed data; `results/E2/responses.parquet`; phase-input checkpoints (`configs/models/phase/`, 3 seeds each).

**Cells**

1. **Event-triggered averages.** Detect remifentanil changes: mean rate in the minute after differs from the minute before by at least 20%. Average MAP and BIS from −5 to +10 minutes around increases and decreases separately, with patient-bootstrap bands. Repeat aligned on `opstart`.
2. **Naive regression.** `stats.cluster_ols`: 5-minute change in BIS (and MAP) on change in each drug rate, controlling for current BIS, MAP and covariates. Report coefficients with clustered CIs.
3. **Stratified probes.** Join E2 responses with `probe_states.stratum`; sign-violation rate by stratum × drug × model.
4. **Phase-input models.** Run the E2 probe procedure on phase-input checkpoints by calling the same `awm.probes` functions; compare post-incision sign-violation rates with and without phase inputs.
5. Figures: event-triggered averages; coefficient plot; sign-violation rate by stratum and drug.

**Saves:** `results/E3/events.parquet`, `results/E3/regression.csv`, `results/E3/stratified.parquet`.

**Check:** H1b.

## Tests and milestones

The agent works through the milestones in order and stops to report after each one. A milestone is done only when its tests pass.

### Required tests (`tests/`)

| Test file | What it asserts |
| --- | --- |
| `test_preprocess.py` | Unit conversions on a synthetic case; 10 s binning and masks; no subject in two splits; normalization from training cases only; deterministic reruns |
| `test_pkpd.py` | Ce and BIS match PAS within 1e-3 relative error; discretization matches a fine-step ODE solve |
| `test_models.py` | Output shapes for every model; `imagine` with the same seed returns identical samples; each model overfits 5 cases |
| `test_hybrid_isolation.py` | In `HybridWorldModel` with `residual_sees_dose=False`, the gradient of the residual output with respect to future actions is exactly zero |
| `test_probes.py` | An arm identical to the baseline gives a zero response under common random numbers; on `PKPDReference`, sign-violation rate is 0 |
| `test_reward.py` | Reward is 0 inside the BIS band at baseline dose; penalties are monotone |
| `test_policy_portability.py` | A policy trained in one world model runs unchanged in every other model and on real data through `obs_features` |

`test_hybrid_isolation.py` protects the core claim of H2: if it fails, the hybrid model's dose response is no longer constrained by pharmacology.

### Milestones

- [ ] **M1 — Skeleton (agent).** Repository tree, `pyproject.toml`, configs, empty modules; `pytest -m "not gpu"` runs.
- [ ] **M2 — Data code (agent).** `preprocess.py` complete; runs on `--limit 20`; preprocessing tests pass. *Then I run the full preprocessing and review the QC report.*
- [ ] **M3 — Pharmacology (agent).** `pkpd.py` matches PAS on CPU; script that reports computed Ce versus pump Ce.
- [ ] **M4 — World-model code (agent).** `models.py`, `train.py`, registry, `train_all.sh`, `status.py`; every model overfits 5 cases on CPU in quick mode; `test_hybrid_isolation.py` passes. *Then I run `train_all.sh --group main`.*
- [ ] **M5 — E1 notebook (agent).** Runs end to end in quick mode on CPU.
- [ ] **M6 — E2 notebook (agent).** `probes.py` and notebook, quick mode on CPU; probe arms frozen in `probes.yaml`.
- [ ] **M7 — E3 notebook (agent).** Phase-input configs and notebook, quick mode on CPU.
- [ ] **M8 — E4 code (agent).** `policy.py`, `baselines.py`, `train_policy.py`, notebook; a policy trains for a few hundred steps on CPU in quick mode; `test_policy_portability.py` passes.
- [ ] **M9 — E5 notebook (agent).** Ablation configs and notebook, quick mode on CPU.
- [ ] **M10 — E6 code (agent, optional).** `pas_env.py`, `generate_semisynth.py` on 5 cases, notebook in quick mode. Only after I confirm E6 is in scope.
- [ ] **M11 — Full runs (me).** I follow the run book below; the agent fixes bugs I report from those runs.

### E4 — `E4_policy_cross_eval.ipynb`

**Needs:** world-model checkpoints (seed 0 of each architecture, plus the ensemble); policy checkpoints from `scripts/train_policy.py` (3 seeds per world model, plus MOPO with β = 0.5, 1 and 2).

**Cells**

1. Parameters: `QUICK`, `FINAL`, `WORLD_MODELS`, `POLICY_SEEDS`, `HORIZON=180`, `N_START=500`.
2. Load policies; print the training command for any that are missing.
3. Train baselines in-notebook through `awm.baselines` (they are fast): behavior cloning, and CQL with its weight chosen by validation FQE. Save both to the registry; E6 reuses the BC policy.
4. Sample 500 held-out start states (validation, or test when `FINAL`), filtering each into every judge. Judges are all world models plus `PKPDReference` initialized from the real dose history.
5. `cross_evaluate` → policy × judge return matrix; `exploitation_gap` per policy.
6. FQE value of every policy on real held-out transitions.
7. Clinician agreement: mean absolute action difference, and share of steps changing dose in the same direction.
8. Safety checks: share of states with BIS < 40 where propofol is increased; share with MAP < 65 mmHg where remifentanil is increased.
9. Figures: return-matrix heatmap (policies as rows, judges as columns); gap per world model with CIs; gap versus MOPO β.

**Saves:** `results/E4/returns.parquet`, `results/E4/gaps.csv`, `results/E4/fqe_agreement_safety.csv`.

**Check:** H3.

### E5 — `E5_ablations.ipynb`

**Needs:** ablation checkpoints from `configs/models/ablations/` (3 seeds each) and their policies.

Variants: `no_pk`, `no_patient_latent`, `deterministic_residual`, `no_phase`, `residual_sees_dose`.

**Cells**

1. Run the E1, E2 and E4 procedures on each variant by calling the same `awm` functions. Never import code from another notebook.
2. Ablation table: each variant's 5-minute BIS RMSE, sign-violation rate and exploitation gap next to the full hybrid model.
3. **Final H1a:** Spearman ρ between E1 RMSE and E2 sign-violation rate across every world model in the registry (at least 20), with a bootstrap CI. Scatter plot with model families coloured.

**Saves:** `results/E5/ablations.csv`, `results/E5/h1a.csv`.

**Check:** H1a; whether `residual_sees_dose` reintroduces violations (the key control for H2).

### E6 — `E6_semisynthetic_oracle.ipynb` (optional)

**Needs:** E4's BC policy; `src/awm/pas_env.py`; `scripts/generate_semisynth.py`.

**Generation script.** For each cohort case: create a PAS `Patient` with the case's age, sex, height and weight. Add a hidden stimulation disturbance starting at the case's `opstart`. Step the patient every 10 s in closed loop with the BC policy plus small action noise. Write the trajectories to `data/semisynth/` in exactly the schema of `data/processed/`, with the same splits, so all `awm` code runs unchanged with `DATA_VERSION="semisynth"`.

**Cells**

1. Train all world models on the synthetic dataset (via scripts; 3 seeds).
2. Rerun the E2 probes with true PAS responses as the reference instead of `PKPDReference`.
3. Train policies in each world model, then evaluate them in PAS for their true return and regret (best PAS-trained controller minus the policy's true return).
4. Validate the gap metric: Spearman ρ between E4-style exploitation gap and true regret across policies.

**Saves:** `results/E6/probes.parquet`, `results/E6/true_returns.csv`.

**Check:** H1, H1b and H3 against ground truth; whether the gap ranks policies like true regret.

## Run book (commands I run)

These are the GPU and long-running steps, in order. Before each training group, `python scripts/status.py` shows what exists; after it, rerun `status.py` to confirm nothing is missing. Notebook outputs go to `artifacts/runs/`.

**0. Setup (once)**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -m "not gpu"
```

**1. Data**

```bash
python scripts/preprocess.py --config configs/data.yaml --workers 8
```

Read `data/processed/qc_report.md` and `cohort_flow.csv` before going further.

**2. GPU smoke test**

```bash
pytest -m gpu
python scripts/train_world_model.py --model rssm --seed 0 --quick
```

**3. Main world models, then E1 and E2**

```bash
bash scripts/train_all.sh --group main
papermill notebooks/E1_predictive_benchmark.ipynb artifacts/runs/E1.ipynb
papermill notebooks/E2_intervention_probes.ipynb artifacts/runs/E2.ipynb
```

**4. Phase-input models, then E3**

```bash
bash scripts/train_all.sh --group phase
papermill notebooks/E3_incision_confounding.ipynb artifacts/runs/E3.ipynb
```

**5. Policies, then E4**

```bash
bash scripts/train_all.sh --group policies
papermill notebooks/E4_policy_cross_eval.ipynb artifacts/runs/E4.ipynb
```

**6. Ablations, then E5**

```bash
bash scripts/train_all.sh --group ablations
papermill notebooks/E5_ablations.ipynb artifacts/runs/E5.ipynb
```

**7. Optional: E6**

```bash
python scripts/generate_semisynth.py
bash scripts/train_all.sh --group semisynth
papermill notebooks/E6_semisynthetic_oracle.ipynb artifacts/runs/E6.ipynb
```

**8. Final run on the test split (once, from a clean checkout)**

```bash
for nb in E1_predictive_benchmark E2_intervention_probes E3_incision_confounding E4_policy_cross_eval E5_ablations; do
  papermill notebooks/$nb.ipynb artifacts/runs/final_$nb.ipynb -p FINAL True
done
```

Steps 3 to 6 must run in this order. Within a step, training must finish before its notebook runs. If a run fails, send the agent the error log and the command that produced it.
