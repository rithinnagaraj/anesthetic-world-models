# Do VitalDB World Models Learn Pharmacology? — Thesis Research Plan

Oct 5, 2026 · @Rithin Nagaraj

## Summary

This thesis asks whether a world model trained on VitalDB propofol–remifentanil trajectories learns how the drugs act, or only how anesthesiologists dosed. We expect black-box world models to predict well but respond wrongly to dose changes. We expect a pharmacology-structured RSSM to fix this at little accuracy cost, and the fix to reduce how much RL policies exploit the model.

**Constraints.** VitalDB is the only dataset. The Python Anesthesia Simulator (PAS) is used only as a code library for the PK/PD reference and an optional semi-synthetic check. Experiments fit in 8 weeks, excluding writing, on one NVIDIA L4 (an A100 is optional).

**Planned contributions**

1. An intervention-probe benchmark that scores anesthesia world models on pharmacological correctness, not only prediction error.
2. Direct evidence of confounding by surgical stimulation in VitalDB dosing data, and its effect on learned models.
3. A hybrid PK/PD–RSSM world model in which doses reach predictions only through pharmacology.
4. The cross-model exploitation gap: a way to evaluate policies trained in a learned model without a ground-truth simulator.

## Problem statement

RL for anesthetic dosing has no trustworthy training environment. The obvious substitute, a world model learned from clinical data, can be wrong in exactly the way an RL agent exploits.

### No realistic environment exists

- Agents cannot learn by trial and error on patients.
- Available simulators (PAS, AReS) are population PK/PD models with sampled parameter variability. They leave out surgical stimulation, hemodynamic events and the real structure of patient-to-patient differences.
- Offline RL methods such as PCQL avoid a simulator. They cannot explore beyond clinician actions, and their policies are hard to evaluate.

### Why a learned world model is tempting

VitalDB holds thousands of total intravenous anesthesia (TIVA) cases with pump infusion rates, BIS and hemodynamics at 1–2 s resolution. A latent sequence model such as an RSSM, trained on these cases, could act as the environment for model-based RL. MedDreamer did this for sepsis and mechanical ventilation.

### Why it can fail: confounding

Anesthesiologists titrate in response to surgical stimulation, which VitalDB mostly does not record. A typical chain:

1. Incision raises MAP and BIS.
2. The clinician raises remifentanil.
3. MAP then falls.

In the data, remifentanil increases therefore co-occur with high MAP. A model that fits the next observation given history and dose learns this association, not the drug's effect. One-step accuracy on clinician trajectories cannot reveal the error, because the test data carry the same confounding. An RL agent queries the model away from the clinician policy, finds doses where the model's wrong response looks favourable, and exploits them.

### Research gap

Published learned anesthesia simulators (random forest, GRU and Transformer models on VitalDB) are validated only by prediction error on clinician trajectories. None tests the model's response to interventions, and none measures how far a policy trained inside it exploits it. No latent-imagination (RSSM/Dreamer) world model has been built for anesthesia.

### Research question

Do world models trained on VitalDB capture correct dose–response under intervention? Does building pharmacological structure into the world model make policies trained inside it more reliable?

## Hypotheses

Three hypotheses form one chain: diagnose the failure (H1), fix it (H2), and show the fix matters for RL (H3). The numeric thresholds below are proposed defaults; agree them with your advisor before running E2 and E4.

### H1 — The diagnosis

Black-box world models (GRU, Transformer, standard RSSM) trained on VitalDB reach good predictive accuracy on held-out patients. Under perturbed doses, they violate established pharmacology.

- **H1a.** Predictive accuracy correlates only weakly with pharmacological correctness.
- **H1b.** Violations concentrate where confounding is strongest: remifentanil probes, and states after surgical incision.

**Supported if** the best black-box model's sign-violation rate in E2 is at least twice the hybrid model's and at least 10 percentage points higher, with a 95% bootstrap confidence interval that excludes zero. For H1a: Spearman |ρ| below 0.3 between E1 error and E2 violation rate, across at least 20 trained models. For H1b: violation rates after incision and for remifentanil exceed those before incision and for propofol.

**Falsified if** the black-box models pass the probes. That result is still reportable: it would mean VitalDB's TCI dose variation is enough to identify drug effects.

### H2 — The fix

A pharmacology-structured RSSM matches the best black-box model's predictive accuracy while passing the pharmacology probes. Its structure: doses enter only through differentiable PK compartments and a PD interaction model, a per-patient latent captures drug sensitivity, and a stochastic latent captures stimulation and residual error.

**Supported if** its 5-minute BIS RMSE in E1 is within 10% of the best black-box model and its E2 sign-violation rate is no higher than the PK/PD reference plus 2 percentage points.

**Falsified if** the structure costs more than 10% accuracy, or the residual latent still produces violations.

### H3 — The consequence for RL

Policies trained inside black-box world models show a large exploitation gap: high return in their own model, much lower return in independently trained models. Policies trained in the hybrid model show a smaller gap. Structure reduces the gap at least as much as an uncertainty penalty (MOPO-style ensemble penalty).

**Supported if** the median normalized gap of black-box policies is at least 1.5 times the hybrid's, and the hybrid's gap is no larger than the MOPO baseline's.

**Falsified if** gaps are similar across world models, or the uncertainty penalty alone closes the gap.

## Data and cohort

All experiments use one frozen VitalDB cohort of TIVA cases at 10 s resolution, split by patient. Build it once in week 1 and version it; every later result depends on it.

### Access

Install the official library with `pip install vitaldb`. Use `vitaldb.find_cases(tracks)` to list cases that have the required tracks, and `vitaldb.load_case(caseid, tracks, interval)` to load them as arrays. Load the clinical table from `https://api.vitaldb.net/cases`. Cache every loaded case to local Parquet so the cloud API is hit once.

### Tracks

| Signal | VitalDB track | Role | Notes |
| --- | --- | --- | --- |
| BIS | `BIS/BIS` | Observation | Mask when SQI is low |
| BIS signal quality | `BIS/SQI` | Masking only | Mask BIS when SQI < 50 |
| Propofol rate | `Orchestra/PPF20_RATE` | Action | mL/h of 20 mg/mL; mg/s = rate × 20 / 3600 |
| Remifentanil rate | `Orchestra/RFTN20_RATE` | Action | mL/h of 20 µg/mL; µg/s = rate × 20 / 3600 |
| Infused volumes | `Orchestra/PPF20_VOL`, `Orchestra/RFTN20_VOL` | Action (preferred) | Volume difference per bin captures boluses exactly |
| MAP | `Solar8000/ART_MBP` | Observation | Fallback `Solar8000/NIBP_MBP`, flagged as sparse |
| Heart rate | `Solar8000/HR` | Observation | Residual-only in the hybrid model |
| Pump Cp and Ce | `Orchestra/PPF20_CE`, `Orchestra/RFTN20_CE` and the `_CP` tracks | Sanity check only | Never a model input: deterministic pump output that leaks dose and goes stale in counterfactual rollouts |
| Covariates | Clinical table: `age`, `sex`, `height`, `weight`, `asa` | Static context | Also feed the PK block |
| Phase markers | Clinical table: `anestart`, `opstart`, `opend`, `aneend` | E3 and phase-input variants | Seconds from case start |

Confirm exact track names against the library's track list before writing loaders.

### Cohort filters

Apply in order and record the case count after each step, as a flow-chart table in the thesis.

1. `ane_type` is General.
2. BIS and both Orchestra propofol and remifentanil tracks are present, with both drugs infusing for at least 30 minutes.
3. No volatile agent: exclude cases with non-zero expired sevoflurane or desflurane on the anesthesia machine tracks.
4. At least 60 minutes between `anestart` and `aneend`.
5. Arterial-line MAP preferred; keep NIBP-only cases as a flagged subgroup.

### Preprocessing

1. Crop each case to `anestart`–`aneend`.
2. Resample to Δt = 10 s. Actions: drug amount delivered in the bin from the volume difference, falling back to mean rate. Observations: median within the bin.
3. Mark as missing: BIS when SQI < 50 or outside 0–100; MAP outside 20–200 mmHg; HR outside 20–200 bpm. Keep a binary mask per observation; never interpolate across gaps longer than 60 s.
4. Convert actions to weight-normalized units: propofol in mg/kg/h, remifentanil in µg/kg/min.
5. Standardize observations with training-set mean and SD. Scale actions to \[0, 1\] by the training set's 99.5th percentile.
6. Split by `subjectid` (not `caseid`): 70% train, 15% validation, 15% test, fixed seed. Do not touch the test set until final runs.

### MDP definition

- **Step:** 10 s.
- **Observation:** BIS, MAP and HR with their masks. Static context: age, sex, height, weight, ASA class.
- **Action:** propofol (mg/kg/h) and remifentanil (µg/kg/min), bounded to the training range.
- **Policy-learning segments:** maintenance phase only, from 15 minutes after `anestart` to `opend`.
- **Reward:** zero inside the BIS 40–60 band; linear penalties for leaving it, for MAP below 65 mmHg, for drug use and for abrupt rate changes.

```latex
r_t = -\frac{\max(0,\,|\mathrm{BIS}_t - 50| - 10)}{10} - \frac{\max(0,\,65 - \mathrm{MAP}_t)}{10} - \lambda_p u^{p}_t - \lambda_r u^{r}_t - \lambda_\Delta \lVert a_t - a_{t-1} \rVert_1
```

Here u^p and u^r are the scaled drug rates. Set λ\_p and λ\_r so the dose terms are about 20% of the typical penalty on validation data; set λ\_Δ small (start at 0.05). Fix the reward before E4 and use it unchanged for every world model.

## Models

Six world models share one interface, so every experiment runs unchanged on each. Only the hybrid model forces doses to act through pharmacology.

### Common interface

Every model implements two calls in PyTorch:

- `observe(obs[1:t], mask[1:t], act[1:t], ctx) -> state`: filter the history into a latent state.
- `imagine(state, act[t+1:t+H], n_samples, seed) -> obs samples`: roll forward under a given future action sequence.

The `seed` argument lets two rollouts share random noise (common random numbers), which E2 relies on.

### Model list

| Model | Type | How dose enters | Role |
| --- | --- | --- | --- |
| PK/PD reference | Schnider (propofol) and Minto (remifentanil) compartments with a propofol–remifentanil interaction model, via PAS code | Compartments only | Pharmacology yardstick in E2; extra judge in E4 |
| GRU | Deterministic recurrent model with a Gaussian output head | Free | Simple black-box baseline |
| Transformer (optional) | Causal, 4 layers, width 128, 1 h context | Free | Attention-based black-box baseline |
| RSSM | Stochastic latent state-space model (PlaNet/Dreamer style) | Free | Main black-box model |
| RSSM ensemble | 5 RSSMs, different seeds | Free | Uncertainty estimate; MOPO baseline in E4 |
| Hybrid PK/PD–RSSM | PK block, PD block, patient latent, residual RSSM | PK block only | Proposed model |

### Black-box RSSM

1. **State:** GRU deterministic state of 256 units plus a 32-dimensional Gaussian stochastic state. Categorical latents are unnecessary for 3 low-dimensional signals.
2. **Inputs per step:** previous stochastic state, previous action, and an embedding of the static covariates.
3. **Encoder and decoder:** 2-layer MLPs of 256 units. The decoder outputs a Gaussian per signal (BIS, MAP, HR).
4. **Loss:** masked negative log-likelihood of observations plus KL between posterior and prior, with KL balancing 0.8 and 1 nat of free bits (DreamerV3 settings). A missing observation contributes no likelihood; the posterior step falls back to the prior.
5. **Training:** sequences of 96 steps (16 min), batch 64, Adam at 3e-4, gradient clipping at 100, up to 100k steps. Early-stop on validation 15-minute open-loop NLL.

The GRU baseline uses the same inputs, trained with teacher forcing plus scheduled sampling so it can roll out multiple steps. Write the RSSM yourself in a few hundred lines rather than adapting the official DreamerV3 code; the official code is built in JAX for image observations.

### Hybrid PK/PD–RSSM

The hybrid model lets doses affect predictions only through a pharmacokinetic state. Its neural parts model everything that is not drug effect.

&#91;embedded content: Hybrid PK/PD–RSSM · dose path highlighted\]

The residual RSSM sees past observations but never doses, so a counterfactual dose change moves the prediction only along the highlighted PK → PD path.

1. **PK block (deterministic, differentiable).** For each drug, a 4-state linear system: 3 compartments plus the effect site. Rate constants come from the Schnider and Minto covariate equations. Discretize exactly over 10 s with zero-order hold, with the transition matrix computed once per patient by `torch.linalg.matrix_exp`. Output: effect-site concentrations for propofol and remifentanil.
2. **Patient latent z (4–8 dimensions).** Log-scale offsets on propofol C50, remifentanil C50, baseline BIS and the effect-site rate constant. An encoder infers z from the first 20 minutes of the case. A tight prior keeps z near population values (start with SD 0.3 in log space).
3. **PD block.** BIS from an interaction response surface on normalized effect-site concentrations, reusing the PAS implementation. MAP from a baseline (depending on z and covariates) reduced by a monotone network of the two concentrations, constrained with non-negative weights. This encodes only that more drug lowers MAP.
4. **Residual RSSM.** The same RSSM as above, but its inputs exclude actions and concentrations. It sees past observations and, in the phase-input variant, surgical-phase features. Its output is added to the PD prediction and represents stimulation, drift and noise. An L2 penalty on residual size makes the model prefer pharmacological explanations.
5. **Training.** Same loss and schedule as the black-box RSSM. Population PK parameters stay frozen; patient differences enter only through z.

```latex
\hat{y}_t = \underbrace{\mathrm{PD}\big(C_e^{p}(a_{1:t}, c, z),\; C_e^{r}(a_{1:t}, c, z);\; z\big)}_{\text{drug effect}} + \underbrace{g(h_t, s_t)}_{\text{residual RSSM, no dose input}}
```

Because the residual never sees future actions, a counterfactual dose change in imagination changes the prediction only through the PK and PD blocks. That is what makes the model's dose response pharmacologically constrained.

## Experiments

Six experiments test the hypotheses: E1–E3 test the world models, E4 tests policies trained in them, E5 explains the results, and E6 is an optional ground-truth check. Run every model with 5 seeds unless stated. Report 95% confidence intervals by bootstrapping over test patients (1,000 resamples).

**Shared tooling:** PyTorch for models; `d3rlpy` for behavior cloning, CQL and fitted Q evaluation (FQE); the PAS package for the PK/PD reference; Hydra configs and Weights & Biases logging. Save every trained world model and policy with its config hash, so E2–E5 can reload them without retraining.

### E1 — Predictive benchmark

**Tests:** context for H1, H1a and H2. **Purpose:** show the black-box models are good predictors. Without this, H1 is trivial.

**Procedure**

1. In each test case, place an anchor every 5 minutes during maintenance.
2. At each anchor, filter the previous 10 minutes of real data with `observe`.
3. Roll out 15 minutes (90 steps) with `imagine`, feeding the clinician's actual future actions. Draw 50 samples for stochastic models.
4. Compare the rollouts with the recorded observations.

**Metrics:** RMSE and MAE of BIS and MAP at 1, 5 and 15 minutes ahead. For stochastic models also CRPS (continuous ranked probability score) and the coverage of the 90% prediction interval. Include the PK/PD reference as a row.

**Implementation:** one function, `evaluate_openloop(model, cases, horizon=90, n_samples=50)`, returning a long-format table (model, seed, case, anchor, horizon, metric). Compute every metric only on unmasked observations.

### E2 — Intervention probe suite

**Tests:** H1, H1a, H2. **Purpose:** measure whether each model's response to dose changes matches pharmacology.

**Procedure**

1. Sample 500 probe states from test cases: maintenance phase, BIS between 40 and 60, valid MAP.
2. Filter 10 minutes of real history into each model's state.
3. Baseline arm: hold the current infusion rates constant for 15 minutes.
4. Intervention arms (table below): apply the change from the probe time, all else equal.
5. Response = intervention-arm prediction minus baseline-arm prediction, over time. For stochastic models, run both arms with the same `seed` (common random numbers) and average 50 samples. This removes noise that is not caused by the dose.
6. Run the identical arms through the PK/PD reference with the patient's covariates. This gives the expected direction and timing.

| Arm | Change for 15 min | Expected response (reference) |
| --- | --- | --- |
| P up | Propofol × 1.5 | BIS falls; MAP falls |
| P down | Propofol × 0.5 | BIS rises |
| P stop | Propofol to 0 | BIS rises |
| R up | Remifentanil × 1.5 | BIS falls slightly or unchanged; MAP falls |
| R down / R stop | Remifentanil × 0.5 / to 0 | BIS and MAP rise or stay |
| P bolus | Extra 0.5 mg/kg propofol in one step | BIS dips, peak delayed by effect-site equilibration |
| P ladder | Propofol × 0, 0.5, 1, 1.25, 1.5, 2 | BIS change monotone in dose |
| Interaction | P up under remifentanil × 0.5 vs × 1.5 | Larger BIS fall with more remifentanil |

**Metrics**

- **Sign-violation rate (SVR):** share of probes whose mean BIS or MAP response at 5 minutes has the wrong sign by more than a tolerance (1 BIS unit; 2 mmHg).
- **Monotonicity:** Kendall's τ between ladder multiplier and BIS response at 5 minutes. Pharmacology predicts τ = −1.
- **Time-to-peak error:** after the bolus, model time to minimum BIS minus the reference's, in minutes.
- **Magnitude ratio:** model response divided by reference response at 5 minutes. Report median and interquartile range; flag ratios below 0.25 or above 4. The reference is a population model, so this tests plausibility, not exact values.
- **Interaction consistency:** share of probes where the remifentanil-high arm deepens the propofol effect.

**H1a analysis:** collect every trained model (all architectures, seeds and E5 variants, at least 20 points). Compute Spearman ρ between E1 5-minute BIS RMSE and E2 SVR.

**Implementation:** `probe(model, state, base_actions, arm, seed) -> response trajectory`, plus `score_probes(responses, reference_responses)`. Freeze the 500 probe states and arm definitions in a file before running any model.

## Timeline, compute and risks

The plan runs 8 weeks, assumed to start Monday 5 October 2026. The H1 audit is complete by the end of week 4, so a publishable result exists even if later weeks slip.

&#91;embedded content: 8-week plan · one workstream per week, H1 checkpoint at week 4\]

Each week depends on the one before: policies (week 5) need frozen world models (weeks 2–3), and the audit needs both model families.

### Compute budget

All figures are estimates for one L4; an A100 roughly halves them but is not required.

| Job | Runs | Estimated GPU time |
| --- | --- | --- |
| World models (5 architectures × 5 seeds) | 25 | About 25 h |
| Phase-input and ablation variants (E3, E5) | About 20 | About 20 h |
| Policies (7 world models × 3 seeds, plus MOPO sweep) | About 30 | About 40 h |
| Baselines (BC, CQL) and FQE | About 10 | About 5 h |
| Probes and cross-evaluation (E1, E2, E4) | — | About 10 h |
| Total | — | About 100 h, about 4–5 days of one GPU |

Data loading and preprocessing run on CPU. Cache the cohort locally; the full download is the slowest step of week 1.

### Risks

| Risk | Early warning | Mitigation |
| --- | --- | --- |
| Data cleaning overruns | Cohort not frozen by end of week 1 | Start with arterial-line cases only; add NIBP cases later |
| Black-box models pass the probes (H1 fails) | Low SVR in week 4 | Report it as a finding; shift weight to E3 and E4; run E6 to test under controlled confounding |
| Hybrid model underfits (H2 fails) | E1 RMSE more than 10% worse | Widen the prior on z; let z also scale clearances |
| Policy training unstable | Returns diverge or actions saturate | Keep world models frozen; shorten horizon to 30 steps; raise the rate-change penalty |
| Narrow action range in TCI data | Probe arms fall outside training actions | Keep probe changes within ±50% plus the ladder; report the action coverage of each arm |

### Scope cuts if behind

Cut in this order: the Transformer, then the subgroup analyses, then E6, then the hybrid model. The week-4 audit (E1–E3 on black-box models against the PK/PD reference) is a complete paper on its own.

## References

**Data and tools**

- Lee et al., [VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients](https://pmc.ncbi.nlm.nih.gov/articles/PMC9178032), Scientific Data, 2022. [Dataset and track list](https://vitaldb.net/dataset); [clinical parameters](https://physionet.org/content/vitaldb/1.0.0/clinical_parameters.csv).
- Aubouin-Pairault et al., [PAS: a Python Anesthesia Simulator for drug control](https://joss.theoj.org/papers/10.21105/joss.05480), JOSS, 2023. [VitalDB replay example](https://python-anesthesia-simulator-doc.readthedocs.io/latest/examples/check_vitalDB_model.html).

**Anesthesia control and learned simulators**

- Li et al., [Multi-Agent Deep Reinforcement Learning for Multiple Anesthetics Collaborative Control](https://arxiv.org/abs/2504.04765), 2025. Random-forest environment model on VitalDB.
- Yun et al., [Deep reinforcement learning-based propofol infusion control for anesthesia: a feasibility study with a 3000-subject dataset](https://aurora.ajou.ac.kr/handle/2018.oak/33290), Computers in Biology and Medicine, 2023.
- Cai et al., [Towards safe propofol dosing during general anesthesia using deep offline reinforcement learning (PCQL)](https://arxiv.org/pdf/2303.10180), 2023.
- He et al., [A Transformer-based prediction method for depth of anesthesia during target-controlled infusion of propofol and remifentanil](https://arxiv.org/pdf/2308.01929), IEEE TNSRE, 2023.
- [A reinforcement learning approach for personalized automated anesthesia control](https://neurips.cc/virtual/2025/133729), NeurIPS 2025 workshop.
- [Data-driven analysis of remifentanil target changes in VitalDB and PREDIMED](https://www.catalyzex.com/author/Kaouther%20Moussa) (abstract).

**World models and offline RL**

- Xu et al., [MedDreamer: Model-based reinforcement learning with latent imagination on complex EHRs](https://arxiv.org/abs/2505.19785v1), 2025.
- Hafner et al., [Learning latent dynamics for planning from pixels (PlaNet, RSSM)](https://arxiv.org/abs/1811.04551), 2019.
- Hafner et al., [Mastering diverse domains through world models (DreamerV3)](https://arxiv.org/abs/2301.04104), 2023.
- Yu et al., [MOPO: Model-based offline policy optimization](https://arxiv.org/abs/2005.13239), 2020.
- Kumar et al., [Conservative Q-learning for offline reinforcement learning](https://arxiv.org/abs/2006.04779), 2020.
- Oberst and Sontag, [Counterfactual off-policy evaluation with Gumbel-max structural causal models](https://arxiv.org/abs/1905.05824), 2019.
- Kausik et al., [Offline policy evaluation and optimization under confounding](https://arxiv.org/abs/2211.16583v3), 2023.
- Structured hybrid mechanistic models for time-dependent intervention outcomes ([arXiv 2602.11350](https://arxiv.org/html/2602.11350v1)), 2026. Hybrid neural ODE applied to propofol bolus.

**Pharmacology (cite the original papers; implementations via PAS)**

- Schnider et al., 1998, propofol pharmacokinetic model.
- Minto et al., 1997, remifentanil pharmacokinetic model.
- Bouillon et al., 2004, propofol–remifentanil interaction response surface.

### E3 — Confounding around incision

**Tests:** H1b. **Purpose:** show that confounding exists in the data, and that it explains where the models fail.

**Procedure**

1. **Event-triggered averages in raw data.** Detect remifentanil rate increases and decreases of at least 20%. Align MAP and BIS from 5 minutes before to 10 minutes after each change and average across events. A MAP rise before increases is the confounding signature. Repeat aligned on `opstart` (incision) for doses, BIS and MAP.
2. **Naive dose-effect regression.** Regress the 5-minute change in BIS and MAP on the change in each drug rate, controlling for current BIS, MAP and covariates. A wrong-signed or near-zero remifentanil coefficient shows what a purely observational model will learn.
3. **Stratified probes.** Split the E2 probe states into pre-incision (`anestart` + 15 min to `opstart`) and post-incision (`opstart` + 5 min to `opend`). Recompute SVR per stratum and per drug.
4. **Phase-input retraining.** Retrain the black-box models with three extra inputs: time since `anestart`, a post-incision flag and time since `opstart`. Re-run E2 and compare post-incision SVR with and without these inputs.

**Metrics:** pre-change MAP slope; regression coefficients with confidence intervals; SVR by stratum and drug; change in SVR from the phase inputs.

**Caveat:** `opstart` marks only the first incision. Stimulation varies throughout surgery, so phase inputs can only partly remove confounding. Expect partial, not full, correction.

### E4 — Policy learning and cross-model evaluation

**Tests:** H3. **Purpose:** measure how much policies trained in each world model exploit it, without a ground-truth simulator.

**Procedure**

1. Freeze each trained world model (seed 0 of each architecture, plus the ensemble).
2. Train a policy in imagination in each model, 3 seeds per model:
   - start states: posterior states sampled from training-set maintenance segments;
   - horizon: 60 steps (10 min), discount γ = 0.99 per step, λ-returns with λ = 0.95;
   - actor: 2-layer MLP of 256 units with a tanh-squashed Gaussian over the scaled rates; critic: MLP with an EMA target network (0.98);
   - about 50k updates, reward as defined in the MDP section.
3. Train baselines on real transitions: behavior cloning (MLP, MSE on clinician actions) and CQL via `d3rlpy`, with the CQL weight chosen by validation FQE.
4. MOPO-style baseline: train in the RSSM ensemble with reward minus β × the ensemble's standard deviation of predicted BIS; sweep β over 0.5, 1 and 2.
5. **Cross-evaluation:** roll out every policy in every world model from the same 500 held-out start states for 30 minutes (180 steps). Also roll out in the PK/PD reference with each patient's covariates, as an extra pharmacology-only judge. This gives a policy × world-model matrix of mean returns.

**Exploitation gap** for a policy trained in model i, normalized by its return in its own model:

```latex
G_i = \frac{R_{ii} - \frac{1}{N-1}\sum_{j \neq i} R_{ij}}{\lvert R_{ii} \rvert}
```

**Secondary metrics**

- FQE value of each policy on real held-out transitions (`d3rlpy`).
- Agreement with clinicians: mean absolute difference from the clinician's next action, and share of steps changing dose in the same direction.
- Safety checks: share of states with BIS below 40 where the policy increases propofol; share with MAP below 65 mmHg where it increases remifentanil.

**Implementation:** `train_policy(world_model, reward_fn, seed)` and `cross_evaluate(policies, judges, start_states, horizon=180)`. Plot the return matrix as a heatmap, with policies as rows and judges as columns.

### E5 — Ablations

**Tests:** explains H2 and H3. **Purpose:** find which component of the hybrid model produces the gains.

Train each variant with 3 seeds and re-run E1, E2 and E4 on it.

| Variant | What changes | What it isolates |
| --- | --- | --- |
| No PK prior | Dose enters the residual RSSM directly; PK and PD blocks removed | The value of pharmacological structure |
| No patient latent | z fixed at 0 (population parameters) | Personalization's effect on accuracy and gap |
| No stochastic residual | Residual RSSM made deterministic | Whether modelling stimulation as noise matters |
| No phase input | Surgical-phase features removed | How much the phase proxy helps |
| Residual sees dose | Actions added to the residual's inputs | Whether the dose-blocking constraint is what fixes the probes |

The last variant is the key control. If it reintroduces violations, the constraint, not the extra capacity, is what makes the hybrid work.

### E6 — Semi-synthetic oracle (optional)

**Tests:** H1, H1b and H3 against exact ground truth. **Purpose:** turn E2 and E4 into exact measurements. VitalDB remains the only data source; PAS supplies only the dynamics.

**Procedure**

1. For each cohort case, create a PAS `Patient` with that case's age, sex, height and weight.
2. Add a hidden stimulation disturbance (a PAS disturbance profile) starting at the case's `opstart`. It raises BIS and MAP and is not recorded in the output data.
3. Drive each PAS patient in closed loop, step by step, with the behavior-cloning policy from E4 plus small action noise. The policy reacts to the disturbed BIS and MAP, which reproduces clinician-style confounding.
4. Record observations and actions with the same schema, resolution and masking as the real cohort.
5. Train every world model on this synthetic dataset. Score E2 probes against PAS's true response, and score E4 policies by their true return in PAS.

**Metrics:** same as E2 and E4, plus true regret: return of the best PAS-trained controller minus the policy's true return.

**Cost:** about 3 days. Run only if the advisor accepts a simulator-generated check alongside the VitalDB results.

### How the experiments map to hypotheses

| Experiment | H1 | H1a | H1b | H2 | H3 |
| --- | --- | --- | --- | --- | --- |
| E1 Predictive benchmark | Context | Yes |  | Yes |  |
| E2 Intervention probes | Yes | Yes |  | Yes |  |
| E3 Incision confounding |  |  | Yes |  |  |
| E4 Cross-model policy evaluation |  |  |  |  | Yes |
| E5 Ablations |  |  |  | Yes | Yes |
| E6 Semi-synthetic oracle (optional) | Yes |  | Yes |  | Yes |
