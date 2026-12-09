# E6 phase 2 — Do confounded world models lead to worse dosing of the true patient?

*Run: test split, 17 Nov 2026 (05:22–05:48 UTC), one g2-standard-16 VM (one L4 GPU). Source files:
`artifacts/results/E6_phase2_final/{e6_phase2_outcomes.csv, e6_phase2_outcomes_bhist.csv,
summary_by_family_arm.csv, summary_by_policy.csv, optimism.csv, true_returns.parquet,
imagined_returns.parquet, policies.csv}` and `artifacts/logs/e6_phase2.out`. Script:
`scripts/e6_phase2.py`. Design frozen in `configs/criteria.yaml` (`E6_phase2`) on 15 Nov 2026,
before any phase-2 policy was trained. Every number below was copied from these files. The primary
differences and the 5 % size test were also recomputed independently from `true_returns.parquet`
(same values to 3 decimals).*

## 1. Question

E6 showed that hidden confounding (arm **a2**) makes the black-box world models learn drug effects
that are too small or even backwards. Phase 2 asks the practical follow-up: **does that matter for
dosing?** We trained a dosing policy inside each world model, then let every policy dose the **true**
simulated patients (the PAS simulator that generated the data). The question is whether policies
trained in models fitted to confounded data (a2) treat the true patient worse than policies trained in
the same kind of model fitted to unconfounded data (arm **b**, the control).

We hoped that confounding would hurt real dosing, because that would show the E6 errors are not just
an academic modelling problem.

## 2. Setup

| Item | Value |
| --- | --- |
| World models | 6 families: GRU, Transformer, RSSM (the 3 "black boxes" in the verdict), hybrid, and the two E5 variants (residual sees dose, no PK). One world model per family and arm: the seed with the best validation score among seeds 0–2 (rule frozen in advance). This was seed 1 everywhere except RSSM in a2 (seed 0) |
| Policies | 3 policy seeds per world model → 6 families × 2 arms × 3 = **36 policies**. Same training settings and reward as E4 |
| Judge | The **true** PAS patient, in closed loop: the policy chooses the doses every 10 s for 30 min (180 steps) and the patient responds as the simulator dictates |
| Start points | **500** maintenance-phase moments from the test split (222 patients). Every policy starts from the same 500 moments |
| Start histories | Primary: the recorded a2 history up to the start. Robustness: the b history (same patients and moments) |
| Score ("true return") | The E4 reward (BIS and MAP in range, dose penalties), scored on the patient's real state (no measurement noise). Higher is better; 0 would be perfect |
| Reference | The recorded clinician doses from the same moments |
| Pre-registered rule | For each black-box family: b-trained minus a2-trained true return, per start averaged over the 3 policy seeds. "Confounding hurts" if the estimate is ≥ 0, its 95 % CI (resampling patients, 1,000 times) is above 0, and it is at least 5 % of the b policies' return. **Supported if this holds for at least 2 of the 3 black-box families** |
| Run time | 26 min (true rollouts 22 min, imagined rollouts 4 min), after the 36 policies were trained (about 1.5 h each for transformers) |

## 3. Results

### 3.1 Pre-registered test

> E6 phase 2 (confounded world models give worse true dosing): **SUPPORTED** | 3/3 black-box families
> worse in truth when trained on a2

| Family | True return, a2-trained | True return, b-trained | b − a2 [95 % CI] | 5 % size bar | Confounding hurts? |
| --- | --- | --- | --- | --- | --- |
| GRU | −99.87 | −49.68 | **+50.19** [41.91, 58.11] | 2.48 | yes |
| Transformer | −62.40 | −52.09 | **+10.31** [8.47, 12.41] | 2.60 | yes |
| RSSM | −66.04 | −53.04 | **+13.00** [10.79, 15.28] | 2.65 | yes |
| *Secondary (not in the verdict)* | | | | | |
| Hybrid | −88.17 | −52.68 | +35.48 [20.62, 53.99] | 2.63 | yes |
| Residual sees dose | −53.55 | −51.13 | +2.42 [1.75, 3.28] | 2.56 | no (below 5 %) |
| No PK | −60.84 | −60.77 | +0.07 [−1.53, 1.71] | 3.04 | no |
| Recorded clinician doses | −80.09 | | | | |

### 3.2 Robustness: start from the b histories

Still **SUPPORTED, 3 of 3**. b − a2: GRU +49.55 [41.23, 57.76], Transformer +11.89 [9.64, 14.48],
RSSM +14.45 [11.98, 17.06]. Hybrid +40.55 [24.74, 60.70]; residual sees dose +3.93 [2.79, 5.46]
(passes here); no PK +1.90 [−0.12, 4.26] (does not).

### 3.3 What the policies actually do (a2 histories, mean over starts and seeds)

| Family | Arm | BIS out of range (share of time) | MAP too low | Mean BIS | Propofol | Remifentanil |
| --- | --- | --- | --- | --- | --- | --- |
| GRU | a2 | **0.589** | 0.123 | 61.8 | **6.91** | 0.103 |
| GRU | b | 0.105 | 0.173 | 51.4 | 13.83 | 0.007 |
| Transformer | a2 | 0.242 | 0.163 | 55.9 | 9.82 | 0.086 |
| Transformer | b | 0.168 | 0.167 | 56.6 | 10.87 | 0.018 |
| RSSM | a2 | 0.431 | 0.161 | 59.3 | 9.52 | 0.017 |
| RSSM | b | 0.200 | 0.166 | 56.1 | 11.21 | 0.013 |
| Hybrid | a2 | 0.211 | 0.189 | 56.5 | 9.43 | **0.121** |
| Hybrid | b | 0.205 | 0.164 | 56.9 | 10.80 | 0.016 |
| Residual sees dose | a2 | 0.199 | 0.165 | 57.1 | 10.91 | 0.001 |
| Residual sees dose | b | 0.174 | 0.165 | 56.3 | 11.08 | 0.015 |
| No PK | a2 | 0.316 | 0.163 | 57.9 | 10.30 | 0.018 |
| No PK | b | 0.307 | 0.163 | 57.3 | 10.66 | 0.019 |
| Clinician | recorded | 0.324 | 0.167 | 55.0 | 8.31 | 0.172 |

Doses are in the units of the data files (propofol and remifentanil infusion rates as recorded).

### 3.4 Seeds

The three policy seeds agree closely within every family and arm. Examples of true return:
GRU a2 −86.6 / −110.4 / −102.6 vs GRU b −49.7 / −49.6 / −49.7; transformer a2 −61.6 / −64.2 / −61.4 vs
b −51.2 / −52.4 / −52.7; hybrid a2 −91.0 / −86.4 / −87.1 vs b −52.4 / −53.1 / −52.6. The widest
spread is RSSM b (−56.2 / −51.0 / −52.0).

### 3.5 How optimistic is each policy about itself?

Optimism = the return a policy expects inside its own world model minus the return it really gets
(on the same noisy observations it sees). A positive value means the model flatters its policy.

| Family | Optimism, a2 | Optimism, b | a2 − b [95 % CI] |
| --- | --- | --- | --- |
| GRU | −7.9 | −82.3 | +74.5 [63.1, 85.6] |
| Transformer | +1.0 | −14.9 | +15.9 [11.8, 19.9] |
| RSSM | −8.9 | −17.6 | +8.8 [2.0, 15.3] |
| Hybrid | +17.1 | −27.7 | +44.7 [29.1, 63.3] |
| Residual sees dose | −15.4 | −28.7 | +13.3 [8.9, 17.5] |
| No PK | +9.6 | +0.9 | +8.7 [2.8, 14.6] |

In every family the a2 model is **more** optimistic about its policy than the b model is. Most models
are actually pessimistic in absolute terms (negative values): their imagined patient is harder to
control than the true one.

## 4. What the results show

1. **Confounding hurts real dosing, for every black-box family.** Policies trained in the confounded
   models score 10–50 points worse on the true patient. The GRU is hit hardest: its a2 policy gives
   half the propofol of its b twin, and the patient's BIS is out of range 59 % of the time instead of
   11 %. This matches E6, where the GRU learned the smallest propofol effect in a2.
2. **The surprising part: the hybrid is hurt too, and badly** (+35.5). In E6 the hybrid's world model
   answered the 5-minute dose probes correctly in a2 (ratio 0.96), so we expected its policy to be safe.
   We hoped for protection but found the opposite, which is also interesting. Its BIS control is about
   the same in both arms (out of range 21 % vs 20 %); what changes is remifentanil: the a2 policy gives
   about 7.5 times more (0.121 vs 0.016). So most of its extra cost probably comes from the dose
   penalty and from blood pressure (MAP too low 18.9 % vs 16.4 %), not from BIS. This was not split
   into reward parts, so it is a reading of the table, not a measurement. **Why** the a2 hybrid model
   invites so much remifentanil is unclear: its neural network never sees doses, and its 5-minute
   remifentanil response in a2 is the right size (E5 check on the test split: 1.01). The cause must lie
   elsewhere, for example in longer horizons than the 5-minute probe or in the blood-pressure part of
   the model. This was not tested.
3. **The two E5 variants are barely affected** (+2.4 and +0.1), unlike the original hybrid. Their a2
   policies behave almost like their b policies. The no PK policies are mediocre in both arms (−60.8),
   so "not hurt" does not mean "good".
4. **Every b-trained policy beats the recorded clinician doses** in this simulator (−49.7 to −60.8 vs
   −80.1), and so do most a2-trained ones; the a2 GRU (−99.9) and the a2 hybrid (−88.2) do worse than the
   clinician.
5. **Confounding makes each model flatter its own policy more** (optimism a2 > b in all six families),
   so a model's self-assessment would hide part of the harm.

## 5. What we can infer

- In this simulated setting, hidden confounding in the training data does not only distort the learned
  drug effects (E6); it also makes the dosing policies built on those models worse for the patient.
  The pre-registered hypothesis is supported, on the test split, and holds with either start history.
- Getting the 5-minute dose response right (E6 probes) does **not** guarantee good dosing: the hybrid
  passes the probes and still yields a worse policy.
- A world model's own estimate of its policy's quality becomes more flattering under confounding.

## 6. What we cannot infer

- **Anything about real patients.** The judge is the simulator that generated the semi-synthetic data;
  its pharmacology matches the hybrid's built-in pharmacology (see E6 caveats).
- **Why the hybrid policy is hurt.** The remifentanil reading in §4 is from averages; the reward was not
  split into its parts and the hybrid's long-horizon and blood-pressure behaviour was not probed.
- **That policies differ in a clinically meaningful way.** The reward is a research construct; a
  difference of 10 points has no direct clinical translation.
- **Generality across world-model seeds.** Only one world model per family and arm (the best on
  validation) was used; the 3 seeds vary only the policy.

## 7. Notes

**Plan deviations and choices (all fixed before the run):**

- **World-model seed:** the best validation score among seeds 0–2, chosen by rule, not seed 0.
- **Heart rate in imagination:** the semi-synthetic data have no heart-rate signal, so imagined HR is
  now marked as missing for the semi-synthetic models (`policy.imagined_obs_mask`), as in the real
  data's handling of gaps. Real-data policies (E4) are unaffected.
- **One common dose scale:** dose penalties in the true judge use the real-data normalisation, so all
  policies are penalised on the same scale.
- **E5 variants added** as secondary families (not part of the verdict).

**Run notes:**

- The 6 transformer policies first failed for lack of GPU memory while other jobs shared the GPU. They
  need about 15 GB each and were rerun one at a time (16 Nov 17:58 – 17 Nov 01:09 UTC). Training
  settings were not changed.
- The first launch of the judge (17 Nov 01:12) crashed after 8 s with "too many open files" while
  sending the 36 policies to worker processes. The policies are now sent as a single byte string
  (`pas_env.true_policy_rollouts`). On 8 start points × 6 policies, the parallel and one-process results
  were identical.
