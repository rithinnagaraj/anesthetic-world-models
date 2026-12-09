# Final run on the test split (E1–E6), and how it compares with validation

*Run: 15–17 Nov 2026 on one g2-standard-16 VM (16 vCPU, one L4 GPU). Every notebook was run once with
`FINAL=True`, which uses the locked test split (346 real cases; 500 probe states; the matching
semi-synthetic test cases). Sources: `artifacts/runs/E{1..6}_final.ipynb` and
`artifacts/results/E{1..6}_final/`. All six notebooks printed `split=test` and contain no error cells.
Same code, models and rules as the validation runs; nothing was retrained for this run. Numbers below are copied from the
notebooks' printed outputs. E1's error values and the E6 phase-2 differences were also recomputed
independently from the saved data files and match.*

## 1. Verdicts: every pre-registered verdict is the same on the test split

| Experiment | Hypothesis | Validation | Test |
| --- | --- | --- | --- |
| E1 | H2 accuracy: hybrid within 10 % of the best black box | NOT SUPPORTED (+12.4 %) | NOT SUPPORTED (+13.3 %) |
| E2 | H1: black boxes go the wrong way ≥ 2× as often as the hybrid | NOT SUPPORTED | NOT SUPPORTED |
| E2 | H2 probes: hybrid as sign-correct as the pharmacology reference | SUPPORTED | SUPPORTED |
| E3 | H1b: wrong directions concentrated after incision / for remifentanil | NOT SUPPORTED (4 models) | NOT SUPPORTED (4 models) |
| E4 | H3: black-box policies exploit their models ≥ 1.5× more than the hybrid's | NOT SUPPORTED (reversed) | NOT SUPPORTED (reversed) |
| E5 | Final H1a: accuracy and wrong directions are unrelated | SUPPORTED (ρ = −0.055) | SUPPORTED (ρ = −0.101) |
| E5 | Blocking doses from the network explains the protection | NOT SUPPORTED | NOT SUPPORTED |
| E6 | Hidden confounding causes the too-small drug effects | SUPPORTED (2 of 3) | SUPPORTED (2 of 3) |
| E6 phase 2 | Confounded models give worse dosing of the true patient | — (test only) | **SUPPORTED (3 of 3)** — see `E6_phase2.md` |

## 2. Key numbers, validation vs test

### E1 — ordinary forecasting (5-min BIS error, mean of 5 seeds; lower is better)

| Model | Validation | Test [95 % CI] |
| --- | --- | --- |
| RSSM ensemble | 6.944 | **7.073** [6.859, 7.294] |
| RSSM | 7.070 | 7.246 |
| GRU | 7.095 | 7.269 |
| Transformer | 7.167 | 7.467 |
| Hybrid | 7.804 | 8.011 [7.788, 8.247] |
| PK/PD reference | 9.784 | 9.991 |

All models are about 0.1–0.3 units worse on the test patients, and the order is unchanged except that
RSSM and GRU swap places (7.246 vs 7.269; their intervals overlap). The test split has 346 cases from
344 patients and 10,570 forecast points.

### E2 — dose-change probes on real data

| Model | Wrong-direction rate, validation | Test [95 % CI] | Effect size vs pharmacology, validation | Test |
| --- | --- | --- | --- | --- |
| GRU | 3.51 % | 3.48 % [2.80, 4.19] | 0.118 | 0.124 |
| Transformer | 0.057 % | 0.03 % | 0.186 | 0.189 |
| RSSM | 0.011 % | 0 % | 0.207 | 0.209 |
| RSSM ensemble | 0.011 % | 0.02 % | 0.172 | 0.175 |
| Hybrid | 0 % | 0 % | 0.722 | 0.717 |

Same picture: on real data the black boxes rarely go the wrong way, but their drug effects are 5–8
times smaller than the pharmacology says; the hybrid keeps about 0.72. (E5's real-data table summarises the same probes slightly differently and shows 0.726 / 0.721.)

### E3 — where the wrong directions happen (GRU, the only model with enough of them)

Test: after incision minus before −2.61 [−5.12, −0.77] percentage points; remifentanil minus propofol
+4.76 [3.45, 6.16]. Validation: −3.49 [−5.87, −1.26] and +4.16 [3.08, 5.32]. The remifentanil part of
H1b holds for the GRU on both splits, but the incision part goes the opposite way, so the verdict is
"not supported" on both.

### E4 — policies judged by other models (exploitation gap, median)

Black-box policies 0.157 vs hybrid 1.450 on test (validation 0.135 vs 1.449); best uncertainty-penalised
(MOPO) setting 0.341 on both. Same reversed result.

### E5 — see `E5.md` §10. Residual sees dose a2 / b 0.744 / 1.030 (validation 0.768 / 1.048); no PK
0.430 / 0.689 (validation 0.462 / 0.686).

### E6 — learned effect size ÷ true size, by arm (a1 visible confounding, a2 hidden, b control)

| Model | a1 val / test | a2 val / test | b val / test | b − a2 on test [95 % CI] | Outcome (test) |
| --- | --- | --- | --- | --- | --- |
| GRU | 0.251 / 0.251 | 0.290 / 0.282 | 0.998 / 0.992 | +0.711 [0.663, 0.755] | confounding causes it |
| RSSM | 0.836 / 0.838 | 0.400 / 0.359 | 0.937 / 0.937 | +0.579 [0.519, 0.638] | confounding causes it |
| Transformer | 0.485 / 0.502 | 0.548 / 0.525 | 0.786 / 0.804 | +0.279 [0.248, 0.315] | accurate in both (a2 just above 0.5) |
| Hybrid | 0.975 / 0.991 | 0.952 / 0.960 | 1.100 / 1.085 | +0.125 [0.098, 0.149] | accurate in both |
| PK/PD reference | 1.009 / 1.003 | 1.011 / 1.021 | 1.021 / 1.036 | +0.014 [−0.016, 0.043] | accurate in both |

The transformer again sits just above the 0.5 line in a2 (0.525), so it again does not count; the
verdict is 2 of 3 on both splits.

## 3. What the test run adds

- **Nothing changed in substance.** All verdicts and almost all numbers are within a few hundredths of
  the validation values. The results were not a lucky draw of validation patients.
- **New on the test split:** E6 phase 2 (confounding hurts real dosing, 3 of 3 black boxes, and
  surprisingly the hybrid too) and the E5 two-part check (the network cancels the pharmacology for
  remifentanil: −0.971 vs +0.971 on test).

## 4. Plan deviations in this run

1. E6 phase 2 world model = best validation seed among 0–2 (rule frozen 15 Nov), not seed 0.
2. Imagined heart rate is marked missing for semi-synthetic world models (their data have no HR).
3. The phase-2 judge scores dose penalties on one common (real-data) scale.
4. The two E5 variants were added to phase 2 as secondary families.
5. The E5 two-part check was added as an unregistered explanatory analysis.
None of these touched the frozen E1–E6 criteria or any trained world model.

## 5. Run notes (what went wrong and how it was handled)

- Too many jobs shared the one GPU at first (about 6 processes), which made each job 4–6 times
  slower than on the old machine. E2 took 8.4 h instead of 1.3 h.
- **E1** ran out of GPU memory four times (first in the original lane, then three tries in a
  scheduler) before it was run alone with most of the GPU (16 Nov, 13:33–17:54 UTC). **E5** ran out
  once at a 7 GB limit and was rerun with 13 GB (17 Nov, 05:22–09:59 UTC). Memory limits only decide
  whether a job can run, not its results.
- 30 of the 36 phase-2 policies trained in the first pass; the 6 transformer policies (≈15 GB each)
  failed repeatedly while sharing the GPU and were finally trained one at a time.
- A watcher process on my side failed to report two failures for about 4 hours (a stuck connection).
- Total VM time for this run: about 50 hours; a large part (my estimate: 20–25 hours) was lost to the memory problems and the missed alerts above.
- Helper scripts: `scripts/final_lanes.sh`, `final_rest.sh`, `final_rest2.sh`, `final_rest4.sh`.
