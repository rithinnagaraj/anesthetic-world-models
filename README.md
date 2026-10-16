# vitaldb-wm — Do VitalDB world models learn pharmacology?

Code for the thesis *Do VitalDB World Models Learn Pharmacology?* All reusable logic lives in the
installable package `awm`. Scripts train models, and notebooks only load checkpoints, call `awm`,
plot results and check hypotheses.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# GPU machine: install the CUDA build of torch 2.14.1 from the PyTorch index first
pip install -e ".[dev]"
pip install --no-deps python-anesthesia-simulator==1.0.0   # PAS pins control==0.9.4, broken on numpy 2
pytest -m "not gpu"
```

If HTTPS fails with `CERTIFICATE_VERIFY_FAILED` behind a TLS-inspecting proxy, use pip's
`--use-feature=truststore`. `preprocess.py` injects `truststore` automatically for the VitalDB API.

## Run order

| Step | Command | Produces |
| --- | --- | --- |
| 1. Data | `python scripts/preprocess.py --config configs/data.yaml --workers 8` | `data/processed/` + `qc_report.md` |
| 1b. Reward | `python scripts/calibrate_reward.py --write` | lambda_p, lambda_r in `configs/reward.yaml` (before E4) |
| 2. Main models | `bash scripts/train_all.sh --group main` | 25 checkpoints |
| 3. E1, E2 | `papermill notebooks/E1_predictive_benchmark.ipynb artifacts/runs/E1.ipynb` (then E2) | `artifacts/results/E1`, `E2` |
| 4. Phase models, E3 | `bash scripts/train_all.sh --group phase`; E3 notebook | `results/E3` |
| 5. Policies, E4 | `bash scripts/train_all.sh --group policies`; E4 notebook | `results/E4` |
| 6. Ablations, E5 | `bash scripts/train_all.sh --group ablations`; E5 notebook | `results/E5` |
| 7. E6 (optional) | not implemented until E6 is confirmed in scope (M10) | |
| 8. Final | every notebook with `-p FINAL True`, once, from a clean checkout | test-split numbers |

`python scripts/status.py [--group main]` shows which checkpoints exist and which are missing.
`train_all.sh --dry-run` prints the commands without running them.

**Smoke tests (CPU, < 15 min each):**
`papermill notebooks/E1_predictive_benchmark.ipynb out.ipynb -p QUICK True -p DEVICE cpu`.
QUICK mode uses `configs/models/*_quick.yaml` (the `quick:` section of each config), 20 cases and 1
seed. It may train tiny models itself and writes to `artifacts/results/E{n}_quick/`.

## Layout

```
configs/      data.yaml, models/ (+ phase/, ablations/), reward.yaml, policy.yaml, probes.yaml, criteria.yaml
scripts/      preprocess.py, train_world_model.py, train_policy.py, train_all.sh, status.py,
              calibrate_reward.py, check_pump_ce.py, generate_semisynth.py (E6 placeholder)
src/awm/      data, pkpd, base, models, train, registry, reward, policy, baselines, evaluation, probes,
              stats, confounding, hypotheses, plotting, utils, pas_env (E6 placeholder)
notebooks/    E1 ... E6 (first cell tagged `parameters`)
tests/        synthetic VitalDB-shaped cases; no network or GPU needed for `-m "not gpu"`
```

## Conventions

* **Steps.** Step `k` is a 10 s bin. `obs[k]` is the bin median and `act[k]` the drug delivered in
  the bin. `observe` filters steps `0..t` and `imagine(state, act[t+1..t+H])` predicts
  `obs[t+1..t+H]`.
* **Units.** World models take and return physical units: BIS, MAP in mmHg, HR in bpm, propofol in
  mg/kg/h and remifentanil in µg/kg/min. Policies act in scaled units in [0, 1] (rate divided by the
  training 99.5th percentile).
* **Random numbers.** Every random draw in a rollout uses an explicit `torch.Generator`, so
  `imagine(..., seed=s)` is reproducible and supports common random numbers.
* **Locked test split.** Only `data.load_split("test", final=True)` returns test data.
* **Pump concentrations.** Pump `_CE`/`_CP` tracks are reachable only through
  `data.load_pump_ce()`, and only `scripts/check_pump_ce.py` uses them.
* **Checkpoints.** `artifacts/checkpoints/{name}/{config_hash}/seed{n}/`. The data version is folded
  into the hash.
