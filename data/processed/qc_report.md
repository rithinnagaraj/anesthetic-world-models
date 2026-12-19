# QC report — VitalDB cohort v2

## Cohort flow

| step | n_cases | n_subjects |
| --- | --- | --- |
| all_cases | 6388 | 6090 |
| general_anesthesia | 6043 | 5783 |
| anesthesia_ge_60min | 5931 | 5679 |
| phase_markers_present | 5884 | 5639 |
| covariates_present | 5884 | 5639 |
| required_tracks_present | 3177 | 3106 |
| after_download_failed | 3177 | 3106 |
| after_recording_too_short | 3101 | 3034 |
| after_missing_signal | 3092 | 3026 |
| after_no_valid_map | 3092 | 3026 |
| after_volatile_agent | 2395 | 2354 |
| after_drug_infusion_too_short | 2362 | 2322 |
| after_bis_mostly_invalid | 2337 | 2297 |

Counts decrease monotonically: **True**

## Exclusions after download

| reason | n_cases |
| --- | --- |
| volatile_agent | 697 |
| recording_too_short | 76 |
| drug_infusion_too_short | 33 |
| bis_mostly_invalid | 25 |
| missing_signal | 9 |

## Splits

| split | n_cases | n_subjects |
| --- | --- | --- |
| test | 346 | 344 |
| train | 1640 | 1608 |
| val | 351 | 345 |

Max splits per subject: **1** (must be 1)

## MAP source

| map_source | n_cases |
| --- | --- |
| nibp | 1175 |
| art | 1162 |

## Missingness (fraction of 10 s bins)

| split | missing_bis | missing_map | missing_hr |
| --- | --- | --- | --- |
| test | 0.091 | 0.454 | 0.042 |
| train | 0.088 | 0.417 | 0.043 |
| val | 0.094 | 0.383 | 0.042 |

## Distributions (valid bins)

| signal | mean | sd | p1 | p50 | p99 |
| --- | --- | --- | --- | --- | --- |
| bis | 44.843 | 12.999 | 23.300 | 42.050 | 92.800 |
| map | 82.708 | 16.434 | 50.000 | 81.000 | 130.000 |
| hr | 71.308 | 14.802 | 46.000 | 69.000 | 112.000 |
| prop_mgkgh | 6.450 | 144.143 | 0.000 | 5.990 | 30.010 |
| remi_ugkgmin | 0.128 | 0.173 | 0.000 | 0.117 | 0.611 |

## Normalization statistics (training split only)

```json
{
  "act_scale": {
    "prop_mgkgh": 60.490247,
    "remi_ugkgmin": 1.126877
  },
  "action_percentile": 99.5,
  "cov": {
    "age": {
      "mean": 58.403659,
      "sd": 14.084916
    },
    "asa": {
      "mean": 1.84878,
      "sd": 0.666691
    },
    "height": {
      "mean": 162.415793,
      "sd": 8.858658
    },
    "weight": {
      "mean": 61.61636,
      "sd": 11.467648
    }
  },
  "n_train_cases": 1640,
  "obs": {
    "bis": {
      "mean": 44.818191,
      "sd": 13.010804
    },
    "hr": {
      "mean": 71.276498,
      "sd": 14.922444
    },
    "map": {
      "mean": 82.886556,
      "sd": 16.493431
    }
  }
}
```

## Volume- vs rate-based drug amounts (stable bins; tolerance 5%)

| drug | cases_evaluable | median_disagreement | frac_within_tol |
| --- | --- | --- | --- |
| prop | 2337 | 0.012 | 0.990 |
| remi | 2337 | 0.010 | 0.986 |

At least 95% of evaluable cases within tolerance for both drugs: **True**

Exceptions:

| caseid | prop_vol_rate_disagreement | remi_vol_rate_disagreement |
| --- | --- | --- |
| 121.000 | 0.012 | 0.055 |
| 171.000 | 0.013 | 0.055 |
| 293.000 | 0.016 | 0.051 |
| 423.000 | 0.115 | 0.144 |
| 726.000 | 0.124 | 0.090 |
| 786.000 | 0.377 | 0.495 |
| 1068.000 | 0.001 | 0.170 |
| 1078.000 | 0.057 | 0.022 |
| 1270.000 | 0.064 | 0.000 |
| 1568.000 | 0.058 | 0.001 |
| 2078.000 | 0.052 | 0.010 |
| 2414.000 | 0.010 | 0.060 |
| 2667.000 | 0.345 | 0.287 |
| 2746.000 | 0.053 | 0.012 |
| 2919.000 | 0.022 | 0.053 |
| 2974.000 | 0.094 | 0.079 |
| 3102.000 | 0.034 | 0.055 |
| 3185.000 | 0.086 | 0.046 |
| 3352.000 | 0.004 | 0.051 |
| 3425.000 | 0.077 | 0.005 |
| 3503.000 | 0.184 | 0.243 |
| 3533.000 | 0.051 | 0.019 |
| 3538.000 | 0.023 | 0.053 |
| 3569.000 | 0.116 | 0.110 |
| 4025.000 | 0.052 | 0.009 |
| 4078.000 | 0.014 | 0.052 |
| 4236.000 | 0.024 | 0.101 |
| 4259.000 | 0.324 | 0.312 |
| 4316.000 | 0.006 | 0.064 |
| 4371.000 | 0.017 | 0.065 |
| 4459.000 | 0.088 | 0.014 |
| 4477.000 | 0.029 | 0.181 |
| 4623.000 | 0.061 | 0.023 |
| 4851.000 | 0.187 | 0.199 |
| 4996.000 | 0.010 | 0.050 |
| 5337.000 | 0.052 | 0.001 |
| 5551.000 | 0.014 | 0.089 |
| 5684.000 | 0.073 | 0.083 |
| 5691.000 | 0.027 | 0.096 |
| 5750.000 | 0.028 | 0.058 |
| 5764.000 | 0.032 | 0.092 |
| 5814.000 | 0.001 | 0.073 |
| 5981.000 | 0.035 | 0.065 |
| 5988.000 | 0.111 | 0.014 |
| 6087.000 | 0.028 | 0.096 |
| 6265.000 | 0.025 | 0.087 |

Volume-counter jumps replaced by rate-based amounts: propofol 922 bins in 796 cases; remifentanil 1322 bins in 921 cases.

## Evaluation sets

E1 anchors: 22383 ({'test': 10570, 'val': 11813})

E2 probe states: 1000 ({('test', 'peri_incision'): 19, ('test', 'post_incision'): 393, ('test', 'pre_incision'): 88, ('val', 'peri_incision'): 20, ('val', 'post_incision'): 387, ('val', 'pre_incision'): 93})

## Volatile-agent track names in the VitalDB track list

Confirm `volatile_tracks` in data.yaml against this list:

`Primus/EXP_DES`, `Primus/EXP_SEVO`, `Primus/INSP_DES`, `Primus/INSP_SEVO`
