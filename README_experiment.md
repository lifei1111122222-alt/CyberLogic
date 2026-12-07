# CyberLogic Experiment Workspace

This directory contains the canonical, leakage-controlled experiments for the
IBD-OWM manuscript. The current release uses the strengthened A17 temporal
backbone and keeps one unversioned result group per formal experiment. The
PowerWash Simulator study is the primary scene; OULAD is an independently
fitted online-learning scene used for within-dataset transport tests.

## Environment

Run commands from `D:\MyJupyter\Works\CyberLogic` with:

```powershell
D:\miniconda\envs\myenv\python.exe -m pip install -r requirements.txt
```

Primary data stores:

- `data/interim/powerwash.duckdb`
- `data/interim/oulad.duckdb`

Public source archives and provenance notes are under `data/raw/`.
The unified data identity and protocol fingerprints are recorded in
`data/interim/data_version.json`; all formal runners use the two databases named
there.

## Canonical Pipeline

The formal scripts are:

```powershell
D:\miniconda\envs\myenv\python.exe scripts\audit_data_splits.py
D:\miniconda\envs\myenv\python.exe scripts\run_strengthened_suite.py
D:\miniconda\envs\myenv\python.exe scripts\run_goal_validation.py
D:\miniconda\envs\myenv\python.exe scripts\run_belief_validation.py
D:\miniconda\envs\myenv\python.exe scripts\run_governance_validation.py --model-seeds 10
D:\miniconda\envs\myenv\python.exe scripts\run_cross_dataset_validation.py --raw-directory data/raw/oulad_source
D:\miniconda\envs\myenv\python.exe scripts\run_external_baselines.py --device cuda
D:\miniconda\envs\myenv\python.exe scripts\run_deployment_benchmark.py
```

`run_ibd_ablation.py`, `run_unified_protocol.py`, and
`run_architecture_study.py` are shared model/protocol modules imported by the
formal runners. They are not separate result releases. Each completed run
publishes its canonical unversioned files under `results/`; staging directories
are removed after publication.

## Locked Public-Data PowerWash Rerun

- Cohort: 32,000 rows and 1,898 players. The original manuscript's
  1,920-player cohort has a separate historical identity.
- Split rows: 21,955 train / 4,846 validation / 5,199 test.
- Split players: 1,328 train / 285 validation / 285 test.
- Action labels: `continue`, `pause`, `quit`, `switch_task`.
- Sequence length: eight current-or-past rows; no future inference inputs.
- Backbone: frozen A17 residual-TCN-biGRU with an OOF HGB residual prior.
- Trainable parameters: 660,377 for every controlled configuration.
- Training budget: 80-epoch cap; final evaluation uses ten paired seeds.
- Observable-input, target, and split hashes: `data/interim/data_version.json`.

Train, validation, and test players are disjoint. Preprocessing and auxiliary
target scaling are fitted on training players only. The latest psychological
score is predicted only from the strictly later report in the same dimension;
future scores, actions, events, and survey timing are excluded from inputs.

## Controlled A17 Ablation

The controlled sequence is D -> B+D -> I+B+D -> I+B+D+OWM -> Full IBD-OWM.
All stages use the same backbone, capacity, split, optimizer, epoch cap, and
evaluation seeds. The latest PowerWash action results are:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| D | 0.6601 +/- 0.0067 | 0.6524 +/- 0.0041 |
| B+D | 0.6588 +/- 0.0063 | 0.6522 +/- 0.0040 |
| I+B+D | 0.6595 +/- 0.0047 | 0.6532 +/- 0.0031 |
| I+B+D+OWM | 0.6583 +/- 0.0041 | 0.6530 +/- 0.0023 |
| Full IBD-OWM | 0.6586 +/- 0.0043 | 0.6528 +/- 0.0019 |

Full minus D is -0.00146 accuracy (95% seed/player CI -0.00687 to +0.00411)
and +0.00045 Macro-F1 (95% CI -0.00444 to +0.00547). Superiority is not
established. Seed-paired intervals favor Goal, OWM, and Governance supervision.
The Belief RMSE reduction of 0.0435 has a seed-paired interval
[-0.0204, 0.1034], which includes zero.

Other numerical summaries below describe their recorded protocols; consult
the corresponding run reports in `results/` for current rerun values.

## Goal Validation

Goal is a behavior-grounded computational intermediate variable, not a claim
about an unobserved cognitive intention. The formal validation uses anchor and
semantic proxy tests, cross-seed stability, latent CKA, downstream probes, and
indirect in-situ experience reports. The latest ten-seed summary is anchor
Macro-F1 0.4328 +/- 0.0074, anchor NMI 0.2103 +/- 0.0121, semantic macro-AUC
0.7204 +/- 0.0060, cross-seed Kappa 0.6430, and CKA 0.8528. The independent
mood-direction check is unsupported. No human Goal annotation or contemporaneous
Goal self-report is included in the evidence.

## Belief Validation

The primary endpoint is RMSE for the strictly next same-dimension report
change, evaluated with player-grouped out-of-fold prediction:

| Predictor | Change RMSE |
|---|---:|
| Persistence | 143.717 |
| Ridge state | 126.893 |
| Goal-conditioned Belief | 126.773 |
| Shuffled-Goal Belief | 126.917 |
| HGB state | 124.909 |

Goal conditioning improves the matched Ridge state model by 0.121 RMSE
(95% player-cluster CI -0.168 to -0.073; Holm-adjusted p=0.0025), and the
meaningful-change endpoint by 0.180 RMSE. HGB remains stronger for absolute
belief prediction. The defensible claim is a narrow, repeatable contribution
to an explicit Goal-conditioned linear update, not universal predictor
superiority.

## External Baselines

The external comparison uses the same player split, up to 661,161 trainable
parameters for neural models, 16 validation trials, an 80-epoch/round cap, and
ten final seeds. PyTorch implementations are used for the recurrent,
Transformer, iTransformer, and RSSM families; the iTransformer core is pinned
to the official THUML commit, and HGB is the deterministic tree baseline.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Full IBD-OWM | 0.6371 +/- 0.0038 | 0.6199 +/- 0.0030 |
| HGB | 0.6350 | 0.6160 |
| RSSM | 0.6196 +/- 0.0056 | 0.6045 +/- 0.0065 |
| Transformer | 0.6156 +/- 0.0066 | 0.6061 +/- 0.0034 |
| LSTM | 0.6118 +/- 0.0030 | 0.6002 +/- 0.0027 |
| GRU | 0.6072 +/- 0.0050 | 0.5960 +/- 0.0032 |
| iTransformer | 0.5864 +/- 0.0088 | 0.5734 +/- 0.0083 |

Full has the highest mean score and is statistically tied with HGB; it is
significantly better than the five tested neural/latent-state baselines after
Holm correction. Fixed missingness, numeric-noise, and history-removal tests
show comparable degradation patterns for Full and HGB and do not establish a
deployment-shift guarantee.

## Governance Validation

Risk is explicitly defined as `R = 0.45T + 0.35W + 0.20S`, where T is
playtime-related risk, W is wellbeing-related risk, and S is unresolved
progress/stagnation risk. Component normalization is fitted from the declared
training reference distribution. Interventions are evaluated at strengths
0, 0.25, 0.50, 0.75, and 1 using 16-step rollouts, eight Monte Carlo
replicates, five model seeds, 269 held-out players, common random numbers, and
2,000 bootstrap resamples.

At full combined strength, the model-based counterfactual composite-risk
difference is -0.0478 (95% CI -0.0567 to -0.0387) and simulated additional
playtime difference is -29.95 minutes (95% CI -33.18 to -26.52). Component
changes are T=-0.1811, W=0, and S=+0.1686, so the result is not Pareto
improving. About 51.8% of the full weight simplex and 52.7% of the balanced
simplex yield a lower simulated risk; Entropy and CRITIC weights disagree.
These are fitted-model counterfactual estimates, not causal intervention
effects or weight-robust guarantees.

## OULAD Transport

OULAD contributes 32,000 balanced weekly origins from 17,240 students with
81-dimensional scene-specific inputs and a 654,595-parameter A17 backbone.
The source-only fit uses student-disjoint splits and ten final seeds. D obtains
Accuracy 0.6187 +/- 0.0021 and Full 0.6164 +/- 0.0018; Full minus D is -0.0031
(95% CI -0.0078 to +0.0015, p=0.203). All 35 held-out course-module values
exceed their module-specific Persistence baseline, with gains from 0.0184 to
0.1752. Five strict future-presentation and unseen-group shifts use no target
labels for preprocessing, tuning, or selection; Full/D effects are primarily
parity, with Age 55+ favoring D. This establishes transport within OULAD, not
cross-application zero-shot or universal CPSS generalization.

## Deployment Benchmark

The benchmark verifies the canonical data and checkpoint fingerprints and
measures device-resident FP32 model-core inference and continual updates in
fresh workers. It uses batch sizes 1, 32, 128, and 512, 50/300 inference
warmup/measurement repetitions, and 10/100 update repetitions.

| Device | Model | B1 latency median/p95 (ms) | B512 throughput (entities/s) |
|---|---|---:|---:|
| CPU | D | 4.579 / 5.955 | 9,458.6 |
| CPU | Full | 5.018 / 6.607 | 8,878.9 |
| CUDA | D | 8.047 / 10.077 | 52,716.9 |
| CUDA | Full | 8.098 / 10.033 | 55,101.0 |

At batch 512, Full continual-update medians are 202.657 ms on CPU and
46.521 ms on CUDA. Measurements exclude feature construction, transfer,
queueing, networking, storage, replay-buffer management, and rollout.

## Canonical Result Groups

The retained formal groups are `strengthened_ablation`, `goal_validation`,
`belief_validation`, `external_baselines`, `governance_validation`,
`cross_dataset_validation`, `deployment_benchmark`, and
`data_leakage_audit`. Each group contains only the reports, metadata, raw
metrics, predictions, and source figure needed to reproduce or audit the
manuscript. Old exploratory groups, temporary QA assets, generated annotation
files, and run logs are intentionally not part of the release.

The manuscript figure publisher copies the six final experiment PDFs into the
LaTeX directory and keeps `framework.png` as the method figure. The LaTeX
directory must contain no CSV or raw experiment output.

## Interpretation Boundary

The evidence supports an explicit, modular, and auditable Goal--Belief--Decision
decomposition with separately testable auxiliary endpoints and a model-based
governance interface. It does not support direct access to human intention,
universal predictive superiority, causal intervention claims, or CPSS-wide
generalization. New scenes require their own state representation, Goal/action
proxy, belief and transition targets, risk definition, and governance policy.
