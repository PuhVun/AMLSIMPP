# Protocol v2 - confirmatory evaluation of graph-pattern features (frozen 2026-12-20, before seeds 3-9 exist)

Status of evidence before this protocol: seeds 0-2 were used for development. Their test partitions were read in the v1 experiment (2x2 GNN comparison); the pattern-feature pilot used VALIDATION ONLY. Nothing from seeds 3-9 has been generated or read. All claims in the paper about the pattern-feature method must come from seeds 3-9 test partitions.

## 1. Data
- Candidate B generator, configuration identical to seeds 0-2 except `random_seed`/`simulation_name`/output paths (seeds 3,4,5,6,7,8,9). No simulator parameter is changed.
- Same pipeline (`pipeline/build_B.py`: 55 base features, weekly cutoffs from step 30, horizons 7/14/30 days, chronological 60/20/20 with horizon-aware purging) and the same new features (`pipeline/graph_features.py`: 53 pattern features).
- A seed is accepted only if `audit_B.py` and `audit_G.py` pass on it. A seed may be regenerated only for a generator crash, never because of results.
- Seeds are analysed one by one and never pooled. Means over seeds are descriptive only.

## 2. Models (frozen)
All are XGBoost (hist), 400 trees max, early stopping 30 rounds on validation PR-AUC, subsample 0.8, colsample 0.8, grid depth{3,6} x lr{0.05,0.2} x scale_pos_weight{1,10}, choice by validation PR-AUC, random_state = seed. Test data are scored once with the chosen model.
- M0 base: 55 base features (log1p on amount-like columns, as in v1).
- M1 +G (PRIMARY METHOD): M0 + all 53 pattern features (108 columns).
- M2 +G, untyped: M1 with `is_org` removed and, for every feature pair `*_homeI_*` / `*_homeO_*`, the two columns summed into one. Tests whether node-type information adds value on top of M1.
- M3 +G, lagged: M1 + the 53 pattern features at the previous and the second-previous weekly cutoff (NaN when absent). Tests whether time history adds value on top of M1. Lags use earlier cutoffs only.
- M4 comparator (secondary, run only if compute budget allows, decision recorded before looking at any test result): temporal homogeneous GNN `Ot` from v1 with its v1 settings, 14d, seeds 3-9. If not run, the paper says so.
- v1 comparators for reference: tabular LR and XGB base (M0 is the same as v1 XGB).

## 3. Hypotheses and decision rules
Metric: test PR-AUC (sklearn definition, tie-aware). Difference = PR-AUC(A) - PR-AUC(B) per seed. Uncertainty: paired account-cluster bootstrap, 1000 draws, tie-aware weighted AP, 95% percentile CI per seed.
- C1 (PRIMARY, one test): M1 > M0 at 14 days. Supported iff difference > 0 in at least 6 of 7 seeds AND the per-seed CI excludes 0 in at least 4 of 7 seeds.
- Secondary families, each judged with the stricter rule (difference > 0 in 7 of 7 seeds AND CI excludes 0 in at least 5 of 7 seeds), no further correction:
  - C2: M1 > M0 at 7 and at 30 days.
  - C3: M3 > M1 (time adds value) at 7, 14, 30 days.
  - C4: M1 > M2 (types add value) at 7, 14, 30 days.
  - C5: M1 > M4 at 14 days (only if M4 is run).
- A comparison that does not meet its rule is reported as "not supported", whatever the point estimates.
- Also reported for every model, seed and horizon: absolute PR-AUC, test base rate, lift (PR-AUC / base rate), recall within the top 1% of scored test rows, and the number of distinct positive test accounts. Relative gains are always shown next to absolute values.
- Feature-group ablation (burst/relay/cycles/neighbour added alone) is repeated on seeds 3-9 as descriptive evidence; no decision rule.

## 4. Controls
- Label-permutation control for M1 (labels shuffled within the training partition; PR-AUC must be near base rate).
- Future-scramble invariance and brute-force recompute audits as in `audit_B.py` / `audit_G.py`.
- No test information is used for any choice. The confirmatory script writes each result file once and refuses to overwrite it.

## 5. Reporting rules
- Report every variant, seed and horizon that was run, including negative results. Report the v1 null result for heterogeneity and temporal GNNs.
- Claims allowed: measured gains on simulated AMLSim-style data, with absolute values and intervals. Claims not allowed: real-world effectiveness, a novel architecture, "first", or success probabilities.
- Threats to state: planted patterns equal the features' target (fan-in/out/cycles); about 100 distinct positive accounts per test partition (effective sample); features detect patterns already in progress; single simulator and one parameter setting; seeds 0-2 influenced the choice of features.
- Deviations after this freeze are logged in section 6 with date and reason.

## 6. Deviation log
1. 2026-12-20, after seeds 3-9 were generated and about 140 of 189 model fits had run: `models/run_confirm.py` gained an `NJOBS` environment variable (XGBoost threads; default 1 = as frozen) and a `CONFIRM_PFX` variable, purely for speed because the lagged model M3 exceeded the 3-minute tool limit. Verified before use: M0 and M1 for seed 3 at 7 days gave bit-identical validation and test PR-AUC with 4 threads (0.0605/0.0310 and 0.1407/0.1005). No modelling choice changed. The check outputs are in `results/superseded/chk_*`. The runner hash in `PROTOCOL_V2_FREEZE_HASHES.txt` is for the earlier version.
2. 2026-12-20, same session: `run_confirm.py` now loads the `.npz` arrays into memory once (`dict(np.load(...))`); before, the lag-feature code re-read the compressed file for every cutoff. Speed only. Verified: M2 and M3 for seed 3 at 7 days gave identical validation and test PR-AUC to the earlier run (M3 took 50 s instead of about 150 s).
3. 2026-12-20: M4 / C5 (temporal GNN on seeds 3-9) was not run. The paper therefore makes no comparison to GNNs on the confirmatory seeds.
