# Pre-registered evaluation protocol — written BEFORE any test-set result exists

Frozen on 2026-12-19. Anything changed after test results are seen must be listed in a "Deviations" section of the paper.

## 0. Literature check (done 2026-12-19; limited web search, not a systematic review)
- Heterogeneous + temporal GNNs for fraud/AML already exist: Audit-HCL (Sci. Rep. 2026; GRU over heterogeneous snapshots, tested on the IBM AML synthetic benchmark), THG-OAFN (PLOS ONE), DyHGN (Rao et al., eBay), BitHGN (SSRN, Bitcoin, heterogeneous with time-step encoding). **Architecture novelty cannot be claimed.**
- Evidence that graph structure helps is contested: a strict-inductive re-evaluation on Elliptic (arXiv 2604.19514) finds Random Forest on raw features beats all GNNs tested, attributes a 39.5-point F1 gap to leakage, and finds randomly wired graphs outperform the real graph. Johannessen & Jullum (2025) used a random split.
- **Defensible contribution:** a controlled 2x2 factorial study (heterogeneity x temporal modelling) with matched information and capacity, strong tabular baselines, strict chronological purged forward-looking evaluation, falsification controls, on a reproducible partially-observed typed synthetic benchmark. Positive OR null results are reportable.
- Claims we may NOT make: "first", "state of the art", real-world effectiveness, causal statements about why a model works beyond what the controls show.

## 1. Hypotheses (directional, tested at each horizon separately)
- H1 (heterogeneity, static): Hetero-static > Homo-static in test PR-AUC.
- H2 (time, within heterogeneous) — PRIMARY: Hetero-temporal > Hetero-static.
- H3 (time, homogeneous): Homo-temporal > Homo-static.
- H4 (interaction): the temporal gain differs between heterogeneous and homogeneous models.
- H5 (value over tabular): best graph model > strong tabular baseline (XGBoost with the same information plus typed neighbourhood summaries).

## 2. Data and task (fixed)
Candidate B, seeds 0,1,2 analysed separately. Prediction unit (home-bank account, weekly cutoff t, horizon H in {7,14,30}); label = account is originator/beneficiary of an `is_sar` transaction in (t, t+H]. Cutoffs, 60/20/20 chronological split and purging exactly as Candidate A (`create_temporal_splits.py`). External accounts are never predicted. External-to-external edges are removed. Excluded inputs: `prior_sar_count`, alert ids, is_sar, bulkload files, account id as a feature, Faker personal fields.

## 3. Models (all see only transactions with step <= t)
- T1 Logistic regression; T2 XGBoost. Inputs: the 32 Candidate A features + node type + typed-neighbourhood summaries (counts and amounts per meta-step, in/out, over all history and the last 7/14/30 days). This is the "strong tabular" baseline (information parity with the GNNs).
- Os Homogeneous static GNN: type-agnostic, 2 layers, separate weights for in-edges and out-edges, cumulative graph at t.
- Hs Heterogeneous static GNN: same, but per-node-type input projections and per-meta-step weights.
- Ot / Ht Temporal versions: the last K=8 weekly snapshot graphs (edges in (t-7k, t-7(k-1)]), same GNN per snapshot, GRU over the K per-node embeddings, then concatenated with the static model's final representation. By construction Ot and Ht contain Os and Hs, so a gain cannot come from extra information, only from sequence modelling.
- Capacity: parameter counts reported; hidden size chosen from the same grid for all neural models; no model gets more tuning budget.

## 4. Training and selection (validation only)
Adam; max 30 epochs; early stopping on validation PR-AUC (patience 5); grid shared by all neural models: hidden {32,64} x lr {1e-3,3e-3} x positive-class weight {1,10}; XGBoost grid of equal size. Selection by validation PR-AUC. Decision threshold = the F1-optimal threshold on validation. **Test is evaluated once per (model, seed, horizon) after selection.**

## 5. Metrics
Primary: PR-AUC (average precision). Secondary: precision/recall/F1 and false-positive rate at the validation threshold, precision at recall 5% and 10% (1% and 50% reported but unstable), ROC-AUC. Per seed first, then mean and SD over seeds. Uncertainty: paired bootstrap resampling test ACCOUNTS (clusters across cutoffs), 1,000 draws (amended 2026-12-19 before any model result: positives are ~100 distinct accounts per partition).

## 6. Decision rule
A hypothesis is "supported at horizon H" only if the paired difference in PR-AUC is positive in all 3 seeds AND the bootstrap 95% CI excludes zero in at least 2 of 3 seeds. Primary test H2 uses Holm correction over the 3 horizons. Otherwise: "not supported". Null and negative results are reported as findings.

## 7. Falsification controls (run for every seed/horizon)
- C1 degree-preserving edge shuffle for GNNs (as in arXiv 2604.19514): if a shuffled graph does as well, the topology is not what helps.
- C2 snapshot-order shuffle for Ot/Ht: if shuffled order does as well, temporal ORDER is not what helps.
- C3 label-permutation sanity check: PR-AUC must fall to about the base rate.
- C4 no-edge GNN (features only) to separate message passing from features.

## 8. Leakage safeguards
Features and graphs use steps <= t only; train/validation/test windows purged as in Candidate A; preprocessing statistics fit on train only; automated audit (`audit_B.py`) recomputes labels and features independently; no hyperparameter or threshold chosen on test.

## 9. Known threats to validity (to be stated in the paper)
1. Synthetic data: conclusions are about this simulator, not real banks.
2. Simulator mechanisms: SAR main accounts are chosen among high-degree hub accounts (verified in transaction_graph_generator.py, degree_threshold); typologies are fixed patterns (fan-in, fan-out, cycle) with pattern-duration parameters of 5-20 steps (min_period/max_period in alertPatterns.csv; exact semantics not independently verified). Static features may already capture these. Organization degree heavier tail is my assumption; typology count doubled; ~40% of SAR transactions are invisible to the home bank by design.
3. Only 3 seeds, so low power; CIs reflect cutoff sampling, not population variation.
4. Weekly cutoffs create correlated repeated examples of the same accounts.
5. Daily timestamps only: no intraday ordering claims.
6. Hyperparameter grid is small by design; larger searches could change rankings.

## 10. Deviations from this protocol (logged 2026-12-19; none were chosen after looking at hypothesis-test results)
1. **Framework:** JAX/optax instead of PyTorch (PyTorch wheel host blocked in the workspace). Own message-passing layers (mean aggregation); no PyG.
2. **Compute-driven budget cut, identical for all four GNNs:** one "epoch" = 20 randomly drawn training cutoffs; max 12 epochs; patience 3; grid = hidden {32,64} x pos-weight {1,10} at lr 3e-3 (protocol had 8 configs incl. lr 1e-3, 30 epochs, patience 5). Grid search at horizon 14 only; the selected config is reused for horizons 7 and 30 and for all controls. XGBoost/LR got their own full small grids at every horizon (so tabular baselines are tuned per horizon, GNNs are not; this favours the baselines).
3. **K = 8 weekly snapshots** as planned; snapshot node features are the as-of feature vectors at c-7k, so temporal models see a 8-week *feature trajectory* in addition to snapshot edges. No tabular model with lagged features was run (control T3 was NOT done); a temporal gain could therefore come from lagged features rather than graph dynamics.
4. **Seed 0 14d Os/Hs/Ot/Ht** were trained with an earlier version of the training script (data passed by closure, no rematerialisation). Math identical; Hs reproduced bit-for-bit on rerun. Not re-run end to end.
5. **H5 operationalisation:** "best graph model" = GNN with highest validation PR-AUC per seed/horizon, compared with XGBoost. Defined when the analysis script was written, after 14d GNN test numbers had been printed (the script was tested on them), so H5 is exploratory.
6. **Decision rule operationalisation:** p* = 2nd-smallest one-sided bootstrap p over seeds; Holm over the 3 horizons at one-sided alpha 0.025.
7. Control C3 (permuted labels) was run for XGBoost only. Control C2 shuffles order for Ot/Ht in train and test; C1/C4 reuse the 14d config.
8. **Bootstrap tie bug (found and fixed 2026-12-20):** the first version of the weighted-AP used in the bootstrap ignored tied scores (tree models give heavy ties). It was replaced by a tie-aware version that matches sklearn exactly. The hypothesis tests were re-run: conclusions unchanged (no hypothesis supported after Holm); point estimates shifted by <=0.0004 and one cell of H5 (7d) now has all three seeds positive. Old outputs kept in `results/superseded/*_tie_bug.*`.
