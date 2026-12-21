# Candidate B results and what they can / cannot support (2026-12-19)
All numbers: test partition, thresholds/hyper-parameters chosen on validation only, 3 seeds reported separately. Full tables: `results/RESULTS_SUMMARY.md`, `results/all_results.csv`, `results/hypothesis_tests.csv`. 78 runs re-verified (bootstrap re-run 2026-12-20 after a tie-handling fix, see protocol deviation 8; conclusions unchanged): PR-AUC recomputed from saved scores matches stored value (0 mismatches).

## Verified findings
1. **Signal is weak but real.** Base rate of positives 0.09-0.43%. Best models reach PR-AUC ~0.02-0.06 (roughly 10-25x base rate at 7/14d); at 30d almost everything is within noise of base rate x2.
2. **Pre-registered hypotheses: none supported after Holm correction.**
   - H1 (hetero static > homo static): *opposite sign* in 9/9 seed-horizon cells; Hs < Os (e.g. 14d: 0.020 vs 0.032 mean).
   - H2 (hetero temporal > hetero static, primary): positive in 7/9 cells, CI excludes 0 in 1-2 of 3 seeds; at 30d raw rule met (p*=0.013) but fails Holm (threshold 0.0083). Not supported.
   - H3 (homo temporal > homo static): 14d positive in all 3 seeds (+0.003, +0.006, +0.019) but CIs include 0; 30d negative.
   - H4 (interaction): not supported.
   - H5 (exploratory): best GNN > XGBoost at 7d and 14d in all 3 seeds, but the CI excludes 0 in at most 1 seed per horizon.
3. **Graph topology carries information the models use:** degree-preserving edge shuffle drops PR-AUC to ~base rate for every GNN (e.g. Ht 14d: 0.0139/0.0555/0.0288 -> 0.0027/0.0046/0.0020), below the no-edge MLP-like control. Wrong graphs hurt more than no graph.
4. **Temporal order contributes modestly:** shuffling snapshot order lowers Ot (0.028/0.050/0.044 -> 0.023/0.044/0.023) and Ht (0.014/0.056/0.029 -> 0.011/0.040/0.011) in all 6 cells, but effect sizes are within seed-to-seed spread.
5. **Label-permutation sanity (XGBoost):** see `res_XGB_*.json` key `c3_permuted_label_test_pr_auc` (should be near base rate).

## Interpretation (assumptions, not verified)
- A null/negative H1 is what one would expect if node *type* is not label-relevant in the simulator. Candidate B's suspicious-account rates differ little by type (seed 0: 10.9% individuals, 13.8% organizations, 13.0% external) and typology placement ignores type except via hub degree and the bank_id flag. The experiment therefore tests "does heterogeneous machinery help when types are only weakly informative" - not "does heterogeneity help AML". Hs has 2.7x the parameters of Os with ~100 positive accounts per partition, so overfitting is a plausible but untested explanation.
- Temporal models gain at most modestly; because they also receive lagged feature vectors (deviation 3), gains cannot be attributed to graph dynamics.

## Claims the paper may and may not make
MAY: controlled factorial comparison on a reproducible partially-observed synthetic benchmark; topology matters (shuffle control); heterogeneous typing did not help here; temporal modelling gave small, statistically unreliable gains; tabular baseline competitive at some horizons.
MAY NOT: "temporal heterogeneous GNN improves AML" (not supported); anything about real banks; novelty of the architecture (Audit-HCL etc. exist); that heterogeneity is useless in general (types were weakly informative by construction).

## Decision for you (changes the research question)
Keep Candidate B as is and publish an honest negative/null-result study, or generate Candidate C where laundering behaviour differs by account type (e.g. organisation-specific typologies). The second creates the effect by design, so it can only be presented as a sensitivity/"when does heterogeneity pay off" study with the mechanism disclosed, never as evidence for real-world benefit.
