# Pilot: graph-pattern features -> XGBoost (VALIDATION ONLY; 2026-12-20)
Test partitions of seeds 0-2 were NOT read by the pilot; seeds 3-9 do not exist yet. Hyper-parameters and early stopping use validation for both base and G variants (same 8-config grid), so optimism is symmetric.

## What was built (`pipeline/graph_features.py`, 53 features, all from observable transactions <= cutoff)
- burst/pass-through group (21): distinct in/out counterparties, amount dispersion (CV), mutual in/out counterparties, change in distinct counterparties vs previous window, log out/in amount ratio; windows 7/14/30d.
- relay group (8): home->external->home two-hop paths (time-ordered, same-day allowed), partners, round trips; windows 14/30d.
- cycles group (4): time-ordered simple cycles of 2..5 edges in the 30d window, membership counts.
- neighbour group (20): mean/max of neighbours' degree and recent activity, in and out.
Audit (`audit_G.py`, log in `audit_G_log.txt`): brute-force recompute, independent recursive cycle enumerator, neighbour check, future-scramble invariance - all PASS on 3 seeds; cycle search never hit its expansion cap.

## Validation PR-AUC, mean of 3 seeds (base = 55 existing features)
| horizon | base | +burst | +relay | +cycles | +neigh | +all (108) | all vs base (rel.) | seeds with CI>0 (all) |
|---|---|---|---|---|---|---|---|---|
| 7d | 0.055 | 0.083 | 0.058 | 0.062 | 0.081 | 0.117 | +107% | 2/3 |
| 14d | 0.037 | 0.062 | 0.036 | 0.036 | 0.047 | 0.085 | +158% | 3/3 |
| 30d | 0.021 | 0.036 | 0.019 | 0.022 | 0.030 | 0.048 | +186% | 2/3 |
Per-seed relative gains of "all" range from +53% to +392%; positive in 9/9 cells. Source: `results/pilotG_summary.csv/.md`.

## Interpretation and caveats (not verified beyond what is stated)
- The burst group drives most of the gain; relay and cycles add little. Likely reasons (untested): typology cycles have 5-10 members so 2-5 edge cycles rarely close, and cross-bank cycles are partly hidden from the home bank.
- The features detect a pattern *already under way* (an account fanning in/out now), then predict continued involvement in the next 7-30 days. That is legitimate early detection, not leakage (labels never used; scramble test passes), but it differs from anticipating activity before any pattern starts.
- The simulator's suspicious patterns are exactly fan-in/fan-out/cycles, so the size of the gain may not transfer to real data.
- These are validation numbers on seeds used during development. They are an estimate of promise, not the result. The claim must come from untouched seeds.
