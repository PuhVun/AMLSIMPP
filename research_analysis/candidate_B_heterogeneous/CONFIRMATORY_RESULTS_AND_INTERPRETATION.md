# Confirmatory results: graph-pattern features + XGBoost (protocol v2, seeds 3-9, test partitions)

Data: 7 fresh simulator seeds generated after the protocol was frozen; all audits pass (`audit_B_log_seeds3to9.txt`, `audit_G_log_seed3..9.txt`). Each seed analysed separately; means are descriptive. Full tables: `results/CONFIRM_RESULTS.md`, `CONFIRM_decisions.csv`.

## Pre-registered decisions
| Comparison | Horizon | Seeds positive | Seeds with CI > 0 | Mean PR-AUC (new vs old) | Decision |
|---|---|---|---|---|---|
| C1 PRIMARY: M1 (+53 pattern features) > M0 (55 base) | 14d | 7/7 | 7/7 | 0.081 vs 0.028 | SUPPORTED |
| C2: M1 > M0 | 7d | 7/7 | 5/7 | 0.090 vs 0.027 | SUPPORTED |
| C2: M1 > M0 | 30d | 7/7 | 6/7 | 0.039 vs 0.012 | SUPPORTED |
| C3: lagged history (M3) > M1 | 7d / 14d / 30d | 5 / 5 / 4 | 2 / 0 / 1 | 0.101 vs 0.090 / 0.082 vs 0.081 / 0.041 vs 0.039 | not supported |
| C4: typed (M1) > untyped (M2) | 7d / 14d / 30d | 1 / 3 / 4 | 0 / 2 / 0 | untyped is higher at 7d (0.107 vs 0.090) | not supported |
| C5: M1 > temporal GNN | 14d | - | - | - | NOT RUN |

## Absolute performance (test, mean over 7 seeds; base rate = share of positive account-cutoff rows)
| Horizon | Base rate | M0 PR-AUC | M1 PR-AUC | M1 lift | M1 recall in top 1% | M0 recall in top 1% |
|---|---|---|---|---|---|---|
| 7d | 0.12% | 0.027 | 0.090 | 76x | 22.3% | 13.8% |
| 14d | 0.21% | 0.028 | 0.081 | 39x | 14.8% | 10.0% |
| 30d | 0.40% | 0.012 | 0.039 | 10x | 7.7% | 4.2% |
Label-permutation control for M1: PR-AUC 0.0014 / 0.0023 / 0.0055 (lift 1.1 / 1.1 / 1.4), i.e. near chance as required.

Per seed at 14d (primary):

|   seed |   M0 base |   M1 +G |   diff |   ci_lo |   ci_hi |
|-------:|----------:|--------:|-------:|--------:|--------:|
|      3 |    0.0204 |  0.0957 | 0.0754 |  0.0361 |  0.1119 |
|      4 |    0.0206 |  0.0438 | 0.0232 |  0.0044 |  0.046  |
|      5 |    0.0252 |  0.0698 | 0.0446 |  0.0194 |  0.0709 |
|      6 |    0.0286 |  0.1297 | 0.101  |  0.0675 |  0.1316 |
|      7 |    0.0221 |  0.0655 | 0.0434 |  0.0166 |  0.0706 |
|      8 |    0.0205 |  0.0458 | 0.0253 |  0.006  |  0.0536 |
|      9 |    0.0613 |  0.1153 | 0.054  |  0.0223 |  0.086  |

## Feature groups (descriptive, vs base alone, difference in PR-AUC)
The burst/pass-through group and the neighbour group carry the gain (positive in 7/7 seeds at every horizon for burst; neighbour 7/7 at 7d and 14d, 5/7 at 30d). Relay (home to external to home) and short-cycle features add nothing reliable (relay positive in 2-3 of 7 seeds; cycles 4-5 of 7, differences near zero).

## What the paper can and cannot say
Can say: on simulated AMLSim-style data with partial observability, adding explicit fan-in/fan-out, counterparty-overlap and neighbour-activity features to XGBoost raised test PR-AUC 2-3x in all 7 fresh seeds at all three horizons (primary test passed 7/7 seeds, CIs excluding 0 in all 7); account-type information and lagged feature history added no reliable value on top of the pattern features (C3, C4 not supported); a tabular model with explicit graph features is a strong baseline that graph neural networks should be compared against.
Cannot say: that this is a new method or the first; that it beats graph neural networks (C5 not run on these seeds; v1 GNNs were evaluated on seeds 0-2 only); that results transfer to real banks (the simulator plants exactly these patterns); anything about success probability.
Limits to state: about 120 distinct positive accounts per test partition; absolute PR-AUC stays low (0.04-0.09), so most flagged items are false positives; detection means patterns already in progress; heterogeneity and temporal GNN null results from v1 remain; seeds 0-2 influenced which features were built; two speed-only changes to the runner are in the deviation log.
