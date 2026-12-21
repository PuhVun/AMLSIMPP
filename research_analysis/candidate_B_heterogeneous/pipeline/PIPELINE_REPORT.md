# Candidate B pipeline report (2026-12-19)
Verified: `audit_B_log.txt` -> ALL PASS (42 checks, 3 seeds).
- Examples: 6,243 home-bank accounts x weekly cutoffs (Candidate A grid, step 30..712/705/689). External accounts are never examples; ext->ext edges are dropped.
- Features (55): node type, typed in/out count+amount for peers {home individual, home organization, external} over windows {all,7,14,30}d, unique counterparties, max amounts, days since last in/out. Only steps <= cutoff. No `prior_sar_count`, alert ids, SAR files, bulkload files, account ids, personal fields.
- Checks passed per seed: brute-force feature recompute (60 random pairs, 3,300 values, 0 mismatches); label recompute over ALL cutoffs x accounts for 3 horizons (0 mismatches); invariance of features to scrambled future transactions; no label-window overlap across partitions; random-score PR-AUC equals base rate.
- Label support (`label_support_B_pipeline.csv`): test positives 7d 116-170, 14d 199-284, 30d 358-504 (example-level); distinct positive test accounts 86-136 per seed.
- Finding: positive accounts in test are disjoint from positive accounts in train in seeds 0,1 (11 train/val overlap in seed 2 validation). Positives are therefore *newly* suspicious accounts, and effective sample size is ~100 accounts per partition, not 120k examples -> bootstrap should resample accounts as well as cutoffs (protocol amended).
- Not done: model training. The GNN models need PyTorch (not installed; ~200MB+ download).
