# AML temporal/heterogeneous GNN research - handoff package

Two archives, unpack both into the same folder (the AMLSim repo root, base commit in `simulator_base_commit.txt`):
1. `amlsim_research_code_and_docs.tar.gz` - code, protocols, results tables, write-ups, simulator patch, generator configs, requirements.
2. `amlsim_research_data.tar.gz` - raw simulator output for Candidate A (seeds 0-2) and Candidate B (seeds 0-9), plus saved test/validation score files so analyses can be re-run without refitting.

## What the project found (read first)
- `research_analysis/candidate_B_heterogeneous/CONFIRMATORY_RESULTS_AND_INTERPRETATION.md` - main result (seeds 3-9, pre-registered).
- `PROTOCOL_PREREGISTERED.md` (v1: heterogeneous/temporal GNN comparison on seeds 0-2, null result) and `PROTOCOL_V2_CONFIRMATORY.md` (v2: pattern features + XGBoost on seeds 3-9, includes the deviation log and `PROTOCOL_V2_FREEZE_HASHES.txt`).
- `PILOT_G_RESULTS.md` (validation-only development of the pattern features on seeds 0-2).
- Rules that still apply: never use `is_sar`, alert IDs, SAR files or `prior_sar_count` as features; seeds never pooled; do not claim real-world effectiveness; seeds 3-9 test partitions have been used once - any new method needs new seeds (10+).

## Environment
- Python 3.11 and `pip install -r requirements.txt` (numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, xgboost 3.2.0, jax/jaxlib 0.6.2, optax 0.2.9). The GNN code is JAX, not PyTorch.
- Data generation only (not needed if you use the data archive): JDK 17, Python 3.11 with networkx==1.11, numpy==1.26.4, faker, python-dateutil; see `generation/` and `candidate_B_heterogeneous/scripts/README.md`. The simulator changes are in `simulator_changes.patch` (apply to the base commit) plus `TemporalPlacementTests.java`.

## Reproduce (ALL commands must be run from the repo root, because paths are relative; B_OUT defaults to `outputs/research_candidate_B_pipeline`)
```
python research_analysis/candidate_B_heterogeneous/pipeline/build_B.py 0 1 2 3 4 5 6 7 8 9        # base features, labels, splits (~20 s)
python research_analysis/candidate_B_heterogeneous/pipeline/build_G.py 0 1 2 3 4 5 6 7 8 9        # 53 pattern features (~25 s)
python research_analysis/candidate_B_heterogeneous/pipeline/audit_B.py 3 4 5 6 7 8 9              # leakage / recompute audit
python research_analysis/candidate_B_heterogeneous/pipeline/audit_G.py 3                          # ~2 min per seed
NJOBS=4 python research_analysis/candidate_B_heterogeneous/models/run_confirm.py 3 --test         # one seed of the confirmatory run (writes results/confirm_*)
python research_analysis/candidate_B_heterogeneous/models/analyze_confirm_cell.py 3 14            # bootstrap for one seed/horizon
python research_analysis/candidate_B_heterogeneous/models/analyze_confirm.py                      # decisions table (needs all 21 cells)
```
Result files that already exist are skipped, so the saved `results/confirm_*.json` mean the commands above will not overwrite them. To recompute from scratch, move `results/confirm_*` aside first.
Expected headline numbers (14 days, mean over seeds 3-9): base 0.0284 vs +pattern features 0.0808 test PR-AUC; 7/7 seeds positive.

## Known limits and things not done
- No temporal GNN comparison on seeds 3-9 (C5 not run). The v1 GNNs use mean aggregation without edge features, so a stronger edge-aware comparator (as in Johannessen & Jullum 2025) is the next planned step.
- About 120 distinct positive accounts per test partition; absolute PR-AUC is low (0.04-0.09).
- Two speed-only runner changes are in the deviation log of `PROTOCOL_V2_CONFIRMATORY.md`.
