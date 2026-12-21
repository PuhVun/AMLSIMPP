# Research gap and revised design (Candidate B)

Status: Candidate B datasets generated and validated (section 8). Design change approved by the author for dataset generation; model code not started.

Status labels: **[Verified]** read directly from a paper or the repo. **[Assumption]** my judgement. **[Untested]** not yet run.

## 1. What the two papers establish

**Johannessen & Jullum (J. Finance and Data Science 11, 2025, 100175)**
- [Verified] Heterogeneous MPNN (HMPNN) on real DNB data: 5,149,159 nodes, 10,202,950 edges.
- [Verified] Node types: individual (1,718,159), organization (204,770), external (3,226,230). Edge types: transaction and role. Nine meta-steps (Table 2). No edges between external nodes, because the bank cannot see them.
- [Verified] Labels exist only for individuals: 7,732 positives (0.45%).
- [Verified] Transaction edge features are the count and total amount over a single one-year period. The graph is static.
- [Verified] Evaluation uses an 80/20 stratified random split. The authors say this may cause some temporal leakage and argue the effect is small.
- [Verified] Results: HMPNN-ct (2 hidden layers) PR-AUC 0.1800, ROC-AUC 0.9083. XGBoost with 83 added network features: PR-AUC 0.1331, ROC-AUC 0.8692.
- [Verified] Data is not shareable. The temporal work they cite (EvolveGCN, Alarab and Prakoonwit) is on the homogeneous Elliptic bitcoin graph.

**LaundroGraph (Cardoso et al., ICAIF 2022)**
- [Verified] Bipartite customer-transaction graph built from a 6-month snapshot, tested on the following month. Self-supervised link prediction (not labelled suspiciousness). GAT best: AUC 94.83 vs LightGBM 82.58.
- [Verified] Future work: a sequential model connecting graph snapshots in time.

## 2. Research gap
- **G1** Heterogeneous AML GNNs are static. One paper collapses a year into one summary, the other uses one snapshot. Both point to time as the next step.
- **G2** Evaluation: one uses a random split, the other predicts link existence rather than future suspiciousness. Chronological, horizon-aware, purged evaluation of future account suspiciousness with PR-AUC is missing for heterogeneous GNNs.
- **G3** No reproducible benchmark. The real data is private.
- **G4** No controlled ablation separating the effect of heterogeneity from the effect of time.

[Assumption] This is a gap relative to these two papers only. It is not a literature search. Heterogeneous graph transformers with temporal encodings (HGT) and dynamic-graph fraud models exist outside AML. Claim novelty only as "AML, chronological horizon-aware evaluation, controlled heterogeneity x time ablation", and only after a proper search.

## 3. Revised research question and hypotheses
RQ: Does adding temporal modelling to a heterogeneous GNN improve forward-looking account-level AML detection, beyond what heterogeneity alone and temporal features alone provide?
- H1: heterogeneous static beats homogeneous static.
- H2: heterogeneous temporal beats heterogeneous static (the main claim).
- H3: the temporal gain differs across horizons (7/14/30 days).
Metrics follow J&J: PR-AUC primary, precision at recall 1/5/10/50%, plus ROC-AUC and false-positive rate.

## 4. Changes to confirmed decisions
| Decision | Old | New | Effect on existing work |
|---|---|---|---|
| Graph | temporal directed homogeneous | temporal directed heterogeneous (typed nodes and meta-steps) | Candidate A labels, features, cutoffs and splits stay valid as the homogeneous baseline |
| Dataset | AMLSim Candidate A | Candidate A kept as baseline data, plus new Candidate B | Candidate A untouched |
| Task, horizons, split protocol, seeds | unchanged | unchanged | none |

## 5. Why Candidate A cannot test this
[Verified, seed 0] All 12,043 accounts are type I, status A, one bank, one branch. Every transaction is TRANSFER. There is one node type and one edge type.

## 6. Candidate B specification (J&J-style on AMLSim)
- Node types: home-bank individual, home-bank organization, external (accounts at other banks). Edge meta-steps follow endpoint types, as in J&J, with no random edge types.
- Observability rule: external-to-external edges are removed. External nodes get minimal features. Labels exist only for home-bank accounts.
- Heterogeneity comes from native AMLSim settings only: `bank_id` and `business_type` in `accounts.csv`, and the `bank_id` column in `alertPatterns.csv` (empty means a cross-bank typology). Keep the Candidate A temporal scheduler and the same three seeds.
- Behaviour coupling: organization and individual groups use different normal transaction models and balances, so type carries real behavioural signal without being derived from labels.
- Do NOT use: `prior_sar_count` (true for 730 accounts vs 702 SAR accounts in seed 0), or the individuals/organizations bulkload files.
- No role edges. AMLSim has no ownership data, and inventing them would be fabrication.

[Verified in the repo]
- `scripts/convert_logs.py` assigns the individuals/organizations bulkload split with a 50/50 coin flip, unrelated to behaviour.
- Edge transaction types are drawn at random in `transaction_graph_generator.py` (`random.choice(self.tx_types)`), so they carry no signal.
- `target/amlsim-1.0.0.jar` (Dec 15) is older than the modified Java sources (Dec 16); the compiled classes folder is empty. The simulator must be recompiled before any new generation.

## 7. Validation required before use
1. Reproduce Candidate A seed 0 byte-for-byte (SHA-256 of the four files used before) with the exact toolchain used.
2. Generate Candidate B, then re-run: integrity and temporal-window checks, label support per seed/horizon/partition, leakage audit (types must not predict SAR by construction), and a typed-graph snapshot builder.
3. Report configured vs realized typologies again.

## 8. Candidate B generation results — [Verified, run in the sandbox]

**Toolchain gate.** The simulator was recompiled from the current (uncommitted) sources with JDK 17 (`-source 8`), run with Python 3.11.18, networkx 1.11, numpy 1.26.4 (the same versions as the Mac run). Before generating B, Candidate A seed 0 was regenerated and SHA-256 matched your original byte-for-byte for `tx_log.csv`, `transactions.csv`, `alert_transactions.csv`, `sar_accounts.csv`. Candidate A files were not modified (hashes re-checked after copying B into the repo).

**What was generated** (`outputs/research_candidate_B/seed_{0,1,2}/`, configs and parameters in `tmp/research_candidate_B/`):
- 12,043 accounts: 5,443 home individuals, 800 home organizations, 5,800 external (two other banks). 200 configured typology groups (about 66% inside the home bank, 34% cross-bank), same temporal schedule shape as Candidate A (early/middle/late/future-observation).
- ~199k transactions per seed, all `TRANSFER`, daily timestamps (midnight UTC), steps 0 to 719.
- 197-199 of 200 groups realized transactions (Candidate A realized 97-100 of 100).
- No alert group straddles a scheduling period; no integrity failures (duplicate ids, self-loops, unknown accounts, intraday timestamps).

**Deviations from Candidate A, and why**
1. Typology groups doubled (100 to 200). About 40% of SAR transactions are external-to-external and invisible to the home bank, so doubling keeps home-visible labels near Candidate A's level (657-729 home SAR accounts per seed vs 702-756).
2. Organizations get a heavier-tailed degree through one seeded, sum-preserving reassignment of degree pairs (`scripts/run_graph_gen_B.py`). Mean degree in seed 0: organizations 60.6, individuals 35.2, external 27.2. This is an assumption motivated by J&J's degree histograms, not an AMLSim feature.
3. The Candidate A scheduler is unchanged.

**Leakage and fairness checks**
- SAR rate by node type is similar (seed 0: individuals 10.9%, organizations 13.8%), so node type does not decide labels on its own. Tabular baselines must receive node type and bank features too.
- `prior_sar_count` is true for exactly the accounts that are members of alert groups (1,472 in seed 0), which is label information. Never use it.
- The individuals/organizations bulkload files are a 50/50 coin flip. Do not use them.
- External-to-external edges must be dropped when building graphs. Labels exist only for home accounts.

**Reproducibility.** Seed 0 of B was regenerated and the four label/transaction files plus all structural account columns matched. Only Faker's synthetic first names and genders differ between runs (unseeded; unused).

**Label support** (home accounts only, same weekly cutoffs and purged splits as Candidate A): test positives per seed are 116-170 at 7 days, 199-284 at 14 days, 358-504 at 30 days. Full table: `candidate_B_validation.md`, `candidate_B_label_support.csv`.

## 9. Still to do
1. Build the Candidate B feature, label and split pipeline (features for external nodes limited as in J&J; typed graph snapshots per cutoff; leakage audit). Reuse the Candidate A split logic.
2. Models: XGBoost with the same features plus node type; homogeneous static; heterogeneous static; homogeneous temporal; heterogeneous temporal.
3. Run a proper literature search before making novelty claims.
