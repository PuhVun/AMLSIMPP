# Temporal graph feasibility

The selected homogeneous directed graph is feasible:

- Nodes: all **1,446** account IDs from `accounts.csv`.
- Transaction events: **121,457** directed edges with originator, beneficiary, amount, type, and timestamp.
- Unique directed edges after collapsing repeated events: **6,984**.
- Repeated directed pairs are retained as separate temporal events in the source table; do not collapse them for event-based learning.
- Self-loop events: **0**.
- Isolated accounts: **92**.
- Weakly connected components: **98**; largest component: **1,344** nodes.
- Directed edge density after collapsing repeated events: **0.00334**.
- Mean in-degree: **4.83**; mean out-degree: **4.83**.

The timestamps are ISO UTC values with one-day event granularity. This supports chronological train/validation/test splits and temporal snapshots, but does not support reliable ordering of transactions sharing a day. Account nodes are the only node type required by the selected graph definition; customer and party bulk-load files should not be introduced as heterogeneous nodes unless the research design changes.

Recommended event representation: one directed event per row, retaining `tran_id`, `orig_acct`, `bene_acct`, `tran_timestamp`, `base_amt`, and `tx_type`. Derive historical degrees and rolling aggregates using only events at or before each cutoff.
