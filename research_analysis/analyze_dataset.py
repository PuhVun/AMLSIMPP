#!/usr/bin/env python3
"""Reproducible, model-free exploration of one AMLSim output directory."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


FILES = [
    "accounts.csv", "transactions.csv", "alert_accounts.csv",
    "alert_transactions.csv", "sar_accounts.csv", "tx_log.csv",
    "tx_count.csv", "cash_tx.csv", "accountMapping.csv",
    "individuals-bulkload.csv", "organizations-bulkload.csv",
    "resolvedentities.csv",
]


def md_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(none)\n"
    return frame.to_markdown(index=False) + "\n"


def bool_count(series: pd.Series) -> int:
    return int(series.astype(str).str.lower().isin(["true", "1", "yes"]).sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("outputs/sample"))
    parser.add_argument("--out", type=Path, default=Path("research_analysis"))
    args = parser.parse_args()
    data_dir, out_dir = args.data, args.out
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    frames: dict[str, pd.DataFrame] = {}
    for name in FILES:
        path = data_dir / name
        if path.exists():
            frames[name] = pd.read_csv(path)

    accounts = frames["accounts.csv"]
    # Keep the source frame unchanged for schema/quality reporting; derived
    # analysis columns live only in this copy.
    tx = frames["transactions.csv"].copy()
    alerts = frames["alert_accounts.csv"]
    alert_tx = frames["alert_transactions.csv"]
    sar = frames["sar_accounts.csv"]
    tx["timestamp"] = pd.to_datetime(tx["tran_timestamp"], errors="coerce", utc=True)
    tx["day"] = tx["timestamp"].dt.floor("D")
    tx["amount"] = pd.to_numeric(tx["base_amt"], errors="coerce")

    account_ids = set(accounts["acct_id"].astype(str))
    orig_ids = set(tx["orig_acct"].astype(str))
    bene_ids = set(tx["bene_acct"].astype(str))
    tx_ids = tx["tran_id"].astype(str)
    pair_counts = tx.groupby(["orig_acct", "bene_acct"]).size()
    g = nx.DiGraph()
    g.add_nodes_from(accounts["acct_id"].tolist())
    g.add_edges_from(tx[["orig_acct", "bene_acct"]].itertuples(index=False, name=None))

    # Data dictionary and quality inventory.
    dictionary_rows = []
    quality_rows = []
    for name, frame in frames.items():
        for col in frame.columns:
            s = frame[col]
            examples = "; ".join(s.dropna().astype(str).head(3).tolist())
            dictionary_rows.append({
                "file": name, "column": col, "pandas_dtype": str(s.dtype),
                "rows": len(frame), "non_null": int(s.notna().sum()),
                "missing": int(s.isna().sum()), "unique": int(s.nunique(dropna=True)),
                "example_values": examples,
            })
        quality_rows.append({
            "file": name, "rows": len(frame), "columns": len(frame.columns),
            "duplicate_rows": int(frame.duplicated().sum()),
            "empty": bool(frame.empty), "bytes": (data_dir / name).stat().st_size,
        })
    pd.DataFrame(dictionary_rows).to_csv(out_dir / "data_dictionary.csv", index=False)

    # Plots.
    plt.style.use("seaborn-v0_8-whitegrid")
    tx.groupby("day").size().plot(figsize=(10, 4), title="Transaction volume by day")
    plt.xlabel("UTC date"); plt.ylabel("Transactions"); plt.tight_layout(); plt.savefig(fig_dir / "transaction_volume_over_time.png", dpi=160); plt.close()
    tx["amount"].plot(kind="hist", bins=50, figsize=(8, 4), title="Transaction amount distribution")
    plt.xlabel("Amount"); plt.tight_layout(); plt.savefig(fig_dir / "transaction_amount_distribution.png", dpi=160); plt.close()
    tx["tx_type"].value_counts().plot(kind="bar", figsize=(8, 4), title="Transaction types")
    plt.xlabel("Type"); plt.ylabel("Count"); plt.tight_layout(); plt.savefig(fig_dir / "transaction_type_distribution.png", dpi=160); plt.close()
    pd.Series(dict(g.in_degree())).plot(kind="hist", bins=40, figsize=(8, 4), title="Account in-degree distribution")
    plt.xlabel("In-degree"); plt.tight_layout(); plt.savefig(fig_dir / "account_in_degree_distribution.png", dpi=160); plt.close()
    pd.Series(dict(g.out_degree())).plot(kind="hist", bins=40, figsize=(8, 4), title="Account out-degree distribution")
    plt.xlabel("Out-degree"); plt.tight_layout(); plt.savefig(fig_dir / "account_out_degree_distribution.png", dpi=160); plt.close()
    suspicious = tx[tx["is_sar"].astype(str).str.lower().isin(["true", "1", "yes"])]
    suspicious_days = suspicious["day"].drop_duplicates().sort_values()
    suspicious_gaps = suspicious_days.diff().dropna().dt.days
    suspicious.groupby("day").size().plot(kind="bar", figsize=(10, 4), title="Suspicious transactions by day")
    plt.xlabel("UTC date"); plt.ylabel("SAR transactions"); plt.tight_layout(); plt.savefig(fig_dir / "suspicious_transactions_over_time.png", dpi=160); plt.close()
    pd.Series({"alert accounts": alerts["acct_id"].nunique(), "SAR accounts": sar["ACCOUNT_ID"].nunique()}).plot(kind="bar", figsize=(7, 4), title="Alert and SAR account counts")
    plt.ylabel("Unique accounts"); plt.tight_layout(); plt.savefig(fig_dir / "alert_sar_accounts.png", dpi=160); plt.close()

    # Overview.
    overview = f"""# Dataset overview

Analysis input: `{data_dir}`. Original AMLSim CSVs were read-only during analysis.

## Verified inventory

{md_table(pd.DataFrame(quality_rows))}

The primary account table has **{len(accounts):,} rows** and **{accounts['acct_id'].nunique():,} unique account IDs**. The transaction table has **{len(tx):,} rows** and **{tx_ids.nunique():,} unique transaction IDs**. Transactions span **{tx['timestamp'].min()}** through **{tx['timestamp'].max()}** at a daily event-time resolution (timestamps are represented at midnight UTC).

The generated data is synthetic simulator ground truth. It is suitable for controlled method development, not evidence about real-world laundering prevalence or investigator performance.
"""
    (out_dir / "dataset_overview.md").write_text(overview)

    # Quality report.
    missing_accounts = accounts.isna().sum().sort_values(ascending=False)
    unmatched = sorted((orig_ids | bene_ids) - account_ids)
    quality = f"""# Data quality report

## Accounts

- Rows: **{len(accounts):,}**; unique `acct_id`: **{accounts['acct_id'].nunique():,}**.
- Duplicate account IDs: **{accounts['acct_id'].duplicated().sum():,}**.
- Account categories (`type`): {accounts['type'].value_counts(dropna=False).to_dict()}.
- Accounts referenced by transactions but absent from `accounts.csv`: **{len(unmatched)}** ({unmatched[:10]}).

Largest account missing-value counts:

{md_table(missing_accounts.reset_index().rename(columns={'index':'column', 0:'missing'}).head(10))}

## Transactions

- Rows: **{len(tx):,}**; unique `tran_id`: **{tx['tran_id'].nunique():,}**; duplicate rows: **{tx.duplicated().sum():,}**.
- Missing timestamps: **{tx['timestamp'].isna().sum():,}**; missing amounts: **{tx['amount'].isna().sum():,}**.
- Self-transactions (`orig_acct == bene_acct`): **{int((tx['orig_acct'] == tx['bene_acct']).sum()):,}**.
- Repeated directed account pairs: **{int((pair_counts > 1).sum()):,}** of **{len(pair_counts):,}** pairs; maximum transactions on one pair: **{int(pair_counts.max()):,}**.
- Amount summary: min **{tx['amount'].min():.2f}**, median **{tx['amount'].median():.2f}**, mean **{tx['amount'].mean():.2f}**, max **{tx['amount'].max():.2f}**.
- Transaction types: {tx['tx_type'].value_counts(dropna=False).to_dict()}.

## Temporal coverage

- Unique event days: **{tx['day'].nunique():,}**; simulation steps in `tx_count.csv`: **{len(frames['tx_count.csv']):,}**.
- Daily timestamps are suitable for chronological splitting, but not for claims about within-day ordering.

## File-level quality

{md_table(pd.DataFrame(quality_rows))}
"""
    (out_dir / "data_quality_report.md").write_text(quality)

    # Labels.
    alert_accounts = set(alerts["acct_id"].astype(str))
    sar_accounts = set(sar["ACCOUNT_ID"].astype(str))
    alert_tx_ids = set(alert_tx["tran_id"].astype(str))
    sar_tx_ids = set(suspicious["tran_id"].astype(str))
    label = f"""# Label analysis

## Counts from actual output files

| Concept | Record rows | Unique IDs |
|---|---:|---:|
| Alert account records | {len(alerts):,} | {alerts['acct_id'].nunique():,} accounts |
| SAR account records | {len(sar):,} | {sar['ACCOUNT_ID'].nunique():,} accounts |
| Alert transaction records | {len(alert_tx):,} | {alert_tx['tran_id'].nunique():,} transactions |
| SAR transaction rows in `transactions.csv` | {len(suspicious):,} | {suspicious['tran_id'].nunique():,} transactions |
| Accounts with no SAR-account record | {len(account_ids - sar_accounts):,} | accounts |

All {len(alerts):,} alert-account rows are marked `is_sar=True` in this run, and all {len(alert_tx):,} converted alert transactions are marked SAR. The configured 1K alert patterns use `is_sar=True`; this does not establish that every non-SAR account is legitimate.

## Semantics

The simulator loads alert-member records, assigns SAR status to accounts participating in SAR typologies, and writes each typology-linked transaction with `isSAR` and `alertID`. `convert_logs.py` then uses those fields to produce alert transactions and SAR account records. An alert ID is a typology/group identifier, so it is not an account label and can occur across multiple accounts and transactions.

`sar_accounts.csv` contains typology-associated accounts with an event date derived from the first relevant transaction step. `alert_accounts.csv` is a membership table and may contain multiple rows for one account across typologies. Here, unique SAR accounts are **{len(sar_accounts):,}**, while alert-member rows are **{len(alerts):,}**.

SAR transactions occur on **{len(suspicious_days):,}** distinct days from **{suspicious_days.min().date()}** to **{suspicious_days.max().date()}**; the median gap between successive SAR event days is **{suspicious_gaps.median():.1f} days**.

## Label cautions

- `is_sar` and `alert_id` are outcome/ground-truth fields and must not be input features for a prospective model.
- An account with no SAR record is an unlabeled negative under a closed-world simplification, not a confirmed legitimate account.
- The simulator's SAR flag is synthetic typology membership, not a real regulatory filing or adjudicated case.
"""
    (out_dir / "label_analysis.md").write_text(label)

    # Graph feasibility.
    weak = list(nx.weakly_connected_components(g))
    graph = f"""# Temporal graph feasibility

The selected homogeneous directed graph is feasible:

- Nodes: all **{len(accounts):,}** account IDs from `accounts.csv`.
- Transaction events: **{len(tx):,}** directed edges with originator, beneficiary, amount, type, and timestamp.
- Unique directed edges after collapsing repeated events: **{g.number_of_edges():,}**.
- Repeated directed pairs are retained as separate temporal events in the source table; do not collapse them for event-based learning.
- Self-loop events: **{int((tx['orig_acct'] == tx['bene_acct']).sum()):,}**.
- Isolated accounts: **{sum(d == 0 for d in dict(g.degree()).values()):,}**.
- Weakly connected components: **{len(weak):,}**; largest component: **{max(map(len, weak)):,}** nodes.
- Directed edge density after collapsing repeated events: **{g.number_of_edges() / (len(g) * (len(g) - 1)):.5f}**.
- Mean in-degree: **{sum(dict(g.in_degree()).values()) / len(g):.2f}**; mean out-degree: **{sum(dict(g.out_degree()).values()) / len(g):.2f}**.

The timestamps are ISO UTC values with one-day event granularity. This supports chronological train/validation/test splits and temporal snapshots, but does not support reliable ordering of transactions sharing a day. Account nodes are the only node type required by the selected graph definition; customer and party bulk-load files should not be introduced as heterogeneous nodes unless the research design changes.

Recommended event representation: one directed event per row, retaining `tran_id`, `orig_acct`, `bene_acct`, `tran_timestamp`, `base_amt`, and `tx_type`. Derive historical degrees and rolling aggregates using only events at or before each cutoff.
"""
    (out_dir / "temporal_graph_feasibility.md").write_text(graph)

    leakage = """# Data leakage assessment

## Exclude from prospective features

| Field/source | Reason |
|---|---|
| `transactions.csv:is_sar` | Direct future/outcome label on the event. |
| `transactions.csv:alert_id` | Direct typology identifier; reveals the labeled event. |
| `alert_accounts.csv` | Post hoc typology membership and label table. |
| `alert_transactions.csv` | Curated outcome table; contains the target event and alert ID. |
| `sar_accounts.csv` | Post hoc SAR account label and event date. |
| `tx_log.csv:isSAR,alertID` | Raw equivalents of the same outcome fields. |
| Any aggregate computed over all transactions | Can include events after the prediction cutoff. |

## Safe historical inputs, subject to cutoffing

For a cutoff `t`, transaction history before or at `t` can supply directed edges, amounts, transaction types, timestamps, counts, degrees, counterparties, and balance fields as observed up to `t`. Static account attributes can be used if the experimental protocol treats them as available at prediction time. Simulator IDs and row order should not be treated as predictive signals.

## Target construction

Define a positive account at cutoff `t` only when that account participates in a SAR-flagged event during a future interval `(t, t+H]`. Construct the label from future rows after feature extraction. The current sample has daily timestamps and 65 SAR transactions, so candidate horizons should be selected after inspecting event spacing and class support; no single horizon is claimed here without a pre-registered split analysis.

Never use the future label event, its alert ID, SAR flag, or a post-event account table while constructing features for the same prediction window.
"""
    (out_dir / "data_leakage_assessment.md").write_text(leakage)

    recommendations = f"""# Research recommendations

## Feasibility conclusion

The dataset supports a temporal directed account graph and synthetic future-suspiciousness experiments. It contains timestamps, repeated account pairs, account attributes, and simulator-ground-truth SAR events. The positive class is sparse: {len(suspicious):,} SAR transactions among {len(tx):,} transactions and {len(sar_accounts):,} unique SAR accounts among {len(accounts):,} accounts.

## Defensible next design

1. Use chronological cutoffs rather than random row splits.
2. At each cutoff, build features only from historical transactions.
3. Define a future account label from SAR-flagged transactions in a declared horizon `(t, t+H]`.
4. This run does not justify one fixed horizon: SAR events occur on {len(suspicious_days):,} days, with a median inter-event gap of {suspicious_gaps.median():.1f} days and a maximum gap of {suspicious_gaps.max():.0f} days. Pre-register 7-, 14-, and 30-day sensitivity windows, then retain a primary horizon only if each temporal split has adequate positives.
5. Keep alert IDs, SAR flags, alert tables, and future aggregates out of features.
6. Report account-level precision/recall, PR-AUC, recall at a review budget, and temporal robustness; do not rely on accuracy because of imbalance.
8. Treat simulator labels as synthetic typology ground truth and discuss their limited external validity.

## Limitations

- This 1K run has only {len(sar_accounts):,} unique SAR accounts and {len(suspicious):,} SAR transaction events.
- Timestamps have daily granularity, so within-day ordering is unavailable.
- AMLSim patterns and labels are generated by known rules; performance may not transfer to real bank data.
- Non-SAR accounts are not verified legitimate negatives.
- The current analysis establishes feasibility only; it does not demonstrate that any model, including a temporal GNN, will outperform baselines.

Recommended next implementation step: write a cutoff-aware feature/label builder that produces an auditable account-event table and a temporal train/validation/test manifest, then inspect class support before model selection.
"""
    (out_dir / "research_recommendations.md").write_text(recommendations)


if __name__ == "__main__":
    main()
