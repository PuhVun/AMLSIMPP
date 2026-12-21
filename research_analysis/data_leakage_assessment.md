# Data leakage assessment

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
