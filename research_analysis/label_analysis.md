# Label analysis

## Counts from actual output files

| Concept | Record rows | Unique IDs |
|---|---:|---:|
| Alert account records | 73 | 73 accounts |
| SAR account records | 72 | 72 accounts |
| Alert transaction records | 65 | 65 transactions |
| SAR transaction rows in `transactions.csv` | 65 | 65 transactions |
| Accounts with no SAR-account record | 1,374 | accounts |

All 73 alert-account rows are marked `is_sar=True` in this run, and all 65 converted alert transactions are marked SAR. The configured 1K alert patterns use `is_sar=True`; this does not establish that every non-SAR account is legitimate.

## Semantics

The simulator loads alert-member records, assigns SAR status to accounts participating in SAR typologies, and writes each typology-linked transaction with `isSAR` and `alertID`. `convert_logs.py` then uses those fields to produce alert transactions and SAR account records. An alert ID is a typology/group identifier, so it is not an account label and can occur across multiple accounts and transactions.

`sar_accounts.csv` contains typology-associated accounts with an event date derived from the first relevant transaction step. `alert_accounts.csv` is a membership table and may contain multiple rows for one account across typologies. Here, unique SAR accounts are **72**, while alert-member rows are **73**.

SAR transactions occur on **53** distinct days from **2017-01-01** to **2018-07-16**; the median gap between successive SAR event days is **3.5 days**.

## Label cautions

- `is_sar` and `alert_id` are outcome/ground-truth fields and must not be input features for a prospective model.
- An account with no SAR record is an unlabeled negative under a closed-world simplification, not a confirmed legitimate account.
- The simulator's SAR flag is synthetic typology membership, not a real regulatory filing or adjudicated case.
