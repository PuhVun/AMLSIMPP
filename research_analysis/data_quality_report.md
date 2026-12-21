# Data quality report

## Accounts

- Rows: **1,446**; unique `acct_id`: **1,446**.
- Duplicate account IDs: **0**.
- Account categories (`type`): {'I': 1446}.
- Accounts referenced by transactions but absent from `accounts.csv`: **0** ([]).

Largest account missing-value counts:

| column         |   missing |
|:---------------|----------:|
| tx_behavior_id |      1446 |
| acct_id        |         0 |
| last_name      |         0 |
| lon            |         0 |
| ssn            |         0 |
| birth_date     |         0 |
| gender         |         0 |
| zip            |         0 |
| country        |         0 |
| state          |         0 |


## Transactions

- Rows: **121,457**; unique `tran_id`: **121,457**; duplicate rows: **0**.
- Missing timestamps: **0**; missing amounts: **0**.
- Self-transactions (`orig_acct == bene_acct`): **0**.
- Repeated directed account pairs: **6,923** of **6,984** pairs; maximum transactions on one pair: **206**.
- Amount summary: min **0.25**, median **537.79**, mean **540.94**, max **999.99**.
- Transaction types: {'TRANSFER': 121457}.

## Temporal coverage

- Unique event days: **720**; simulation steps in `tx_count.csv`: **720**.
- Daily timestamps are suitable for chronological splitting, but not for claims about within-day ordering.

## File-level quality

| file                       |   rows |   columns |   duplicate_rows | empty   |   bytes |
|:---------------------------|-------:|----------:|-----------------:|:--------|--------:|
| accounts.csv               |   1446 |        24 |                0 | False   |  239686 |
| transactions.csv           | 121457 |         8 |                0 | False   | 7346274 |
| alert_accounts.csv         |     73 |        10 |                0 | False   |    3148 |
| alert_transactions.csv     |     65 |         9 |                0 | False   |    4340 |
| sar_accounts.csv           |     72 |         7 |                0 | False   |    3240 |
| tx_log.csv                 | 121457 |        11 |                0 | False   | 8399571 |
| tx_count.csv               |    720 |         3 |                0 | False   |    7088 |
| cash_tx.csv                |      0 |         8 |                0 | True    |      77 |
| accountMapping.csv         |   1446 |         6 |                0 | False   |   64709 |
| individuals-bulkload.csv   |    702 |        31 |                0 | False   |   37020 |
| organizations-bulkload.csv |    744 |        32 |                0 | False   |   45945 |
| resolvedentities.csv       |      0 |         8 |                0 | True    |      98 |

