# Dataset overview

Analysis input: `outputs/sample`. Original AMLSim CSVs were read-only during analysis.

## Verified inventory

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


The primary account table has **1,446 rows** and **1,446 unique account IDs**. The transaction table has **121,457 rows** and **121,457 unique transaction IDs**. Transactions span **2017-01-01 00:00:00+00:00** through **2018-12-21 00:00:00+00:00** at a daily event-time resolution (timestamps are represented at midnight UTC).

The generated data is synthetic simulator ground truth. It is suitable for controlled method development, not evidence about real-world laundering prevalence or investigator performance.
