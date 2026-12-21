# Candidate A — Final Label Support Report

Prediction unit: (account, weekly cutoff, horizon). Label = account is originator/beneficiary of an `is_sar` transaction in (cutoff, cutoff+H]. Features use transactions with step <= cutoff only. Timestamps are daily (midnight UTC); step = days since 2017-01-01. 12,043 accounts per cutoff. 32 features. Splits: first 60/20/20 of weekly cutoffs (starting step 30), chronological, with horizon-aware purging of train/validation cutoffs whose label window reaches the next partition's first cutoff.

Seeds are independent simulation realizations and are reported separately.

## Per seed, horizon and partition

| Seed | H | Partition | Cutoffs | Purged | Examples | Positives | Negatives | Pos % | Distinct pos. accts | Cutoff range |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| 0 | 7d | train | 58 | 0 | 698,494 | 575 | 697,919 | 0.0823 | 444 | 2017-01-31..2018-03-06 |
| 0 | 7d | validation | 19 | 0 | 228,817 | 171 | 228,646 | 0.0747 | 135 | 2018-03-13..2018-07-17 |
| 0 | 7d | test | 21 | 0 | 252,903 | 140 | 252,763 | 0.0554 | 103 | 2018-07-24..2018-12-11 |
| 0 | 14d | train | 57 | 1 | 686,451 | 1,012 | 685,439 | 0.1474 | 444 | 2017-01-31..2018-02-27 |
| 0 | 14d | validation | 18 | 1 | 216,774 | 265 | 216,509 | 0.1222 | 135 | 2018-03-13..2018-07-10 |
| 0 | 14d | test | 20 | 0 | 240,860 | 233 | 240,627 | 0.0967 | 103 | 2018-07-24..2018-12-04 |
| 0 | 30d | train | 53 | 4 | 638,279 | 1,717 | 636,562 | 0.2690 | 417 | 2017-01-31..2018-01-30 |
| 0 | 30d | validation | 15 | 4 | 180,645 | 410 | 180,235 | 0.2270 | 131 | 2018-03-06..2018-06-12 |
| 0 | 30d | test | 19 | 0 | 228,817 | 438 | 228,379 | 0.1914 | 123 | 2018-07-17..2018-11-20 |
| 1 | 7d | train | 58 | 0 | 698,494 | 606 | 697,888 | 0.0868 | 470 | 2017-01-31..2018-03-06 |
| 1 | 7d | validation | 19 | 0 | 228,817 | 137 | 228,680 | 0.0599 | 105 | 2018-03-13..2018-07-17 |
| 1 | 7d | test | 21 | 0 | 252,903 | 166 | 252,737 | 0.0656 | 128 | 2018-07-24..2018-12-11 |
| 1 | 14d | train | 57 | 1 | 686,451 | 1,097 | 685,354 | 0.1598 | 470 | 2017-01-31..2018-02-27 |
| 1 | 14d | validation | 18 | 1 | 216,774 | 243 | 216,531 | 0.1121 | 105 | 2018-03-13..2018-07-10 |
| 1 | 14d | test | 20 | 0 | 240,860 | 292 | 240,568 | 0.1212 | 128 | 2018-07-24..2018-12-04 |
| 1 | 30d | train | 53 | 4 | 638,279 | 2,019 | 636,260 | 0.3163 | 452 | 2017-01-31..2018-01-30 |
| 1 | 30d | validation | 15 | 4 | 180,645 | 419 | 180,226 | 0.2319 | 104 | 2018-03-06..2018-06-12 |
| 1 | 30d | test | 19 | 0 | 228,817 | 553 | 228,264 | 0.2417 | 138 | 2018-07-17..2018-11-20 |
| 2 | 7d | train | 58 | 0 | 698,494 | 657 | 697,837 | 0.0941 | 490 | 2017-01-31..2018-03-06 |
| 2 | 7d | validation | 19 | 0 | 228,817 | 132 | 228,685 | 0.0577 | 107 | 2018-03-13..2018-07-17 |
| 2 | 7d | test | 21 | 0 | 252,903 | 153 | 252,750 | 0.0605 | 112 | 2018-07-24..2018-12-11 |
| 2 | 14d | train | 57 | 1 | 686,451 | 1,151 | 685,300 | 0.1677 | 490 | 2017-01-31..2018-02-27 |
| 2 | 14d | validation | 18 | 1 | 216,774 | 230 | 216,544 | 0.1061 | 107 | 2018-03-13..2018-07-10 |
| 2 | 14d | test | 20 | 0 | 240,860 | 255 | 240,605 | 0.1059 | 112 | 2018-07-24..2018-12-04 |
| 2 | 30d | train | 53 | 4 | 638,279 | 2,078 | 636,201 | 0.3256 | 484 | 2017-01-31..2018-01-30 |
| 2 | 30d | validation | 15 | 4 | 180,645 | 421 | 180,224 | 0.2331 | 104 | 2018-03-06..2018-06-12 |
| 2 | 30d | test | 19 | 0 | 228,817 | 447 | 228,370 | 0.1954 | 115 | 2018-07-17..2018-11-20 |

## Across the three seeds

| H | Partition | Positives mean (min–max) | Mean pos % | Distinct pos. accts (min–max) |
|---:|:---|:---|---:|:---|
| 7d | train | 612.7 (575–657) | 0.0880 | 444–490 |
| 7d | validation | 146.7 (132–171) | 0.0640 | 105–135 |
| 7d | test | 153.0 (140–166) | 0.0600 | 103–128 |
| 14d | train | 1086.7 (1012–1151) | 0.1580 | 444–490 |
| 14d | validation | 246.0 (230–265) | 0.1130 | 105–135 |
| 14d | test | 260.0 (233–292) | 0.1080 | 103–128 |
| 30d | train | 1938.0 (1717–2078) | 0.3040 | 417–484 |
| 30d | validation | 416.7 (410–421) | 0.2310 | 104–131 |
| 30d | test | 479.3 (438–553) | 0.2100 | 115–138 |

## Notes for the paper

- Extreme imbalance (about 0.05–0.33% positive): report PR-AUC, precision, recall, F1 and false-positive rate, not accuracy. Choose thresholds on validation only.
- Rows are repeated weekly snapshots of the same accounts, so examples are correlated. Positives come from roughly 100–140 distinct accounts per test partition; test metrics are noisy, especially at 7 days.
- Positive rate rises with horizon because longer windows capture more SAR events, so horizons should not be compared on raw metric values alone.
- Graph degree features equal unique counterparties (and weighted degrees equal amounts); the five duplicate columns were removed (v1 kept in `v1_archive/`).
- Configured typology groups differ from realized SAR transactions (some fan-out groups realized none because of balance depletion).
- Synthetic AMLSim data: results are controlled-experiment findings, not real-world effectiveness.
