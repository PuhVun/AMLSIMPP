# Candidate B validation (seeds 0-2)

## seed_0
- accounts 12043 {'external': 5800, 'individual': 5443, 'organization': 800}; transactions 198833; SAR tx 1334 (observable to home bank: 795; ext-ext hidden: 539)
- alert groups with transactions 198/200; per period {'early': 80, 'middle': 60, 'late': 50, 'future': 8}; straddling groups 0
- home-bank SAR accounts 702 (individual 592, organization 110)
- prior_sar_count==True: 1472 (equals alert-group membership, NOT a usable feature)
- integrity failures: 0

## seed_1
- accounts 12043 {'external': 5800, 'individual': 5443, 'organization': 800}; transactions 201211; SAR tx 1390 (observable to home bank: 823; ext-ext hidden: 567)
- alert groups with transactions 197/200; per period {'early': 80, 'middle': 60, 'late': 49, 'future': 8}; straddling groups 0
- home-bank SAR accounts 729 (individual 615, organization 114)
- prior_sar_count==True: 1537 (equals alert-group membership, NOT a usable feature)
- integrity failures: 0

## seed_2
- accounts 12043 {'external': 5800, 'individual': 5443, 'organization': 800}; transactions 199133; SAR tx 1351 (observable to home bank: 766; ext-ext hidden: 585)
- alert groups with transactions 199/200; per period {'early': 80, 'middle': 60, 'late': 51, 'future': 8}; straddling groups 0
- home-bank SAR accounts 657 (individual 563, organization 94)
- prior_sar_count==True: 1501 (equals alert-group membership, NOT a usable feature)
- integrity failures: 0

## Label support (home-bank accounts only; same weekly cutoffs and purged splits as Candidate A)

| Seed | H | Partition | Cutoffs | Examples | Positives | Pos % | Distinct pos. accts |
|---:|---:|:---|---:|---:|---:|---:|---:|
| 0 | 7d | train | 58 | 362,094 | 574 | 0.1585 | 432 |
| 0 | 7d | validation | 19 | 118,617 | 175 | 0.1475 | 130 |
| 0 | 7d | test | 21 | 131,103 | 156 | 0.1190 | 119 |
| 0 | 14d | train | 57 | 355,851 | 1,020 | 0.2866 | 432 |
| 0 | 14d | validation | 18 | 112,374 | 309 | 0.2750 | 130 |
| 0 | 14d | test | 20 | 124,860 | 272 | 0.2178 | 119 |
| 0 | 30d | train | 53 | 330,879 | 1,891 | 0.5715 | 431 |
| 0 | 30d | validation | 15 | 93,645 | 494 | 0.5275 | 128 |
| 0 | 30d | test | 19 | 118,617 | 492 | 0.4148 | 121 |
| 1 | 7d | train | 58 | 362,094 | 635 | 0.1754 | 473 |
| 1 | 7d | validation | 19 | 118,617 | 141 | 0.1189 | 109 |
| 1 | 7d | test | 21 | 131,103 | 170 | 0.1297 | 124 |
| 1 | 14d | train | 57 | 355,851 | 1,142 | 0.3209 | 473 |
| 1 | 14d | validation | 18 | 112,374 | 241 | 0.2145 | 109 |
| 1 | 14d | test | 20 | 124,860 | 284 | 0.2275 | 124 |
| 1 | 30d | train | 53 | 330,879 | 2,180 | 0.6589 | 473 |
| 1 | 30d | validation | 15 | 93,645 | 368 | 0.3930 | 92 |
| 1 | 30d | test | 19 | 118,617 | 504 | 0.4249 | 136 |
| 2 | 7d | train | 58 | 362,094 | 591 | 0.1632 | 454 |
| 2 | 7d | validation | 19 | 118,617 | 104 | 0.0877 | 85 |
| 2 | 7d | test | 21 | 131,103 | 116 | 0.0885 | 86 |
| 2 | 14d | train | 57 | 355,851 | 1,035 | 0.2909 | 454 |
| 2 | 14d | validation | 18 | 112,374 | 167 | 0.1486 | 85 |
| 2 | 14d | test | 20 | 124,860 | 199 | 0.1594 | 86 |
| 2 | 30d | train | 53 | 330,879 | 1,938 | 0.5857 | 435 |
| 2 | 30d | validation | 15 | 93,645 | 284 | 0.3033 | 88 |
| 2 | 30d | test | 19 | 118,617 | 358 | 0.3018 | 88 |
