"""Build historical account-level features, future SAR labels, and purged temporal splits
for Candidate A (seeds 0, 1, 2; horizons 7d, 14d, 30d).
"""

import csv
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
from datetime import datetime
from typing import Dict, List, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from create_temporal_splits import BASE_DATE, assign_purged_splits, step_to_iso

FEATURE_NAMES = [
    "incoming_count",
    "outgoing_count",
    "incoming_amount",
    "outgoing_amount",
    "total_count",
    "total_amount",
    "avg_incoming_amount",
    "avg_outgoing_amount",
    "max_incoming_amount",
    "max_outgoing_amount",
    "amount_std",
    "days_since_last_incoming",
    "days_since_last_outgoing",
    "days_since_last_transaction",
    "incoming_count_7d",
    "outgoing_count_7d",
    "incoming_amount_7d",
    "outgoing_amount_7d",
    "incoming_count_14d",
    "outgoing_count_14d",
    "incoming_amount_14d",
    "outgoing_amount_14d",
    "incoming_count_30d",
    "outgoing_count_30d",
    "incoming_amount_30d",
    "outgoing_amount_30d",
    "unique_in_counterparties",
    "unique_out_counterparties",
    "unique_total_counterparties",
    "avg_amount_per_counterparty",
    "total_degree",
    "outgoing_counterparty_concentration",
]

HORIZONS = [7, 14, 30]


def parse_step(ts_str: str) -> int:
    dt = datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%SZ")
    return (dt - BASE_DATE).days


def load_accounts(accounts_csv: str) -> List[str]:
    accts: List[str] = []
    seen: Set[str] = set()
    with open(accounts_csv, "r") as f:
        for row in csv.DictReader(f):
            aid = row["acct_id"]
            if aid not in seen:
                seen.add(aid)
                accts.append(aid)
    return accts


def load_transactions(tx_csv: str):
    """Load transactions sorted by step, plus SAR event index per account."""
    txs_by_step: Dict[int, List[Tuple[str, str, float]]] = defaultdict(list)
    sar_steps_by_acct: Dict[str, List[Tuple[int, str]]] = defaultdict(list)

    with open(tx_csv, "r") as f:
        for row in csv.DictReader(f):
            step = parse_step(row["tran_timestamp"])
            orig = row["orig_acct"]
            bene = row["bene_acct"]
            amt = float(row["base_amt"])
            txs_by_step[step].append((orig, bene, amt))
            if row["is_sar"].lower() == "true":
                aid = row["alert_id"]
                sar_steps_by_acct[orig].append((step, aid))
                sar_steps_by_acct[bene].append((step, aid))

    return txs_by_step, sar_steps_by_acct


class RollingTracker:
    """Tracks rolling (t - W, t] counts and amounts for W in {7, 14, 30}."""

    def __init__(self, window: int):
        self.window = window
        self.q: Dict[str, deque] = defaultdict(deque)
        self.cnt: Dict[str, int] = defaultdict(int)
        self.amt: Dict[str, float] = defaultdict(float)

    def add(self, acct: str, step: int, amount: float):
        self.q[acct].append((step, amount))
        self.cnt[acct] += 1
        self.amt[acct] += amount

    def evict_up_to(self, cutoff_step: int):
        min_keep = cutoff_step - self.window + 1
        for acct, dq in self.q.items():
            while dq and dq[0][0] < min_keep:
                _, old_amt = dq.popleft()
                self.cnt[acct] -= 1
                self.amt[acct] -= old_amt


def build_seed(seed_name: str, data_dir: str, out_dir: str):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    accounts = load_accounts(os.path.join(data_dir, "accounts.csv"))
    txs_by_step, sar_steps_by_acct = load_transactions(os.path.join(data_dir, "transactions.csv"))

    # Prepare split assignments per horizon
    split_maps: Dict[int, Dict[int, str]] = {}
    split_stats: Dict[int, Dict[str, int]] = {}
    all_cutoffs: Set[int] = set()
    for h in HORIZONS:
        assignments, stats = assign_purged_splits(h)
        split_stats[h] = stats
        split_maps[h] = {a["cutoff_step"]: a["split"] for a in assignments}
        for a in assignments:
            if a["split"] != "purged":
                all_cutoffs.add(a["cutoff_step"])

        split_csv = os.path.join(out_dir, f"split_assignments_{h}d.csv")
        with open(split_csv, "w", newline="") as sf:
            w = csv.DictWriter(
                sf,
                fieldnames=[
                    "cutoff_step",
                    "cutoff_timestamp",
                    "horizon_days",
                    "split",
                    "obs_start_step",
                    "obs_end_step",
                ],
            )
            w.writeheader()
            w.writerows(assignments)

    # Open output CSV writers for all 3 horizons
    writers = {}
    files = {}
    header = (
        ["acct_id", "cutoff_step", "cutoff_timestamp", "horizon_days", "split", "target_future_sar"]
        + FEATURE_NAMES
    )
    for h in HORIZONS:
        fp = os.path.join(out_dir, f"features_labels_{h}d.csv")
        f_obj = open(fp, "w", newline="")
        files[h] = f_obj
        w = csv.writer(f_obj)
        w.writerow(header)
        writers[h] = w

    # Incremental state across steps 0..max_cutoff
    in_cnt: Dict[str, int] = defaultdict(int)
    out_cnt: Dict[str, int] = defaultdict(int)
    in_amt: Dict[str, float] = defaultdict(float)
    out_amt: Dict[str, float] = defaultdict(float)
    max_in: Dict[str, float] = defaultdict(float)
    max_out: Dict[str, float] = defaultdict(float)
    all_sum: Dict[str, float] = defaultdict(float)
    all_sq_sum: Dict[str, float] = defaultdict(float)
    last_in_step: Dict[str, int] = {}
    last_out_step: Dict[str, int] = {}
    in_neighbors: Dict[str, Set[str]] = defaultdict(set)
    out_neighbors: Dict[str, Set[str]] = defaultdict(set)
    out_by_dest: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    out_sq_by_dest: Dict[str, float] = defaultdict(float)

    roll_in = {w: RollingTracker(w) for w in HORIZONS}
    roll_out = {w: RollingTracker(w) for w in HORIZONS}

    # Track stats for class imbalance report
    imb_stats: Dict[int, Dict[str, Dict]] = {
        h: {
            sp: {
                "examples": 0,
                "positives": 0,
                "pos_accts": set(),
                "sar_days": set(),
                "sar_alerts": set(),
                "cutoffs": [],
            }
            for sp in ["train", "validation", "test"]
        }
        for h in HORIZONS
    }

    max_needed_step = max(all_cutoffs)
    for step in range(0, max_needed_step + 1):
        for orig, bene, amt in txs_by_step.get(step, []):
            # Outgoing updates for orig
            out_cnt[orig] += 1
            out_amt[orig] += amt
            if amt > max_out[orig]:
                max_out[orig] = amt
            all_sum[orig] += amt
            all_sq_sum[orig] += amt * amt
            last_out_step[orig] = step
            out_neighbors[orig].add(bene)

            old_dest_amt = out_by_dest[orig][bene]
            new_dest_amt = old_dest_amt + amt
            out_by_dest[orig][bene] = new_dest_amt
            out_sq_by_dest[orig] += new_dest_amt * new_dest_amt - old_dest_amt * old_dest_amt

            # Incoming updates for bene
            in_cnt[bene] += 1
            in_amt[bene] += amt
            if amt > max_in[bene]:
                max_in[bene] = amt
            all_sum[bene] += amt
            all_sq_sum[bene] += amt * amt
            last_in_step[bene] = step
            in_neighbors[bene].add(orig)

            for w in HORIZONS:
                roll_out[w].add(orig, step, amt)
                roll_in[w].add(bene, step, amt)

        if step not in all_cutoffs:
            continue

        # Evict expired rolling transactions before emitting cutoff features
        for w in HORIZONS:
            roll_in[w].evict_up_to(step)
            roll_out[w].evict_up_to(step)

        cutoff_iso = step_to_iso(step)

        # Precompute future SAR labels per horizon for this cutoff
        future_labels: Dict[int, Dict[str, int]] = {h: {} for h in HORIZONS}
        for h in HORIZONS:
            sp = split_maps[h].get(step, "purged")
            if sp == "purged":
                continue
            imb_stats[h][sp]["cutoffs"].append(step)
            hi = step + h
            for acct, events in sar_steps_by_acct.items():
                pos_events = [(es, aid) for (es, aid) in events if step < es <= hi]
                if pos_events:
                    future_labels[h][acct] = 1
                    imb_stats[h][sp]["pos_accts"].add(acct)
                    for es, aid in pos_events:
                        imb_stats[h][sp]["sar_days"].add(es)
                        imb_stats[h][sp]["sar_alerts"].add(aid)

        # Emit rows for all accounts
        for acct in accounts:
            ic = in_cnt.get(acct, 0)
            oc = out_cnt.get(acct, 0)
            ia = in_amt.get(acct, 0.0)
            oa = out_amt.get(acct, 0.0)
            tc = ic + oc
            ta = ia + oa
            avg_in = ia / ic if ic > 0 else 0.0
            avg_out = oa / oc if oc > 0 else 0.0
            m_in = max_in.get(acct, 0.0)
            m_out = max_out.get(acct, 0.0)

            if tc >= 2:
                mean_all = all_sum[acct] / tc
                var = max(0.0, (all_sq_sum[acct] / tc) - (mean_all * mean_all))
                std_all = math.sqrt(var)
            else:
                std_all = 0.0

            li = last_in_step.get(acct)
            lo = last_out_step.get(acct)
            ds_in = float(step - li) if li is not None else float(step + 1)
            ds_out = float(step - lo) if lo is not None else float(step + 1)
            ds_any = min(ds_in, ds_out)

            in_set = in_neighbors.get(acct)
            out_set = out_neighbors.get(acct)
            u_in = len(in_set) if in_set else 0
            u_out = len(out_set) if out_set else 0
            if in_set and out_set:
                u_tot = len(in_set | out_set)
            else:
                u_tot = u_in + u_out
            avg_per_cp = ta / u_tot if u_tot > 0 else 0.0

            hhi = (out_sq_by_dest[acct] / (oa * oa)) if oa > 0.0 else 0.0

            feats = [
                ic,
                oc,
                round(ia, 4),
                round(oa, 4),
                tc,
                round(ta, 4),
                round(avg_in, 4),
                round(avg_out, 4),
                round(m_in, 4),
                round(m_out, 4),
                round(std_all, 4),
                ds_in,
                ds_out,
                ds_any,
                roll_in[7].cnt.get(acct, 0),
                roll_out[7].cnt.get(acct, 0),
                round(roll_in[7].amt.get(acct, 0.0), 4),
                round(roll_out[7].amt.get(acct, 0.0), 4),
                roll_in[14].cnt.get(acct, 0),
                roll_out[14].cnt.get(acct, 0),
                round(roll_in[14].amt.get(acct, 0.0), 4),
                round(roll_out[14].amt.get(acct, 0.0), 4),
                roll_in[30].cnt.get(acct, 0),
                roll_out[30].cnt.get(acct, 0),
                round(roll_in[30].amt.get(acct, 0.0), 4),
                round(roll_out[30].amt.get(acct, 0.0), 4),
                u_in,
                u_out,
                u_tot,
                round(avg_per_cp, 4),
                u_in + u_out,
                round(hhi, 6),
            ]

            for h in HORIZONS:
                sp = split_maps[h].get(step, "purged")
                if sp == "purged":
                    continue
                y = future_labels[h].get(acct, 0)
                writers[h].writerow([acct, step, cutoff_iso, h, sp, y] + feats)
                imb_stats[h][sp]["examples"] += 1
                imb_stats[h][sp]["positives"] += y

    for f_obj in files.values():
        f_obj.close()

    # Write per-seed class imbalance report
    n_accts = len(accounts)
    rep_path = os.path.join(out_dir, "class_imbalance_report.md")
    with open(rep_path, "w") as rf:
        rf.write(f"# Class Imbalance & Label Support Report — {seed_name}\n\n")
        rf.write(
            "| Horizon | Partition | Cutoffs | Purged Cutoffs (Purged Ex.) | Examples | Positives | Negatives | Pos % | Distinct Pos Accts | Distinct SAR Days | Distinct Alert IDs | Cutoff Range | Label Obs Range |\n"
        )
        rf.write("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|\n")
        for h in HORIZONS:
            st = split_stats[h]
            for sp in ["train", "validation", "test"]:
                d = imb_stats[h][sp]
                ex = d["examples"]
                pos = d["positives"]
                neg = ex - pos
                pct = (100.0 * pos / ex) if ex > 0 else 0.0
                c_min = min(d["cutoffs"])
                c_max = max(d["cutoffs"])
                purged_c = (
                    st["purged_train_cutoffs"]
                    if sp == "train"
                    else (st["purged_val_cutoffs"] if sp == "validation" else 0)
                )
                purged_ex = purged_c * n_accts
                rf.write(
                    f"| {h}d | {sp} | {len(d['cutoffs'])} | {purged_c} ({purged_ex:,}) | {ex:,} | {pos:,} | {neg:,} | {pct:.4f}% | "
                    f"{len(d['pos_accts'])} | {len(d['sar_days'])} | {len(d['sar_alerts'])} | "
                    f"{step_to_iso(c_min)[:10]}..{step_to_iso(c_max)[:10]} | "
                    f"{step_to_iso(c_min + 1)[:10]}..{step_to_iso(c_max + h)[:10]} |\n"
                )

    print(f"Built {seed_name} in {time.time() - t0:.2f}s -> {out_dir}")


if __name__ == "__main__":
    base_data = os.environ.get("AML_DATA", "/Users/pavan/AMLRESEARCH/amlsim/outputs/research_candidate_A")
    base_out = os.environ.get("AML_OUT", "/Users/pavan/AMLRESEARCH/amlsim/research_analysis/candidate_A_feature_pipeline")
    seeds = sys.argv[1:] or ["seed_0", "seed_1", "seed_2"]
    for seed in seeds:
        build_seed(seed, os.path.join(base_data, seed), os.path.join(base_out, seed))

