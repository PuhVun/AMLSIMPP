"""Automated temporal & label leakage audit for Candidate A feature pipeline."""

import csv
import os
import sys
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_features_labels import FEATURE_NAMES, HORIZONS, parse_step
from create_temporal_splits import MAX_SIM_STEP

FORBIDDEN_FEATURE_TOKENS = {"is_sar", "alert_id", "alert_type", "sar", "target", "label", "split"}


def audit_seed_horizon(seed: str, horizon: int, data_dir: str, pipe_dir: str):
    feat_csv = os.path.join(pipe_dir, seed, f"features_labels_{horizon}d.csv")
    split_csv = os.path.join(pipe_dir, seed, f"split_assignments_{horizon}d.csv")
    tx_csv = os.path.join(data_dir, seed, "transactions.csv")

    # 1. Check feature columns against forbidden tokens
    with open(feat_csv, "r") as f:
        header = next(csv.reader(f))
    meta_cols = ["acct_id", "cutoff_step", "cutoff_timestamp", "horizon_days", "split", "target_future_sar"]
    assert header[:6] == meta_cols, f"Unexpected metadata columns: {header[:6]}"
    feat_cols = header[6:]
    assert feat_cols == FEATURE_NAMES, "Feature columns do not match FEATURE_NAMES"
    for fc in feat_cols:
        assert fc not in {"is_sar", "alert_id", "alert_type", "target_future_sar"}, f"Forbidden column: {fc}"

    # 2. Check split_assignments for complete windows and zero cross-partition overlap
    obs_bounds = defaultdict(list)
    with open(split_csv, "r") as f:
        for r in csv.DictReader(f):
            sp = r["split"]
            obs_s = int(r["obs_start_step"])
            obs_e = int(r["obs_end_step"])
            assert obs_e <= MAX_SIM_STEP, f"Incomplete future window: obs_end_step={obs_e} > {MAX_SIM_STEP}"
            if sp != "purged":
                obs_bounds[sp].append((obs_s, obs_e))

    train_max_obs = max(e for _, e in obs_bounds["train"])
    val_min_obs = min(s for s, _ in obs_bounds["validation"])
    val_max_obs = max(e for _, e in obs_bounds["validation"])
    test_min_obs = min(s for s, _ in obs_bounds["test"])
    assert train_max_obs < val_min_obs, f"Train/Val overlap: {train_max_obs} >= {val_min_obs}"
    assert val_max_obs < test_min_obs, f"Val/Test overlap: {val_max_obs} >= {test_min_obs}"

    # 3. Independent recomputation spot-check on transactions.csv for boundary cutoffs
    txs = []
    sar_by_acct = defaultdict(set)
    with open(tx_csv, "r") as f:
        for r in csv.DictReader(f):
            st = parse_step(r["tran_timestamp"])
            txs.append((st, r["orig_acct"], r["bene_acct"], float(r["base_amt"]), r["is_sar"].lower() == "true"))
            if r["is_sar"].lower() == "true":
                sar_by_acct[r["orig_acct"]].add(st)
                sar_by_acct[r["bene_acct"]].add(st)

    # Check every row's label on 3 representative cutoffs (first train, first val, last test)
    # and recompute historical features for 50 sample accounts at last test cutoff in ONE single pass
    check_cutoffs = {
        min(s - 1 for s, _ in obs_bounds["train"]),
        min(s - 1 for s, _ in obs_bounds["validation"]),
        max(e - horizon for _, e in obs_bounds["test"]),
    }
    last_c = max(check_cutoffs)

    hist_in_cnt = defaultdict(int)
    hist_out_cnt = defaultdict(int)
    hist_in_amt = defaultdict(float)
    hist_out_amt = defaultdict(float)
    for st, orig, bene, amt, _ in txs:
        if st <= last_c:
            hist_out_cnt[orig] += 1
            hist_out_amt[orig] += amt
            hist_in_cnt[bene] += 1
            hist_in_amt[bene] += amt

    seen_keys = set()
    checked_rows = 0
    sample_accts = set()
    with open(feat_csv, "r") as f:
        rdr = csv.reader(f)
        next(rdr)
        for r in rdr:
            c = int(r[1])
            if c not in check_cutoffs:
                continue
            aid = r[0]
            key = (aid, c, horizon)
            assert key not in seen_keys, f"Duplicate key {key}"
            seen_keys.add(key)
            y = int(r[5])
            expected_y = 1 if any(c < es <= c + horizon for es in sar_by_acct.get(aid, ())) else 0
            assert y == expected_y, f"Label mismatch for {key}: got {y}, expected {expected_y}"
            checked_rows += 1
            if c == last_c and len(sample_accts) < 50:
                sample_accts.add(aid)
                assert int(r[6]) == hist_in_cnt[aid]
                assert int(r[7]) == hist_out_cnt[aid]
                assert abs(float(r[8]) - round(hist_in_amt[aid], 4)) < 1e-2
                assert abs(float(r[9]) - round(hist_out_amt[aid], 4)) < 1e-2

    return {
        "seed": seed,
        "horizon": horizon,
        "train_max_obs": train_max_obs,
        "val_min_obs": val_min_obs,
        "val_max_obs": val_max_obs,
        "test_min_obs": test_min_obs,
        "checked_label_rows": checked_rows,
        "checked_feature_accts": len(sample_accts),
        "status": "PASS",
    }


if __name__ == "__main__":
    data_dir = os.environ.get("AML_DATA", "/Users/pavan/AMLRESEARCH/amlsim/outputs/research_candidate_A")
    pipe_dir = os.environ.get("AML_OUT", "/Users/pavan/AMLRESEARCH/amlsim/research_analysis/candidate_A_feature_pipeline")
    for seed in (sys.argv[1:] or ["seed_0", "seed_1", "seed_2"]):
        for h in HORIZONS:
            res = audit_seed_horizon(seed, h, data_dir, pipe_dir)
            print(res)
