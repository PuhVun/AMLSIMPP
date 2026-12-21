"""Full-scan automated validator across all 9 Candidate A datasets (3 seeds x 3 horizons)."""

import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_features_labels import FEATURE_NAMES, HORIZONS, load_accounts
from create_temporal_splits import HORIZON_MAX_CUTOFF


def validate_seed_horizon(seed: str, horizon: int, data_dir: str, pipe_dir: str):
    valid_accts = set(load_accounts(os.path.join(data_dir, seed, "accounts.csv")))
    feat_csv = os.path.join(pipe_dir, seed, f"features_labels_{horizon}d.csv")
    split_csv = os.path.join(pipe_dir, seed, f"split_assignments_{horizon}d.csv")

    allowed_splits = {}
    with open(split_csv, "r") as sf:
        for r in csv.DictReader(sf):
            if r["split"] != "purged":
                allowed_splits[int(r["cutoff_step"])] = r["split"]

    max_c = HORIZON_MAX_CUTOFF[horizon]
    seen_keys = set()
    rows = 0
    pos_count = 0
    bad_accts = 0
    bad_vals = 0
    bad_labels = 0
    bad_splits = 0
    bad_cutoffs = 0

    with open(feat_csv, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        expected_hdr = (
            ["acct_id", "cutoff_step", "cutoff_timestamp", "horizon_days", "split", "target_future_sar"]
            + FEATURE_NAMES
        )
        assert header == expected_hdr, f"Header mismatch in {feat_csv}"
        n_cols = len(header)

        for row in reader:
            rows += 1
            if len(row) != n_cols:
                bad_vals += 1
                continue
            aid = row[0]
            c = int(row[1])
            h = int(row[3])
            sp = row[4]
            y = row[5]

            if aid not in valid_accts:
                bad_accts += 1
            if c > max_c or h != horizon:
                bad_cutoffs += 1
            if allowed_splits.get(c) != sp or sp not in {"train", "validation", "test"}:
                bad_splits += 1
            if y not in {"0", "1"}:
                bad_labels += 1
            elif y == "1":
                pos_count += 1

            key = (aid, c)
            if key in seen_keys:
                raise AssertionError(f"Duplicate key {(aid, c, h)} in {feat_csv}")
            seen_keys.add(key)

            for v_str in row[6:]:
                if v_str == "":
                    bad_vals += 1
                    break
                v = float(v_str)
                if math.isnan(v) or math.isinf(v):
                    bad_vals += 1
                    break

    expected_rows = len(allowed_splits) * len(valid_accts)
    assert rows == expected_rows, f"Row count mismatch: {rows} != {expected_rows}"
    assert bad_accts == 0 and bad_vals == 0 and bad_labels == 0 and bad_splits == 0 and bad_cutoffs == 0

    return {
        "seed": seed,
        "horizon": f"{horizon}d",
        "rows": rows,
        "positives": pos_count,
        "cutoffs": len(allowed_splits),
        "bad_accts": bad_accts,
        "bad_vals": bad_vals,
        "bad_labels": bad_labels,
        "bad_splits": bad_splits,
        "bad_cutoffs": bad_cutoffs,
        "status": "PASS",
    }


if __name__ == "__main__":
    data_dir = os.environ.get("AML_DATA", "/Users/pavan/AMLRESEARCH/amlsim/outputs/research_candidate_A")
    pipe_dir = os.environ.get("AML_OUT", "/Users/pavan/AMLRESEARCH/amlsim/research_analysis/candidate_A_feature_pipeline")
    for seed in (sys.argv[1:] or ["seed_0", "seed_1", "seed_2"]):
        for h in HORIZONS:
            res = validate_seed_horizon(seed, h, data_dir, pipe_dir)
            print(res)
