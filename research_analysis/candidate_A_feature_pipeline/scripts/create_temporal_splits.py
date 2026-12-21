"""Chronological cutoff generation and horizon-aware purged split definitions."""

from datetime import datetime, timedelta
from typing import Dict, List, Tuple

BASE_DATE = datetime(2017, 1, 1)
MIN_CUTOFF_STEP = 30
MAX_SIM_STEP = 719
HORIZON_MAX_CUTOFF: Dict[int, int] = {
    7: 712,
    14: 705,
    30: 689,
}


def step_to_iso(step: int) -> str:
    return (BASE_DATE + timedelta(days=step)).strftime("%Y-%m-%dT00:00:00Z")


def get_weekly_cutoffs(horizon_days: int) -> List[int]:
    if horizon_days not in HORIZON_MAX_CUTOFF:
        raise ValueError(f"Unsupported horizon: {horizon_days}")
    max_step = HORIZON_MAX_CUTOFF[horizon_days]
    cutoffs = list(range(MIN_CUTOFF_STEP, max_step + 1, 7))
    assert all(c + horizon_days <= MAX_SIM_STEP for c in cutoffs)
    return cutoffs


def assign_purged_splits(horizon_days: int) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Split weekly cutoffs 60% train / 20% validation / 20% test chronologically,
    then purge boundary cutoffs from train and validation so that no future
    observation window (t, t + H] overlaps across partition boundaries.
    """
    cutoffs = get_weekly_cutoffs(horizon_days)
    n = len(cutoffs)
    n_train = int(0.6 * n)
    n_val = int(0.2 * n)

    train_raw = cutoffs[:n_train]
    val_raw = cutoffs[n_train : n_train + n_val]
    test_raw = cutoffs[n_train + n_val :]

    first_val = val_raw[0]
    first_test = test_raw[0]

    assignments: List[Dict] = []
    purged_train = 0
    purged_val = 0

    for c in train_raw:
        if c + horizon_days <= first_val:
            split = "train"
        else:
            split = "purged"
            purged_train += 1
        assignments.append(
            {
                "cutoff_step": c,
                "cutoff_timestamp": step_to_iso(c),
                "horizon_days": horizon_days,
                "split": split,
                "obs_start_step": c + 1,
                "obs_end_step": c + horizon_days,
            }
        )

    for c in val_raw:
        if c + horizon_days <= first_test:
            split = "validation"
        else:
            split = "purged"
            purged_val += 1
        assignments.append(
            {
                "cutoff_step": c,
                "cutoff_timestamp": step_to_iso(c),
                "horizon_days": horizon_days,
                "split": split,
                "obs_start_step": c + 1,
                "obs_end_step": c + horizon_days,
            }
        )

    for c in test_raw:
        assignments.append(
            {
                "cutoff_step": c,
                "cutoff_timestamp": step_to_iso(c),
                "horizon_days": horizon_days,
                "split": "test",
                "obs_start_step": c + 1,
                "obs_end_step": c + horizon_days,
            }
        )

    stats = {
        "total_cutoffs": n,
        "train_cutoffs": sum(1 for a in assignments if a["split"] == "train"),
        "val_cutoffs": sum(1 for a in assignments if a["split"] == "validation"),
        "test_cutoffs": sum(1 for a in assignments if a["split"] == "test"),
        "purged_train_cutoffs": purged_train,
        "purged_val_cutoffs": purged_val,
        "purged_total_cutoffs": purged_train + purged_val,
    }
    return assignments, stats


if __name__ == "__main__":
    for h in [7, 14, 30]:
        _, st = assign_purged_splits(h)
        print(f"H={h}d: {st}")

