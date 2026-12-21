"""Candidate B feature/label builder. Examples = (home-bank account, weekly cutoff).
Features use only observable transactions (>=1 home endpoint) with step <= cutoff.
Labels (per horizon H): home account is originator/beneficiary of an isSAR tx in (cutoff, cutoff+H].
Excluded: prior_sar_count, alertID, ssn/personal fields, account id, bulkload files."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../candidate_A_feature_pipeline/scripts'))
from create_temporal_splits import get_weekly_cutoffs, assign_purged_splits
DATA = os.environ.get('B_DATA', 'outputs/research_candidate_B'); OUT = os.environ.get('B_OUT', 'outputs/research_candidate_B_pipeline')
WINS = [None, 7, 14, 30]; PEERS = ['homeI', 'homeO', 'ext']

def feature_names():
    n = ['is_org']
    for w in WINS:
        for d in ['out', 'in']:
            for p in PEERS:
                n += [f'{d}_{p}_cnt_{w or "all"}', f'{d}_{p}_amt_{w or "all"}']
    return n + ['uniq_cp_out', 'uniq_cp_in', 'max_amt_out', 'max_amt_in', 'days_since_out', 'days_since_in']

def load(seed):
    d = f'{DATA}/seed_{seed}'
    a = pd.read_csv(f'{d}/accounts.csv', usecols=['acct_id', 'type', 'bank_id'])
    t = pd.read_csv(f'{d}/tx_log.csv', usecols=['step', 'nameOrig', 'nameDest', 'amount', 'isSAR'])
    n = int(a.acct_id.max()) + 1
    tc = np.full(n, 2, np.int8)
    home = a.bank_id.values == 'bank_home'
    tc[a.acct_id.values[home & (a.type.values == 'I')]] = 0
    tc[a.acct_id.values[home & (a.type.values == 'O')]] = 1
    t = t.sort_values('step', kind='stable').reset_index(drop=True)
    return tc, t.step.values.astype(np.int32), t.nameOrig.values, t.nameDest.values, t.amount.values.astype(np.float64), t.isSAR.values.astype(bool)

def features_at(c, tc, step, o, d, amt, all_nodes=False):
    home_ids = np.arange(len(tc)) if all_nodes else np.where(tc < 2)[0]; H = len(home_ids); idx = -np.ones(len(tc), np.int64); idx[home_ids] = np.arange(H)
    own_ok = (lambda a: np.ones(len(a), bool)) if all_nodes else (lambda a: tc[a] < 2)
    hi = np.searchsorted(step, c, 'right')            # only steps <= c
    s, oo, dd, aa = step[:hi], o[:hi], d[:hi], amt[:hi]
    obs = (tc[oo] < 2) | (tc[dd] < 2)                 # drop ext->ext
    s, oo, dd, aa = s[obs], oo[obs], dd[obs], aa[obs]
    X = np.zeros((H, 1 + 4 * 2 * 3 * 2 + 6), np.float64); X[:, 0] = (tc[home_ids] == 1); col = 1
    for w in WINS:
        m = np.ones(len(s), bool) if w is None else (s > c - w)
        for dirn in ['out', 'in']:
            own, oth = (oo, dd) if dirn == 'out' else (dd, oo)
            sel = m & (own_ok(own))
            r = idx[own[sel]]; pk = tc[oth[sel]].astype(np.int64)
            key = r * 3 + pk
            cnt = np.bincount(key, minlength=H * 3).reshape(H, 3); sm = np.bincount(key, weights=aa[sel], minlength=H * 3).reshape(H, 3)
            for p in range(3):
                X[:, col] = cnt[:, p]; X[:, col + 1] = sm[:, p]; col += 2
    for own_is_o in [True, False]:
        own, oth = (oo, dd) if own_is_o else (dd, oo)
        sel = own_ok(own); r = idx[own[sel]]
        pairs = np.unique(r * len(tc) + oth[sel]); X[:, col] = np.bincount(pairs // len(tc), minlength=H); col += 1
    for own_is_o in [True, False]:
        own = oo if own_is_o else dd; sel = own_ok(own); r = idx[own[sel]]
        mx = np.zeros(H); np.maximum.at(mx, r, aa[sel]); X[:, col] = mx; col += 1
    for own_is_o in [True, False]:
        own = oo if own_is_o else dd; sel = own_ok(own); r = idx[own[sel]]
        last = np.full(H, -1.0); np.maximum.at(last, r, s[sel].astype(float))
        X[:, col] = np.where(last < 0, c + 1, c - last); col += 1
    return home_ids, X

def labels_at(c, H_, tc, step, o, d, sar, home_ids):
    lo, hi = np.searchsorted(step, c, 'right'), np.searchsorted(step, c + H_, 'right')
    m = sar[lo:hi]; ids = np.concatenate([o[lo:hi][m], d[lo:hi][m]])
    y = np.zeros(len(tc), bool); y[ids] = True
    return y[home_ids].astype(np.int8)

if __name__ == '__main__':
    seeds = [int(x) for x in sys.argv[1:]] or [0, 1, 2]
    for sd in seeds:
        tc, step, o, d, amt, sar = load(sd); od = f'{OUT}/seed_{sd}'; os.makedirs(od, exist_ok=True)
        allc = sorted(set(get_weekly_cutoffs(7)) | set(get_weekly_cutoffs(14)) | set(get_weekly_cutoffs(30)))
        feats = {}; home_ids = None
        for c in allc:
            home_ids, feats[c] = features_at(c, tc, step, o, d, amt)
        np.savez_compressed(f'{od}/features.npz', home_ids=home_ids, cutoffs=np.array(allc), names=np.array(feature_names()),
                            X=np.stack([feats[c] for c in allc]).astype(np.float32))
        for H_ in (7, 14, 30):
            cut = get_weekly_cutoffs(H_); asg, _ = assign_purged_splits(H_)
            y = np.stack([labels_at(c, H_, tc, step, o, d, sar, home_ids) for c in cut])
            pd.DataFrame(asg).to_csv(f'{od}/split_assignments_{H_}d.csv', index=False)
            np.savez_compressed(f'{od}/labels_{H_}d.npz', cutoffs=np.array(cut), y=y)
            print(f'seed {sd} H={H_}: examples={y.size} positives={int(y.sum())}', flush=True)
