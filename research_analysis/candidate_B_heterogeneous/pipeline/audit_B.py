"""Independent audit of Candidate B outputs. Uses slow, separately-written brute-force code (python dicts), not build_B functions."""
import sys, os, random, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../candidate_A_feature_pipeline/scripts'))
from create_temporal_splits import get_weekly_cutoffs
import build_B as B
ok = True
def check(name, cond, extra=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name, extra, flush=True)
for sd in [int(x) for x in sys.argv[1:]] or [0, 1, 2]:
    od = f'{B.OUT}/seed_{sd}'; z = np.load(f'{od}/features.npz'); names = list(z['names']); X = z['X']; cuts = list(z['cutoffs']); hid = z['home_ids']
    raw = pd.read_csv(f'{B.DATA}/seed_{sd}/tx_log.csv'); acc = pd.read_csv(f'{B.DATA}/seed_{sd}/accounts.csv', usecols=['acct_id', 'type', 'bank_id'])
    typ = {}
    for a, t_, b in zip(acc.acct_id, acc.type, acc.bank_id): typ[a] = 'ext' if b != 'bank_home' else ('homeO' if t_ == 'O' else 'homeI')
    check(f's{sd} home ids are exactly bank_home accounts', set(hid) == {a for a, t_ in typ.items() if t_ != 'ext'})
    check(f's{sd} no forbidden feature names', not any(k in ' '.join(names).lower() for k in ['sar', 'alert', 'prior', 'acct_id', 'ssn']))
    rng = random.Random(sd); rows = raw[['step', 'nameOrig', 'nameDest', 'amount', 'isSAR']].values.tolist()
    from collections import defaultdict
    byacct = defaultdict(list)
    for x in rows:
        byacct[x[1]].append(x); byacct[x[2]].append(x)
    # brute force features
    bad = 0; n = 0
    for _ in range(60):
        c = rng.choice(cuts); a = int(rng.choice(hid)); r = list(hid).index(a); ci = cuts.index(c)
        # make sure we also test accounts with activity
        exp = {}
        for w in B.WINS:
            for d in ['out', 'in']:
                for p in B.PEERS:
                    cnt = amt = 0
                    for s, o_, d_, am, sr in byacct[a]:
                        if s > c or (w is not None and s <= c - w): continue
                        own, oth = (o_, d_) if d == 'out' else (d_, o_)
                        if own == a and typ[oth] == p: cnt += 1; amt += am
                    exp[f'{d}_{p}_cnt_{w or "all"}'] = cnt; exp[f'{d}_{p}_amt_{w or "all"}'] = amt
        outs = [x for x in byacct[a] if x[0] <= c and x[1] == a]; ins = [x for x in byacct[a] if x[0] <= c and x[2] == a]
        exp['uniq_cp_out'] = len({x[2] for x in outs}); exp['uniq_cp_in'] = len({x[1] for x in ins})
        exp['max_amt_out'] = max([x[3] for x in outs], default=0); exp['max_amt_in'] = max([x[3] for x in ins], default=0)
        exp['days_since_out'] = c - max(x[0] for x in outs) if outs else c + 1; exp['days_since_in'] = c - max(x[0] for x in ins) if ins else c + 1
        exp['is_org'] = int(typ[a] == 'homeO')
        for k, v in exp.items():
            n += 1; got = float(X[ci, r, names.index(k)])
            if abs(got - v) > 1e-3 * max(1, abs(v)): bad += 1
    check(f's{sd} brute-force feature recompute (60 random account/cutoff pairs, {n} values)', bad == 0, f'mismatches={bad}')
    # label brute force over all accounts/cutoffs per horizon (set-based)
    for H in (7, 14, 30):
        L = np.load(f'{od}/labels_{H}d.npz'); cut = list(L['cutoffs']); y = L['y']; sar = [x for x in rows if x[4] == 1]; mism = 0
        for ci, c in enumerate(cut):
            pos = set()
            for s, o_, d_, am, sr in sar:
                if c < s <= c + H: pos.add(o_); pos.add(d_)
            exp = np.array([1 if a in pos else 0 for a in hid], np.int8); mism += int((exp != y[ci]).sum())
        check(f's{sd} H={H} label recompute over all cutoffs x accounts', mism == 0, f'mismatches={mism}')
        check(f's{sd} H={H} cutoffs match Candidate A grid', cut == get_weekly_cutoffs(H))
        a = pd.read_csv(f'{od}/split_assignments_{H}d.csv'); sp = a[a.split != 'purged']
        mx = lambda s: sp[sp.split == s].cutoff_step.max() + H; mn = lambda s: sp[sp.split == s].cutoff_step.min()
        check(f's{sd} H={H} no label-window overlap across partitions', mx('train') <= mn('validation') and mx('validation') <= mn('test'))
    # future-leak test: scramble everything after cutoff, features must not change
    tc, step, o, d, amt, sar = B.load(sd); c = cuts[len(cuts) // 2]; ci = cuts.index(c)
    amt2 = amt.copy(); fut = step > c; amt2[fut] = amt2[fut][::-1] * 7.3; o2 = o.copy(); o2[fut] = np.roll(o2[fut], 5)
    _, X2 = B.features_at(c, tc, step, o2, d, amt2)
    check(f's{sd} features at cutoff {c} invariant to scrambled future transactions', np.allclose(X2.astype(np.float32), X[ci]))
    _, Xa = B.features_at(c, tc, step, o, d, amt, all_nodes=True)
    check(f's{sd} all-node features restricted to home rows equal stored features', np.allclose(Xa[hid].astype(np.float32), X[ci]))
    # sanity: shuffled-label PR-AUC ~ base rate
    from sklearn.metrics import average_precision_score
    L = np.load(f'{od}/labels_14d.npz'); yy = L['y'].ravel(); pr = np.random.RandomState(0).rand(len(yy))
    check(f's{sd} random scores PR-AUC ~ base rate', abs(average_precision_score(yy, pr) - yy.mean()) < 0.002, f'{average_precision_score(yy, pr):.5f} vs {yy.mean():.5f}')
print('ALL PASS' if ok else 'SOME FAILED'); sys.exit(0 if ok else 1)
