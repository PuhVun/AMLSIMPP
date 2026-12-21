"""CELL worker for Protocol v2 analysis: applies the pre-registered decision rules to the confirmatory results (seeds 3-9, test partitions)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/models'); sys.path.insert(0, 'research_analysis/candidate_A_feature_pipeline/scripts')
from common import PIPE, RES, HORIZONS, wap_tied as wap, prep_scores
NB = 1000
ALLV = ['M0', 'M1', 'M2', 'M3', 'M1perm', 'burst', 'relay', 'cycles', 'neigh']
COMP = [('C1', 'M1', 'M0', [14], 'primary'), ('C2', 'M1', 'M0', [7, 30], 'secondary'), ('C3', 'M3', 'M1', [7, 14, 30], 'secondary'), ('C4', 'M1', 'M2', [7, 14, 30], 'secondary')]
ABL = [('burst', 'M0'), ('relay', 'M0'), ('cycles', 'M0'), ('neigh', 'M0')]
J = lambda v, sd, H: json.load(open(f'{RES}/confirm_{v}_s{sd}_{H}d.json'))
import os
rows = []; per = []; ablrows = []
sd, H = int(sys.argv[1]), int(sys.argv[2]); fo = f'{RES}/confirm_boot_s{sd}_{H}d.json'
if os.path.exists(fo): sys.exit(0)
if True:
    if True:
        od = f'{PIPE}/seed_{sd}'; L = np.load(f'{od}/labels_{H}d.npz'); a = pd.read_csv(f'{od}/split_assignments_{H}d.csv'); cm = dict(zip(a.cutoff_step, a.split))
        y2 = L['y'][[i for i, c in enumerate(L['cutoffs']) if cm[int(c)] == 'test']]; ncut, nacc = y2.shape; y = y2.ravel().astype(float)
        sc = {v: np.load(f'{RES}/confirm_scores_{v}_s{sd}_{H}d.npy') for v in ALLV}; assert all(len(s) == y.size for s in sc.values())
        orders = {v: prep_scores(s) for v, s in sc.items()}; rng = np.random.RandomState(1000 + sd)
        W = [np.bincount(rng.randint(0, nacc, nacc), minlength=nacc).astype(float) for _ in range(NB)]; ones = np.ones(y.size)
        pt = {v: wap(y, orders[v], ones) for v in ALLV}
        for v in ALLV:
            d = J(v, sd, H); assert abs(d['test']['pr_auc'] - pt[v]) < 1e-9, (v, sd, H, d['test']['pr_auc'], pt[v])
            per.append(dict(seed=sd, horizon=H, variant=v, test_pr_auc=pt[v], base_rate=d['test']['base_rate'], lift=pt[v] / d['test']['base_rate'], recall_top1pct=d['test']['recall_top1pct'], roc_auc=d['test']['roc_auc'], n_pos=d['test']['n_pos'], distinct_pos_accounts=d['test']['distinct_pos_accounts'], n_features=d['n_features'], grid=str(d['grid_choice'])))
        def boot(A, B): return np.array([wap(y, orders[A], np.tile(w, ncut)) - wap(y, orders[B], np.tile(w, ncut)) for w in W])
        for cid, A, B, hs, kind in COMP:
            if H in hs:
                dr = boot(A, B); rows.append(dict(comp=cid, kind=kind, A=A, B=B, seed=sd, horizon=H, diff=pt[A] - pt[B], ci_lo=np.percentile(dr, 2.5), ci_hi=np.percentile(dr, 97.5), pr_A=pt[A], pr_B=pt[B], rel_gain_pct=100 * (pt[A] / pt[B] - 1)))
        for A, B in ABL:
            dr = boot(A, B); ablrows.append(dict(group=A, seed=sd, horizon=H, diff=pt[A] - pt[B], ci_lo=np.percentile(dr, 2.5), ci_hi=np.percentile(dr, 97.5)))
json.dump(dict(rows=rows, per=per, abl=ablrows), open(fo, 'w'), default=float)
print('cell', sd, H, 'done')
