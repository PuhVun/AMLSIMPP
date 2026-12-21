"""Protocol v2 confirmatory runner. usage: run_confirm.py SEED [--test] [HORIZON ...]
Without --test: development mode (train+validation only, files prefixed devconfirm_; test never loaded).
With --test: confirmatory mode for seeds >= 3 (files prefixed confirm_). Each result file is written once; existing files are skipped."""
import sys, os, time, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/models'); sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/pipeline'); sys.path.insert(0, 'research_analysis/candidate_A_feature_pipeline/scripts')
from common import PIPE, RES, HORIZONS, prep, metrics, f1_threshold, average_precision_score
import xgboost as xgb
args = sys.argv[1:]; TEST = '--test' in args; args = [a for a in args if a != '--test']
sd = int(args[0]); hs = [int(h) for h in args[1:]] or list(HORIZONS); BUDGET = float(os.environ.get('BUDGET', '1e9')); T0 = time.time()
if TEST: assert sd >= 3, 'confirmatory test partitions are only for seeds >= 3'
PFX = os.environ.get('CONFIRM_PFX', 'confirm' if TEST else 'devconfirm'); NJ = int(os.environ.get('NJOBS', '1'))
GROUPS = {'burst': lambda n: n.startswith(('g_dist_', 'g_cv_', 'g_mutual', 'g_dcp', 'g_flow')), 'relay': lambda n: n.startswith('g_relay'), 'cycles': lambda n: n.startswith('g_cyc'), 'neigh': lambda n: n.startswith('g_nb_')}
VARIANTS = ['M0', 'M1', 'M2', 'M3', 'M1perm', 'burst', 'relay', 'cycles', 'neigh']
od = f'{PIPE}/seed_{sd}'; z = dict(np.load(f'{od}/features.npz')); g = dict(np.load(f'{od}/gfeatures.npz')); names = list(z['names']); gnames = list(g['names'])
assert list(z['cutoffs']) == list(g['cutoffs']) and (np.diff(z['cutoffs']) == 7).all()
cidx = {int(c): i for i, c in enumerate(z['cutoffs'])}

def untyped(Xb):   # M2: drop is_org, sum homeI/homeO pairs
    keep = [i for i, n in enumerate(names) if n != 'is_org' and '_homeO_' not in n]; out = []
    for i in keep:
        n = names[i]; col = Xb[..., i]
        if '_homeI_' in n: col = col + Xb[..., names.index(n.replace('_homeI_', '_homeO_'))]
        out.append(col)
    return np.stack(out, -1)

def build(variant, rows):   # rows: indices into the full cutoff list
    Xb = prep(z['X'][rows], names).astype(np.float32); Xg = g['X'][rows].astype(np.float32)
    if variant == 'M0': return Xb
    if variant in ('M1', 'M1perm'): return np.concatenate([Xb, Xg], -1)
    if variant == 'M2': return np.concatenate([untyped(Xb), Xg], -1)
    if variant == 'M3':
        lag = lambda k: np.stack([g['X'][r - k].astype(np.float32) if r - k >= 0 else np.full(Xg.shape[1:], np.nan, np.float32) for r in rows])
        return np.concatenate([Xb, Xg, lag(1), lag(2)], -1)
    cols = [i for i, n in enumerate(gnames) if GROUPS[variant](n)]; return np.concatenate([Xb, Xg[..., cols]], -1)

def top1_recall(y, s):
    k = max(1, int(round(0.01 * y.size))); o = np.argsort(-s, kind='stable')[:k]; return float(y[o].sum() / max(y.sum(), 1))

for H in hs:
    L = np.load(f'{od}/labels_{H}d.npz'); a = pd.read_csv(f'{od}/split_assignments_{H}d.csv'); cm = dict(zip(a.cutoff_step, a.split)); rowsof = {}; yof = {}
    splits = ['train', 'validation'] + (['test'] if TEST else [])
    for sp in splits:
        li = [i for i, c in enumerate(L['cutoffs']) if cm[int(c)] == sp]; rowsof[sp] = [cidx[int(L['cutoffs'][i])] for i in li]; yof[sp] = L['y'][li]
    for v in VARIANTS:
        f = f'{RES}/{PFX}_{v}_s{sd}_{H}d.json'
        if os.path.exists(f): continue
        if time.time() - T0 > BUDGET: print('PAUSED', sd, H, v); sys.exit(3)
        t0 = time.time(); Xtr = build(v, rowsof['train']); nf = Xtr.shape[-1]; Xtr = Xtr.reshape(-1, nf); ytr = yof['train'].reshape(-1).copy()
        Xva = build(v, rowsof['validation']).reshape(-1, nf); yva = yof['validation'].reshape(-1)
        if v == 'M1perm': np.random.RandomState(sd).shuffle(ytr)
        grid = [(3, 0.05, 1)] if v == 'M1perm' else list(itertools.product([3, 6], [0.05, 0.2], [1, 10])); best = None
        for dep, lr, spw in grid:
            m = xgb.XGBClassifier(n_estimators=400, max_depth=dep, learning_rate=lr, scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8, tree_method='hist', eval_metric='aucpr', early_stopping_rounds=30, n_jobs=NJ, random_state=sd)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False); s = m.predict_proba(Xva)[:, 1]; val = average_precision_score(yva, s)
            if best is None or val > best[0]: best = (val, (dep, lr, spw), s, m)
        val, gch, sva, m = best; out = dict(variant=v, seed=sd, horizon=H, val_pr_auc=float(val), grid_choice=list(gch), n_features=nf, val_base_rate=float(yva.mean()), secs=0.0)
        if TEST:
            Xte = build(v, rowsof['test']).reshape(-1, nf); yte = yof['test']; ste = m.predict_proba(Xte)[:, 1]; yflat = yte.reshape(-1)
            out['test'] = metrics(yflat, ste, f1_threshold(yva, sva)); out['test']['recall_top1pct'] = top1_recall(yflat, ste); out['test']['distinct_pos_accounts'] = int((yte.sum(0) > 0).sum()); out['test']['n_cutoffs'] = int(yte.shape[0]); out['test']['n_accounts'] = int(yte.shape[1])
            np.save(f'{RES}/{PFX}_scores_{v}_s{sd}_{H}d.npy', ste.astype(np.float32))
        else: np.save(f'{RES}/{PFX}_valscores_{v}_s{sd}_{H}d.npy', sva.astype(np.float32))
        out['secs'] = time.time() - t0; json.dump(out, open(f, 'w'), indent=1)
        print(v, sd, H, 'val', round(val, 4), ('test ' + str(round(out['test']['pr_auc'], 4))) if TEST else '', 'nfeat', nf, f'{out["secs"]:.0f}s', flush=True)
print('DONE', sd)
