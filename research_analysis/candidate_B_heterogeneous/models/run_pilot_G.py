"""VALIDATION-ONLY pilot: XGBoost with base features vs base + graph-pattern feature groups. Test partitions are never loaded.
usage: run_pilot_G.py SEED [HORIZON...]   (resumable; BUDGET env seconds)"""
import sys, os, time, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/models'); sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/pipeline'); sys.path.insert(0, 'research_analysis/candidate_A_feature_pipeline/scripts')
from common import PIPE, RES, HORIZONS, prep, average_precision_score
import xgboost as xgb
sd = int(sys.argv[1]); hs = [int(h) for h in sys.argv[2:]] or list(HORIZONS); BUDGET = float(os.environ.get('BUDGET', '1e9')); T0 = time.time()
GROUPS = {'burst': lambda n: n.startswith(('g_dist_', 'g_cv_', 'g_mutual', 'g_dcp', 'g_flow')), 'relay': lambda n: n.startswith('g_relay'), 'cycles': lambda n: n.startswith('g_cyc'), 'neigh': lambda n: n.startswith('g_nb_')}
VARIANTS = {'base': [], 'burst': ['burst'], 'relay': ['relay'], 'cycles': ['cycles'], 'neigh': ['neigh'], 'all': list(GROUPS)}
def wap(y, order, w):
    yw = y[order] * w[order]; ww = w[order]; tp = np.cumsum(yw); n = np.cumsum(ww); tot = yw.sum(); return float((yw * tp / np.maximum(n, 1e-12)).sum() / tot)
od = f'{PIPE}/seed_{sd}'; z = np.load(f'{od}/features.npz'); g = np.load(f'{od}/gfeatures.npz'); names = list(z['names']); gnames = list(g['names'])
assert list(z['cutoffs']) == list(g['cutoffs'])
cidx = {int(c): i for i, c in enumerate(z['cutoffs'])}
for H in hs:
    L = np.load(f'{od}/labels_{H}d.npz'); a = pd.read_csv(f'{od}/split_assignments_{H}d.csv'); cm = dict(zip(a.cutoff_step, a.split)); data = {}
    for sp in ('train', 'validation'):                                   # test intentionally not read
        li = [i for i, c in enumerate(L['cutoffs']) if cm[int(c)] == sp]; ci = [cidx[int(L['cutoffs'][i])] for i in li]
        Xb = prep(z['X'][ci], names).astype(np.float32); Xg = g['X'][ci].astype(np.float32); data[sp] = (Xb, Xg, L['y'][li])
    for vname, groups in VARIANTS.items():
        f = f'{RES}/pilotG_{vname}_s{sd}_{H}d.json'
        if os.path.exists(f): continue
        if time.time() - T0 > BUDGET: print('PAUSED', sd, H, vname); sys.exit(3)
        cols = [i for i, n in enumerate(gnames) if any(GROUPS[k](n) for k in groups)]
        mk = lambda sp: np.concatenate([data[sp][0], data[sp][1][..., cols]], -1).reshape(-1, len(names) + len(cols)) if cols else data[sp][0].reshape(-1, len(names))
        Xtr, ytr, Xva, yva = mk('train'), data['train'][2].reshape(-1), mk('validation'), data['validation'][2].reshape(-1); best = None; t0 = time.time()
        for dep, lr, spw in itertools.product([3, 6], [0.05, 0.2], [1, 10]):
            m = xgb.XGBClassifier(n_estimators=400, max_depth=dep, learning_rate=lr, scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8, tree_method='hist', eval_metric='aucpr', early_stopping_rounds=30, n_jobs=1, random_state=sd)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False); s = m.predict_proba(Xva)[:, 1]; v = average_precision_score(yva, s)
            if best is None or v > best[0]: best = (v, (dep, lr, spw), s, m)
        v, gch, s, m = best; imp = sorted(zip(m.feature_importances_, (names + [gnames[i] for i in cols])), reverse=True)[:8]
        np.save(f'{RES}/pilotG_valscores_{vname}_s{sd}_{H}d.npy', s.astype(np.float32))
        json.dump(dict(variant=vname, seed=sd, horizon=H, val_pr_auc=float(v), grid_choice=list(gch), n_features=len(names) + len(cols), val_base_rate=float(yva.mean()), top_features=[(n, float(i)) for i, n in imp], secs=time.time() - t0), open(f, 'w'), indent=1)
        print(vname, sd, H, 'val PR-AUC', round(v, 4), 'nfeat', len(names) + len(cols), f'{time.time()-t0:.0f}s', flush=True)
print('DONE', sd)
