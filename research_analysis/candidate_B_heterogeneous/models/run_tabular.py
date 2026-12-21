"""T1 logistic regression, T2 XGBoost. Selection on validation PR-AUC only; test evaluated once per (model,seed,horizon)."""
import sys, itertools, time, numpy as np, json
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/models')
from common import *
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
sd = int(sys.argv[1]); horizons = [int(h) for h in sys.argv[2:]] or HORIZONS; os.makedirs(RES, exist_ok=True)
for H in horizons:
    D, names, hid = load_tab(sd, H); F = len(names)
    flat = {sp: (prep(D[sp][0], names).reshape(-1, F), D[sp][1].reshape(-1)) for sp in D}
    mu = flat['train'][0].mean(0); sdv = flat['train'][0].std(0) + 1e-9
    for model in ('LR', 'XGB'):
        t0 = time.time(); best = None
        grid = list(itertools.product([0.01, 0.1, 1, 10], [1, 10])) if model == 'LR' else list(itertools.product([3, 6], [0.05, 0.2], [1, 10]))
        for g in grid:
            Xtr, ytr = flat['train']; Xva, yva = flat['validation']
            if model == 'LR':
                m = LogisticRegression(C=g[0], class_weight={0: 1, 1: g[1]}, max_iter=300, solver='lbfgs'); m.fit((Xtr - mu) / sdv, ytr); sva = m.predict_proba((Xva - mu) / sdv)[:, 1]
            else:
                m = xgb.XGBClassifier(n_estimators=400, max_depth=g[0], learning_rate=g[1], scale_pos_weight=g[2], subsample=0.8, colsample_bytree=0.8, tree_method='hist', eval_metric='aucpr', early_stopping_rounds=30, n_jobs=2, random_state=sd)
                m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False); sva = m.predict_proba(Xva)[:, 1]
            v = average_precision_score(yva, sva)
            if best is None or v > best[0]: best = (v, g, m, sva)
        v, g, m, sva = best; thr = f1_threshold(flat['validation'][1], sva); Xte, yte = flat['test']
        ste = m.predict_proba((Xte - mu) / sdv)[:, 1] if model == 'LR' else m.predict_proba(Xte)[:, 1]
        res = dict(model=model, seed=sd, horizon=H, val_pr_auc=float(v), grid_choice=list(map(float, g)), threshold=thr, test=metrics(yte, ste, thr), secs=time.time() - t0)
        # C3 label-permutation sanity (train on permuted labels with the chosen config, evaluate on test)
        if model == 'XGB':
            yp = np.random.RandomState(sd).permutation(flat['train'][1]); mp = xgb.XGBClassifier(n_estimators=100, max_depth=g[0], learning_rate=g[1], scale_pos_weight=g[2], tree_method='hist', n_jobs=2, random_state=sd).fit(flat['train'][0], yp)
            res['c3_permuted_label_test_pr_auc'] = float(average_precision_score(yte, mp.predict_proba(Xte)[:, 1]))
        np.savez_compressed(f'{RES}/scores_{model}_s{sd}_{H}d.npz', test=ste.astype(np.float32), val=sva.astype(np.float32))
        json.dump(res, open(f'{RES}/res_{model}_s{sd}_{H}d.json', 'w'), indent=1)
        print(model, sd, H, 'val', round(v, 4), 'test PR-AUC', round(res['test']['pr_auc'], 4), 'base', round(res['test']['base_rate'], 5), f'{res["secs"]:.0f}s', flush=True)
