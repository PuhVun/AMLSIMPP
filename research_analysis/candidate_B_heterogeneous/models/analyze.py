"""Aggregate results; paired account-cluster bootstrap; apply the pre-registered decision rule (PROTOCOL section 6)."""
import sys, glob, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/models')
from common import *
NB = 1000; MODELS = ['LR', 'XGB', 'Os', 'Hs', 'Ot', 'Ht']
CTRLS = ['Os_edge_shuffle', 'Hs_edge_shuffle', 'Ot_edge_shuffle', 'Ht_edge_shuffle', 'Ot_order_shuffle', 'Ht_order_shuffle', 'Os_no_edge', 'Hs_no_edge']
def load(tag, sd, H):
    f = f'{RES}/scores_{tag}_s{sd}_{H}d.npz'; return np.load(f)['test'] if os.path.exists(f) else None
wap = wap_tied   # tie-aware weighted AP (fixed 2026-12-20: previous version ignored ties)
def boot_diffs(y2d, scoreA, scoreB, scoreC=None, scoreD=None, nb=NB, seed=0):
    """Return point estimate and bootstrap draws of PR-AUC(A)-PR-AUC(B) [ - (C-D) if given ] resampling ACCOUNTS (clusters)."""
    ncut, nacc = y2d.shape; y = y2d.ravel().astype(float); rng = np.random.RandomState(seed)
    ords = [prep_scores(s) for s in (scoreA, scoreB) + ((scoreC, scoreD) if scoreC is not None else ())]
    def stat(w):
        wr = np.tile(w, ncut); v = [wap(y, o, wr) for o in ords]
        return v[0] - v[1] if scoreC is None else (v[0] - v[1]) - (v[2] - v[3])
    pt = stat(np.ones(nacc)); draws = np.array([stat(np.bincount(rng.randint(0, nacc, nacc), minlength=nacc).astype(float)) for _ in range(nb)])
    return pt, draws
rows = []; per = {}
for sd, H in itertools.product(range(3), HORIZONS):
    D, names, hid = load_tab(sd, H); y = D['test'][1]
    for tag in MODELS + CTRLS:
        r = f'{RES}/res_{tag}_s{sd}_{H}d.json'
        if os.path.exists(r):
            j = json.load(open(r)); t = j['test']; rows.append(dict(model=tag, seed=sd, horizon=H, val_pr_auc=j['val_pr_auc'], n_params=j.get('n_params', np.nan), **{k: t[k] for k in ['pr_auc', 'roc_auc', 'precision', 'recall', 'f1', 'fpr', 'p_at_r5', 'p_at_r10', 'base_rate', 'n_pos']}))
    per[(sd, H)] = y
df = pd.DataFrame(rows); df.to_csv(f'{RES}/all_results.csv', index=False)
out = ['# Candidate B results (test; selection on validation only)\n']
agg = df[df.model.isin(MODELS)].groupby(['horizon', 'model'])[['pr_auc', 'roc_auc', 'f1', 'p_at_r5', 'p_at_r10', 'base_rate']].agg(['mean', 'std']).round(4)
out += ['## Mean/SD over 3 seeds\n', agg.to_markdown(), '\n']
out += ['## Per-seed PR-AUC\n', df[df.model.isin(MODELS)].pivot_table(index=['horizon', 'seed'], columns='model', values='pr_auc').reindex(columns=[m for m in MODELS if m in df.model.values]).round(4).to_markdown(), '\n']
if df.model.isin(CTRLS).any(): out += ['## Controls (horizon 14, per-seed PR-AUC)\n', df[df.model.isin(CTRLS)].pivot_table(index='seed', columns='model', values='pr_auc').round(4).to_markdown(), '\n']
HYP = {'H5 best-GNN(by val)>XGB': ('BEST', 'XGB', None, None), 'H1 Hs>Os': ('Hs', 'Os', None, None), 'H2 Ht>Hs (PRIMARY)': ('Ht', 'Hs', None, None), 'H3 Ot>Os': ('Ot', 'Os', None, None), 'H4 (Ht-Hs)-(Ot-Os)': ('Ht', 'Hs', 'Ot', 'Os')}
hres = []
for hn, (a, b, c, d) in HYP.items():
    for H in HORIZONS:
        recs = []
        for sd in range(3):
            if a == 'BEST':
                cand = {m: json.load(open(f'{RES}/res_{m}_s{sd}_{H}d.json'))['val_pr_auc'] for m in ['Os', 'Hs', 'Ot', 'Ht']}; a_ = max(cand, key=cand.get)
            else: a_ = a
            sc = [load(t, sd, H) for t in (a_, b, c, d) if t]
            if any(s is None for s in sc): recs = None; break
            pt, dr = boot_diffs(per[(sd, H)], *sc, seed=sd); recs.append((pt, np.percentile(dr, 2.5), np.percentile(dr, 97.5), float((dr <= 0).mean())))
        if recs is None: continue
        pos = all(r[0] > 0 for r in recs); nci = sum(r[1] > 0 for r in recs); p2 = sorted(r[3] for r in recs)[1]
        hres.append(dict(hypothesis=hn, horizon=H, d_seed0=recs[0][0], d_seed1=recs[1][0], d_seed2=recs[2][0], ci_excl0_seeds=nci, all_pos=pos, p_star=p2, supported_raw=bool(pos and nci >= 2),
                         ci0=f'[{recs[0][1]:.4f},{recs[0][2]:.4f}]', ci1=f'[{recs[1][1]:.4f},{recs[1][2]:.4f}]', ci2=f'[{recs[2][1]:.4f},{recs[2][2]:.4f}]'))
hd = pd.DataFrame(hres)
if len(hd):   # Holm across the 3 horizons within each hypothesis (one-sided alpha 0.025 per protocol CI level)
    hd['supported_holm'] = False
    for hn, g in hd.groupby('hypothesis'):
        g = g.sort_values('p_star'); m = len(g); ok = True
        for rank, (i, r) in enumerate(g.iterrows()):
            ok = ok and (r.p_star < 0.025 / (m - rank)); hd.loc[i, 'supported_holm'] = bool(ok and r.all_pos and r.ci_excl0_seeds >= 2)
    hd.to_csv(f'{RES}/hypothesis_tests.csv', index=False); out += ['## Pre-registered hypothesis tests (paired PR-AUC difference; account-cluster bootstrap, 1000 draws)\n', hd.round(4).to_markdown(index=False), '\n']
open(f'{RES}/RESULTS_SUMMARY.md', 'w').write('\n'.join(out)); print('\n'.join(out))
