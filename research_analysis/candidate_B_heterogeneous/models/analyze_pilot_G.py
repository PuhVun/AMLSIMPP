"""Validation-only summary of the G-feature pilot with account-cluster bootstrap on paired PR-AUC differences vs base."""
import sys, json, os, numpy as np, pandas as pd
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/models'); sys.path.insert(0, 'research_analysis/candidate_A_feature_pipeline/scripts')
from common import PIPE, RES, HORIZONS
from common import wap_tied as wap, prep_scores
V = ['base', 'burst', 'relay', 'cycles', 'neigh', 'all']; rows = []; NB = 1000
for sd in range(3):
    for H in HORIZONS:
        od = f'{PIPE}/seed_{sd}'; L = np.load(f'{od}/labels_{H}d.npz'); a = pd.read_csv(f'{od}/split_assignments_{H}d.csv'); cm = dict(zip(a.cutoff_step, a.split))
        y2 = L['y'][[i for i, c in enumerate(L['cutoffs']) if cm[int(c)] == 'validation']]; ncut, nacc = y2.shape; y = y2.ravel().astype(float)
        sc = {v: np.load(f'{RES}/pilotG_valscores_{v}_s{sd}_{H}d.npy') for v in V}; orders = {v: prep_scores(s) for v, s in sc.items()}; rng = np.random.RandomState(sd)
        W = [np.bincount(rng.randint(0, nacc, nacc), minlength=nacc).astype(float) for _ in range(NB)]
        pt = {v: wap(y, orders[v], np.tile(np.ones(nacc), ncut)) for v in V}
        for v in V[1:]:
            dr = np.array([wap(y, orders[v], np.tile(w, ncut)) - wap(y, orders['base'], np.tile(w, ncut)) for w in W])
            rows.append(dict(seed=sd, horizon=H, variant=v, val_pr_auc=pt[v], base=pt['base'], diff=pt[v] - pt['base'], rel_gain_pct=100 * (pt[v] / pt['base'] - 1), ci_lo=np.percentile(dr, 2.5), ci_hi=np.percentile(dr, 97.5), val_base_rate=float(y.mean())))
df = pd.DataFrame(rows); df.to_csv(f'{RES}/pilotG_summary.csv', index=False)
agg = df.groupby(['horizon', 'variant']).agg(mean_val_pr=('val_pr_auc', 'mean'), mean_base=('base', 'mean'), mean_rel_gain_pct=('rel_gain_pct', 'mean'), seeds_positive=('diff', lambda x: int((x > 0).sum())), seeds_ci_excl0=('ci_lo', lambda x: int((x > 0).sum()))).round(4)
print(agg.to_markdown()); open(f'{RES}/pilotG_summary.md', 'w').write('# G-feature pilot (VALIDATION ONLY; test untouched)\n\n' + agg.to_markdown() + '\n\nPer seed:\n\n' + df.round(4).to_markdown(index=False))
print(df[df.variant == 'all'].round(4).to_string(index=False))
