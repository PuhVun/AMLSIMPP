"""Protocol v2 analysis: applies the pre-registered decision rules to the confirmatory results (seeds 3-9, test partitions)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/models'); sys.path.insert(0, 'research_analysis/candidate_A_feature_pipeline/scripts')
from common import PIPE, RES, HORIZONS, wap_tied as wap, prep_scores
SEEDS = range(3, 10); NB = 1000
SEEDS = range(3, 10)
ALLV = ['M0', 'M1', 'M2', 'M3', 'M1perm', 'burst', 'relay', 'cycles', 'neigh']
COMP = [('C1', 'M1', 'M0', [14], 'primary'), ('C2', 'M1', 'M0', [7, 30], 'secondary'), ('C3', 'M3', 'M1', [7, 14, 30], 'secondary'), ('C4', 'M1', 'M2', [7, 14, 30], 'secondary')]
ABL = [('burst', 'M0'), ('relay', 'M0'), ('cycles', 'M0'), ('neigh', 'M0')]
rows = []; per = []; ablrows = []
for sd in SEEDS:
    for H in HORIZONS:
        c = json.load(open(f'{RES}/confirm_boot_s{sd}_{H}d.json')); rows += c['rows']; per += c['per']; ablrows += c['abl']
df = pd.DataFrame(rows); pdf = pd.DataFrame(per); adf = pd.DataFrame(ablrows)
df.to_csv(f'{RES}/CONFIRM_comparisons_per_seed.csv', index=False); pdf.to_csv(f'{RES}/CONFIRM_all_results.csv', index=False); adf.to_csv(f'{RES}/CONFIRM_ablation_per_seed.csv', index=False)
out = []
for (cid, kind, A, B, H), g in df.groupby(['comp', 'kind', 'A', 'B', 'horizon']):
    npos = int((g['diff'] > 0).sum()); nci = int((g.ci_lo > 0).sum())
    ok = (npos >= 6 and nci >= 4) if kind == 'primary' else (npos == 7 and nci >= 5)
    out.append(dict(comp=cid, kind=kind, contrast=f'{A} > {B}', horizon=H, seeds_positive=npos, seeds_ci_excl0=nci, mean_pr_A=g.pr_A.mean(), mean_pr_B=g.pr_B.mean(), mean_diff=g['diff'].mean(), min_diff=g['diff'].min(), max_diff=g['diff'].max(), median_rel_gain_pct=g.rel_gain_pct.median(), SUPPORTED=bool(ok)))
dec = pd.DataFrame(out).sort_values(['comp', 'horizon']); dec.to_csv(f'{RES}/CONFIRM_decisions.csv', index=False)
summ = pdf.groupby(['horizon', 'variant']).agg(mean_pr=('test_pr_auc', 'mean'), min_pr=('test_pr_auc', 'min'), max_pr=('test_pr_auc', 'max'), mean_base_rate=('base_rate', 'mean'), mean_lift=('lift', 'mean'), mean_recall_top1=('recall_top1pct', 'mean'), mean_distinct_pos=('distinct_pos_accounts', 'mean')).reset_index()
ab = adf.groupby(['horizon', 'group']).agg(mean_diff=('diff', 'mean'), seeds_positive=('diff', lambda x: int((x > 0).sum())), seeds_ci_excl0=('ci_lo', lambda x: int((x > 0).sum()))).reset_index()
md = '# Confirmatory results (protocol v2; seeds 3-9; test partitions)\n\n## Decisions (pre-registered rules)\n\n' + dec.round(4).to_markdown(index=False) + '\n\n## Absolute performance by horizon and variant (mean over 7 seeds; seeds never pooled)\n\n' + summ.round(4).to_markdown(index=False) + '\n\n## Feature-group ablation vs M0 (descriptive)\n\n' + ab.round(4).to_markdown(index=False) + '\n\n## Per-seed comparisons\n\n' + df.round(4).to_markdown(index=False) + '\n'
open(f'{RES}/CONFIRM_RESULTS.md', 'w').write(md); print(dec.round(4).to_string(index=False)); print(summ[summ.variant.isin(['M0', 'M1', 'M2', 'M3', 'M1perm'])].round(4).to_string(index=False)); print(ab.round(4).to_string(index=False))
