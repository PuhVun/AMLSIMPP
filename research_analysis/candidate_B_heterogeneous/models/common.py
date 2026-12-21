import os, sys, json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
PIPE = os.environ.get('B_OUT', 'outputs/research_candidate_B_pipeline')
RES = 'research_analysis/candidate_B_heterogeneous/results'
HORIZONS = (7, 14, 30)

def load_tab(sd, H):
    """Return dict split -> (X[n_cut, n_acct, F], y[n_cut, n_acct], cutoff_steps)."""
    od = f'{PIPE}/seed_{sd}'; z = np.load(f'{od}/features.npz'); L = np.load(f'{od}/labels_{H}d.npz')
    a = pd.read_csv(f'{od}/split_assignments_{H}d.csv'); cm = dict(zip(a.cutoff_step, a.split))
    cidx = {int(c): i for i, c in enumerate(z['cutoffs'])}; out = {}
    for sp in ('train', 'validation', 'test'):
        li = [i for i, c in enumerate(L['cutoffs']) if cm[int(c)] == sp]
        steps = L['cutoffs'][li]
        out[sp] = (z['X'][[cidx[int(c)] for c in steps]], L['y'][li], steps)
    return out, list(z['names']), z['home_ids']

def prep(X, names):
    """log1p amount-like columns (signed-safe: all >=0)."""
    X = X.copy(); cols = [i for i, n in enumerate(names) if '_amt' in n or n.startswith('max_amt') or n.startswith('days_since')]
    X[..., cols] = np.log1p(X[..., cols]); return X

def metrics(y, s, thr):
    y = y.ravel().astype(int); s = s.ravel(); p, r, _ = precision_recall_curve(y, s)
    def p_at(rec): m = r >= rec; return float(p[m].max()) if m.any() else 0.0
    pred = s >= thr; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(pr_auc=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s)), precision=prec, recall=rec,
                f1=2 * prec * rec / max(prec + rec, 1e-12), fpr=fp / max(fp + tn, 1), p_at_r1=p_at(.01), p_at_r5=p_at(.05), p_at_r10=p_at(.10), p_at_r50=p_at(.50),
                base_rate=float(y.mean()), n=int(y.size), n_pos=int(y.sum()))

def f1_threshold(y, s):
    y = y.ravel().astype(int); s = s.ravel(); p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12); return float(t[int(np.argmax(f))])


def prep_scores(s):
    """Sort once; return (order, block_end_mask) so weighted AP treats tied scores as one threshold (matches sklearn when weights are 1)."""
    s = np.asarray(s).ravel(); o = np.argsort(-s, kind='stable'); ss = s[o]; ends = np.r_[ss[1:] != ss[:-1], True]; return o, ends

def wap_tied(y, prepped, w):
    o, ends = prepped; yw = (y[o] * w[o]); ww = w[o]; tp = np.cumsum(yw)[ends]; n = np.cumsum(ww)[ends]; tot = yw.sum()
    if tot <= 0: return float('nan')
    rec = tp / tot; prec = tp / np.maximum(n, 1e-12); return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
