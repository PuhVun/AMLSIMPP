"""Graph/pattern features for Candidate B (G-features). Use ONLY observable transactions (>=1 home endpoint) with step <= cutoff.
Never uses is_sar / alert ids / prior_sar_count. Windows end at the cutoff. Time ties: cycles need strictly increasing days; relay paths allow same-day (t2 >= t1)."""
import numpy as np, pandas as pd
WS = (7, 14, 30)
def names():
    n = []
    for w in WS: n += [f'g_dist_in_{w}', f'g_dist_out_{w}', f'g_cv_in_{w}', f'g_cv_out_{w}', f'g_mutual_cp_{w}', f'g_dcp_change_{w}', f'g_flow_logratio_{w}']
    for w in (14, 30): n += [f'g_relay_out_{w}', f'g_relay_in_{w}', f'g_relay_partners_{w}', f'g_relay_roundtrip_{w}']
    n += [f'g_cyc{k}_30' for k in (2, 3, 4, 5)]
    base = ['deg_all', 'cnt30', 'din30', 'dout30', 'logamt_out30']
    for b in base:
        for side in ('in', 'out'):
            for agg in ('mean', 'max'): n.append(f'g_nb_{side}_{agg}_{b}')
    return n
def _distinct_per_node(own, other, N):
    k = np.unique(own.astype(np.int64) * N + other); return np.bincount(k // N, minlength=N).astype(np.float64)
def _moments(own, a, N):
    n = np.bincount(own, minlength=N).astype(float); s = np.bincount(own, weights=a, minlength=N); q = np.bincount(own, weights=a * a, minlength=N)
    m = s / np.maximum(n, 1); var = np.maximum(q / np.maximum(n, 1) - m * m, 0); return n, s, np.where(n >= 2, np.sqrt(var) / np.maximum(m, 1e-9), 0.0)
def _cycles(src, dst, t, N, cap=4000):
    o = np.lexsort((t, src)); src, dst, t = src[o], dst[o], t[o]
    starts = np.searchsorted(src, np.arange(N + 1)); cnt = np.zeros((4, N)); capped = 0
    sl, dl, tl = src.tolist(), dst.tolist(), t.tolist(); st = starts.tolist()
    for i in range(len(sl)):
        a, b, t0 = sl[i], dl[i], tl[i]
        if b == a: continue
        budget = [cap]; stack = [(b, t0, (a, b))]
        while stack:
            u, tp, path = stack.pop()
            for j in range(st[u], st[u + 1]):
                if tl[j] <= tp: continue
                v = dl[j]
                if v == a:
                    L = len(path)          # edges in cycle = len(path) (a..u) path has nodes; closing edge adds one
                    if 2 <= L <= 5:
                        for x in path: cnt[L - 2, x] += 1
                elif len(path) < 5 and v not in path:
                    budget[0] -= 1
                    if budget[0] <= 0: capped += 1; stack.clear(); break
                    stack.append((v, tl[j], path + (v,)))
    return cnt, capped
def graph_features_at(c, tc, step, o, d, amt, home_ids):
    N = len(tc); hi = np.searchsorted(step, c, 'right'); s, oo, dd, aa = step[:hi], o[:hi], d[:hi], amt[:hi]
    obs = (tc[oo] < 2) | (tc[dd] < 2); s, oo, dd, aa = s[obs], oo[obs], dd[obs], aa[obs]
    cols = []
    cur = {}
    for w in WS:
        m = s > c - w; ow, dw, aw = oo[m], dd[m], aa[m]
        din = _distinct_per_node(dw, ow, N); dout = _distinct_per_node(ow, dw, N)
        _, sin, cvin = _moments(dw, aw, N); _, sout, cvout = _moments(ow, aw, N)
        k = np.unique(ow.astype(np.int64) * N + dw); kr = (k % N) * N + k // N; mut = np.intersect1d(k, kr); mutual = np.bincount(mut // N, minlength=N).astype(float)
        both = np.concatenate([ow, dw]); oth = np.concatenate([dw, ow]); dtot = _distinct_per_node(both, oth, N)
        m2 = (s > c - 2 * w) & (s <= c - w); b2 = np.concatenate([oo[m2], dd[m2]]); o2 = np.concatenate([dd[m2], oo[m2]]); dprev = _distinct_per_node(b2, o2, N)
        cols += [din, dout, cvin, cvout, mutual, dtot - dprev, np.log1p(sout) - np.log1p(sin)]
        if w == 30: cur = dict(cnt30=np.bincount(ow, minlength=N) + np.bincount(dw, minlength=N), din=din, dout=dout, lo=np.log1p(sout))
    for w in (14, 30):
        m = s > c - w; ow, dw, tw = oo[m], dd[m], s[m]; e1 = (tc[ow] < 2) & (tc[dw] == 2); e2 = (tc[ow] == 2) & (tc[dw] < 2)
        z = np.zeros(N)
        if e1.any() and e2.any():
            A = pd.DataFrame(dict(a=ow[e1], x=dw[e1], t1=tw[e1])); B = pd.DataFrame(dict(x=ow[e2], b=dw[e2], t2=tw[e2])); P = A.merge(B, on='x'); P = P[P.t2 >= P.t1]
            ro = np.bincount(P.a.values, minlength=N).astype(float); ri = np.bincount(P.b.values, minlength=N).astype(float)
            rt = np.bincount(P.a.values[P.a.values == P.b.values], minlength=N).astype(float); Q = P[P.a != P.b]; part = _distinct_per_node(Q.a.values, Q.b.values, N)
            cols += [ro, ri, part, rt]
        else: cols += [z, z, z, z]
    m = s > c - 30; ow, dw, tw = oo[m], dd[m], s[m]; k = np.unique(np.stack([ow, dw, tw]).astype(np.int64), axis=1)
    cyc, capped = _cycles(k[0].astype(np.int64), k[1].astype(np.int64), k[2].astype(np.int64), N)
    cols += [cyc[i] for i in range(4)]
    # neighbour aggregates on cumulative unique directed adjacency
    ku = np.unique(oo.astype(np.int64) * N + dd); es, ed = ku // N, ku % N
    dall = _distinct_per_node(np.concatenate([es, ed]), np.concatenate([ed, es]), N)
    Bv = [dall, cur['cnt30'].astype(float), cur['din'], cur['dout'], cur['lo']]
    for bv in Bv:
        for side in ('in', 'out'):
            own, nb = (ed, es) if side == 'in' else (es, ed); n = np.bincount(own, minlength=N).astype(float)
            mean = np.bincount(own, weights=bv[nb], minlength=N) / np.maximum(n, 1); mx = np.zeros(N); np.maximum.at(mx, own, bv[nb]); cols += [mean, mx]
    X = np.stack([x[home_ids] for x in cols], axis=1).astype(np.float32); return X, capped
