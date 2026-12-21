"""Independent audit of G-features (slow, separately written reference implementation)."""
import sys, random, numpy as np
from collections import defaultdict
import build_B as B, graph_features as G
ok = True
def check(n, c, e=''):
    global ok; ok &= bool(c); print(('PASS ' if c else 'FAIL ') + n, e, flush=True)
def ref_cycles(edges, N):
    """edges: list of (src,dst,t) unique. recursive enumeration of time-increasing simple cycles of 2..5 edges counted once from earliest edge."""
    out = defaultdict(list)
    for s, d, t in edges: out[s].append((d, t))
    cnt = np.zeros((4, N))
    def rec(start, node, tprev, path):
        for v, t in out[node]:
            if t <= tprev: continue
            if v == start:
                if len(path) >= 2:
                    for x in path: cnt[len(path) - 2, x] += 1
            elif v not in path and len(path) < 5: rec(start, v, t, path + [v])
    for s, d, t in edges:
        if s != d: rec(s, d, t, [s, d])
    return cnt
for sd in [int(x) for x in sys.argv[1:]] or [0, 1, 2]:
    tc, step, o, d, amt, sar = B.load(sd); hid = np.where(tc < 2)[0]; N = len(tc); nm = G.names(); rng = random.Random(sd)
    rows = [(int(s), int(a), int(b), float(m)) for s, a, b, m in zip(step, o, d, amt) if tc[a] < 2 or tc[b] < 2]
    for c in (120, 380, 650):
        X, cap = G.graph_features_at(c, tc, step, o, d, amt, hid); R = [r for r in rows if r[0] <= c]
        # cycles
        w = sorted({(a, b, s) for s, a, b, m in R if s > c - 30}); rc = ref_cycles(w, N)
        got = np.stack([X[:, nm.index(f'g_cyc{k}_30')] for k in (2, 3, 4, 5)])
        check(f's{sd} c={c} cycles 2..5 match reference (membership counts for home nodes)', np.allclose(got, rc[:, hid]), f'ref totals={rc[:, hid].sum(1)} capped={cap}')
        bad = 0; n = 0
        for a in rng.sample(list(hid), 40):
            i = list(hid).index(a); exp = {}
            for W in G.WS:
                win = [r for r in R if r[0] > c - W]; ins = [r for r in win if r[2] == a]; outs = [r for r in win if r[1] == a]
                exp[f'g_dist_in_{W}'] = len({r[1] for r in ins}); exp[f'g_dist_out_{W}'] = len({r[2] for r in outs})
                cv = lambda v: (np.std(v) / np.mean(v)) if len(v) >= 2 and np.mean(v) > 1e-9 else 0.0
                exp[f'g_cv_in_{W}'] = cv([r[3] for r in ins]); exp[f'g_cv_out_{W}'] = cv([r[3] for r in outs])
                exp[f'g_mutual_cp_{W}'] = len({r[1] for r in ins} & {r[2] for r in outs})
                prev = [r for r in R if c - 2 * W < r[0] <= c - W]
                tot = lambda L: len({r[1] for r in L if r[2] == a} | {r[2] for r in L if r[1] == a})
                exp[f'g_dcp_change_{W}'] = tot(win) - tot(prev)
                exp[f'g_flow_logratio_{W}'] = np.log1p(sum(r[3] for r in outs)) - np.log1p(sum(r[3] for r in ins))
            for W in (14, 30):
                win = [r for r in R if r[0] > c - W]; ro = ri = rt = 0; part = set()
                for r1 in win:
                    if tc[r1[2]] != 2 or tc[r1[1]] >= 2: continue
                    for r2 in win:
                        if r2[1] == r1[2] and tc[r2[2]] < 2 and r2[0] >= r1[0]:
                            if r1[1] == a: ro += 1; rt += (r2[2] == a); part |= ({r2[2]} if r2[2] != a else set())
                            if r2[2] == a: ri += 1
                exp[f'g_relay_out_{W}'] = ro; exp[f'g_relay_in_{W}'] = ri; exp[f'g_relay_roundtrip_{W}'] = rt; exp[f'g_relay_partners_{W}'] = len(part)
            for k, v in exp.items():
                n += 1
                if abs(float(X[i, nm.index(k)]) - v) > 1e-3 * max(1, abs(v)): bad += 1; print('  mismatch', a, k, X[i, nm.index(k)], v)
        check(f's{sd} c={c} brute-force G-features (40 accounts, {n} values)', bad == 0, f'mismatches={bad}')
    # neighbour aggregates (deg_all and cnt30) on cumulative unique directed adjacency
    c = 380; Xn, _ = G.graph_features_at(c, tc, step, o, d, amt, hid); R = [r for r in rows if r[0] <= c]; E = {(a, b) for _, a, b, _ in R}
    nb = defaultdict(set)
    for a, b in E: nb[a].add(b); nb[b].add(a)
    deg = lambda v: len(nb[v]); cnt30 = lambda v: sum(1 for r in R if r[0] > c - 30 and (r[1] == v or r[2] == v)); bad = 0
    for a in rng.sample(list(hid), 30):
        i = list(hid).index(a); ins = [x for x, y in E if y == a]; outs = [y for x, y in E if x == a]
        for side, L in (('in', ins), ('out', outs)):
            for b, f in (('deg_all', deg), ('cnt30', cnt30)):
                v = [f(x) for x in L]; em = float(np.mean(v)) if v else 0.0; ex = float(max(v)) if v else 0.0
                if abs(Xn[i, nm.index(f'g_nb_{side}_mean_{b}')] - em) > 1e-3 * max(1, em) or abs(Xn[i, nm.index(f'g_nb_{side}_max_{b}')] - ex) > 1e-3 * max(1, ex): bad += 1
    check(f's{sd} neighbour aggregates (30 accounts x 8 values)', bad == 0, f'mismatches={bad}')
    c = 380; X0, _ = G.graph_features_at(c, tc, step, o, d, amt, hid); fut = step > c; a2 = amt.copy(); a2[fut] = a2[fut][::-1] * 3; o2 = o.copy(); o2[fut] = np.roll(o2[fut], 7)
    X1, _ = G.graph_features_at(c, tc, step, o2, d, a2, hid); check(f's{sd} G-features invariant to scrambled future transactions', np.allclose(X0, X1))
print('ALL PASS' if ok else 'SOME FAILED'); sys.exit(0 if ok else 1)
