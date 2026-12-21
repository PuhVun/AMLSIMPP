"""Typed temporal graph data for Candidate B. All inputs use steps <= cutoff only. ext->ext edges dropped."""
import sys, os, numpy as np
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/pipeline')
import build_B as B
from common import prep
K = 8  # snapshots
class GraphData:
    def __init__(self, sd, cutoffs, train_cutoffs):
        self.sd = sd; tc, step, o, d, amt, sar = B.load(sd); self.tc = tc; N = len(tc); self.N = N
        self.names = B.feature_names(); self.step, self.o, self.d, self.amt = step, o, d, amt
        obs = (tc[o] < 2) | (tc[d] < 2); self.obs = obs
        ends = sorted({int(c) - 7 * k for c in cutoffs for k in range(K)}); self.ends = ends; self.eidx = {e: i for i, e in enumerate(ends)}
        # standardisation statistics from TRAIN cutoffs' home rows only
        rows = np.concatenate([prep(B.features_at(max(int(c), 0), tc, step, o, d, amt)[1].astype(np.float32), self.names) for c in train_cutoffs])
        self.mu = rows.mean(0).astype(np.float32); self.sdv = (rows.std(0) + 1e-6).astype(np.float32); del rows
        F = len(self.names); self.F = F + 3
        oh = np.zeros((N + 1, 3), np.float32); oh[np.arange(N), tc] = 1
        X = np.zeros((len(ends), N + 1, F + 3), np.float32)   # as-of features (all nodes) + type one-hot; cutoff<0 -> empty history
        for i, e in enumerate(ends):
            _, f = B.features_at(max(e, 0), tc, step, o, d, amt, all_nodes=True)
            X[i, :N, :F] = (prep(f.astype(np.float32), self.names) - self.mu) / self.sdv; X[i, :, F:] = oh
        self.X = X
        # weekly edges (e-7, e] and cumulative edges <= c (unique directed pairs)
        def uniq(mask):
            k = np.unique(o[mask].astype(np.int64) * N + d[mask]); return (k // N).astype(np.int32), (k % N).astype(np.int32)
        self.week = {e: uniq(obs & (step > e - 7) & (step <= e)) for e in ends}
        self.cum = {int(c): uniq(obs & (step <= c)) for c in cutoffs}
        self.Ew = max(len(v[0]) for v in self.week.values()); self.Ec = max(len(v[0]) for v in self.cum.values())
        self.ntype = np.concatenate([tc.astype(np.int32), [0]])  # dummy node N has type 0, isolated
        self.home = np.where(tc < 2)[0]
    @staticmethod
    def pad(src, dst, E, dummy):
        n = len(src); s = np.full(E, dummy, np.int32); t = np.full(E, dummy, np.int32); s[:n] = src; t[:n] = dst; return s, t
    def edges_cum(self, c, shuffle_rng=None):
        s, t = self.cum[int(c)]
        if shuffle_rng is not None: t = t[shuffle_rng.permutation(len(t))]   # C1: degree-preserving rewiring
        return self.pad(s, t, self.Ec, self.N)
    def edges_week(self, e, shuffle_rng=None):
        s, t = self.week[e]
        if shuffle_rng is not None: t = t[shuffle_rng.permutation(len(t))]
        return self.pad(s, t, self.Ew, self.N)
