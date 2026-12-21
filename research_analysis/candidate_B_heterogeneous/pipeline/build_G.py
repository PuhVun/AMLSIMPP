"""Build G-features for all cutoffs/seeds. Resumable (one npy per cutoff)."""
import sys, os, time, numpy as np
import build_B as B, graph_features as G
from create_temporal_splits import get_weekly_cutoffs
OUT = B.OUT; BUDGET = float(os.environ.get('BUDGET', '1e9')); t0 = time.time()
for sd in [int(x) for x in sys.argv[1:]] or [0, 1, 2]:
    tc, step, o, d, amt, sar = B.load(sd); hid = np.where(tc < 2)[0]; od = f'{OUT}/seed_{sd}/gparts'; os.makedirs(od, exist_ok=True)
    cuts = sorted(set(get_weekly_cutoffs(7)) | set(get_weekly_cutoffs(14)) | set(get_weekly_cutoffs(30))); capped = 0
    for c in cuts:
        f = f'{od}/c{c}.npy'
        if os.path.exists(f): continue
        X, cap = G.graph_features_at(c, tc, step, o, d, amt, hid); np.save(f, X); capped += cap
        if time.time() - t0 > BUDGET: print('PAUSED', sd, c); sys.exit(3)
    X = np.stack([np.load(f'{od}/c{c}.npy') for c in cuts]); np.savez_compressed(f'{OUT}/seed_{sd}/gfeatures.npz', cutoffs=np.array(cuts), names=np.array(G.names()), X=X, home_ids=hid)
    print('seed', sd, 'built', X.shape, 'capped_total', capped, flush=True)
