"""usage: run_gnn.py SEED MODEL[Os|Hs|Ot|Ht] HORIZON [control: none|edge_shuffle|order_shuffle|no_edge] [--bench]
Selection on validation PR-AUC only; test scored once with the selected model. Controls reuse the hyper-parameters selected for the uncontrolled run."""
import sys, os, time, json, itertools, numpy as np
sys.path.insert(0, 'research_analysis/candidate_B_heterogeneous/models')
from common import *
import jax, jax.numpy as jnp, optax
from gnn import *
from graph_data import GraphData, K
sd, MODEL, H = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); CTRL = sys.argv[4] if len(sys.argv) > 4 and not sys.argv[4].startswith('--') else 'none'; BENCH = '--bench' in sys.argv
hetero, temporal = MODEL[0] == 'H', MODEL[1] == 't'
D, names, hid = load_tab(sd, H)
cut = {sp: [int(c) for c in D[sp][2]] for sp in D}; Y = {sp: D[sp][1] for sp in D}
allcut = sorted(set(sum(cut.values(), [])))
G = GraphData(sd, allcut, cut['train']); N = G.N; F = G.F
home = jnp.asarray(G.home); ntype = jnp.asarray(G.ntype)
Xd = jnp.asarray(G.X); G.X = None; import gc; gc.collect()   # type one-hot is part of the input for every model (homogeneous nets get type as a feature, not as separate weights)
rs = np.random.RandomState(1000 + sd)
def stack_edges(fn, keys):
    out = [fn(k) for k in keys]; return jnp.asarray(np.stack([o[0] for o in out])), jnp.asarray(np.stack([o[1] for o in out]))
shuf = (lambda: np.random.RandomState(7 + sd)) if CTRL == 'edge_shuffle' else (lambda: None)
if CTRL == 'no_edge':
    Ecs = jnp.full((len(allcut), G.Ec), N, jnp.int32); Ect = Ecs; Ews = jnp.full((len(G.ends), G.Ew), N, jnp.int32); Ewt = Ews
else:
    Ecs, Ect = stack_edges(lambda c: G.edges_cum(c, shuf()), allcut); Ews, Ewt = stack_edges(lambda e: G.edges_week(e, shuf()), G.ends)
cidx = {c: i for i, c in enumerate(allcut)}
order_perm = {c: np.random.RandomState(c + 31 * sd).permutation(K) for c in allcut}
def ex(c):
    ends = [c - 7 * k for k in range(K - 1, -1, -1)]
    if CTRL == 'order_shuffle': ends = [ends[j] for j in order_perm[c]]   # C2: snapshot order permuted (train and test)
    return jnp.asarray(G.eidx[c]), jnp.asarray(cidx[c]), jnp.asarray([G.eidx[e] for e in ends])
DATA = (Xd, Ecs, Ect, Ews, Ewt, ntype, home)   # passed as jit ARGUMENTS (closure constants get copied into every compiled executable)
def logits(p, data, ei, ci, ek):
    Xd_, Ecs_, Ect_, Ews_, Ewt_, nt_, home_ = data
    return forward(p, hetero, temporal, nt_, Xd_[ei], (Ecs_[ci], Ect_[ci]), Xd_[ek] if temporal else None, (Ews_[ek], Ewt_[ek]) if temporal else None)[home_]
@jax.jit
def predict(p, data, ei, ci, ek): return jax.nn.sigmoid(logits(p, data, ei, ci, ek))
def make_step(opt, pw):
    def loss_fn(p, data, ei, ci, ek, y):
        z = logits(p, data, ei, ci, ek); l = optax.sigmoid_binary_cross_entropy(z, y); return jnp.mean(l * (1 + (pw - 1) * y))
    @jax.jit
    def step(p, s, data, ei, ci, ek, y):
        l, g = jax.value_and_grad(loss_fn)(p, data, ei, ci, ek, y); u, s = opt.update(g, s, p); return optax.apply_updates(p, u), s, l
    return step
def scores(p, sp): return np.stack([np.asarray(predict(p, DATA, *ex(c))) for c in cut[sp]])
STEPS = 20; MAX_EP = 12; PATIENCE = 3
import pickle
BUDGET = float(os.environ.get('BUDGET', '1e9')); T_START = time.time()
os.makedirs(RES, exist_ok=True); tag = f'{MODEL}_{CTRL}' if CTRL != 'none' else MODEL
CK = f'{RES}/ckpt_{tag}_s{sd}_{H}d.pkl'
def new_run(d, lr, pw): 
    p = init_model(jax.random.PRNGKey(sd * 100), F, d, hetero, temporal); opt = optax.adam(lr); return dict(p=p, s=opt.init(p), ep=0, bv=-1.0, bp=None, bep=0, bad=0, rng=np.random.RandomState(sd).get_state(), npar=n_params(p), done=False)
def save(state): pickle.dump(jax.device_get(state), open(CK + '.tmp', 'wb')); os.replace(CK + '.tmp', CK)
if BENCH:
    t0 = time.time(); r = new_run(64, 3e-3, 10); opt = optax.adam(3e-3); step = make_step(opt, 10); rg = np.random.RandomState(0)
    for ep in range(2):
        t1 = time.time()
        for i in rg.permutation(len(cut['train']))[:STEPS]: r['p'], r['s'], l = step(r['p'], r['s'], DATA, *ex(cut['train'][i]), jnp.asarray(Y['train'][i], jnp.float32))
        print(' ep', ep, time.time() - t1, flush=True)
    sys.exit()
if CTRL == 'none' and H == 14: grid = list(itertools.product([32, 64], [3e-3], [1, 10]))
else:
    ref = json.load(open(f'{RES}/res_{MODEL}_s{sd}_14d.json')); grid = [(int(ref['grid_choice'][0]), ref['grid_choice'][1], ref['grid_choice'][2])]
state = pickle.load(open(CK, 'rb')) if os.path.exists(CK) else dict(gi=0, results=[], cur=None, secs=0.0)
while state['gi'] < len(grid):
    g = grid[state['gi']]; opt = optax.adam(g[1]); step = make_step(opt, g[2])
    if state['cur'] is None: state['cur'] = new_run(*g)
    c = state['cur']; c['p'] = jax.tree_util.tree_map(jnp.asarray, c['p']); c['s'] = jax.tree_util.tree_map(jnp.asarray, c['s'])
    rng = np.random.RandomState(); rng.set_state(c['rng'])
    while not c['done']:
        t0 = time.time()
        for i in rng.permutation(len(cut['train']))[:STEPS]:   # one 'epoch' = 20 random training cutoffs
            c['p'], c['s'], l = step(c['p'], c['s'], DATA, *ex(cut['train'][i]), jnp.asarray(Y['train'][i], jnp.float32))
        v = average_precision_score(Y['validation'].ravel(), scores(c['p'], 'validation').ravel()); c['ep'] += 1
        if v > c['bv']: c['bv'], c['bp'], c['bep'], c['bad'] = float(v), c['p'], c['ep'], 0
        else: c['bad'] += 1
        c['done'] = c['bad'] >= PATIENCE or c['ep'] >= MAX_EP; c['rng'] = rng.get_state()
        state['secs'] += time.time() - t0; save(state)
        if not c['done'] and time.time() - T_START > BUDGET: print(f'PAUSED {tag} s{sd} H{H} grid {state["gi"]} ep {c["ep"]}', flush=True); sys.exit(3)
    state['results'].append(dict(g=g, v=c['bv'], bep=c['bep'], p=c['bp'], npar=c['npar'])); state['gi'] += 1; state['cur'] = None; save(state)
b = max(state['results'], key=lambda r: r['v']); p = jax.tree_util.tree_map(jnp.asarray, b['p']); g = b['g']
sva = scores(p, 'validation'); thr = f1_threshold(Y['validation'], sva); ste = scores(p, 'test')
res = dict(model=tag, seed=sd, horizon=H, val_pr_auc=float(b['v']), grid_choice=list(map(float, g)), best_epoch=b['bep'], n_params=b['npar'], threshold=thr, grid_trace=[[list(map(float, r['g'])), r['v'], r['bep']] for r in state['results']], test=metrics(Y['test'], ste, thr), train_secs=state['secs'],
           protocol_note='epoch=20 random train cutoffs; max 12 epochs; patience 3; grid d{32,64} x lr 3e-3 x pos_weight{1,10}; other horizons/controls reuse the 14d choice')
np.savez_compressed(f'{RES}/scores_{tag}_s{sd}_{H}d.npz', test=ste.astype(np.float32), val=sva.astype(np.float32)); json.dump(res, open(f'{RES}/res_{tag}_s{sd}_{H}d.json', 'w'), indent=1); os.makedirs(RES + '/ckpt_done', exist_ok=True); os.replace(CK, f'{RES}/ckpt_done/' + os.path.basename(CK))
print(tag, sd, H, 'val', round(b['v'], 4), 'test PR-AUC', round(res['test']['pr_auc'], 4), 'base', round(res['test']['base_rate'], 5), 'params', b['npar'], f'{state["secs"]:.0f}s', flush=True)
