"""JAX implementations of Os, Hs, Ot, Ht (see PROTOCOL_PREREGISTERED.md section 3)."""
import jax, jax.numpy as jnp, numpy as np
from jax.ops import segment_sum
def glorot(key, shape): lim = np.sqrt(6.0 / (shape[-2] + shape[-1])); return jax.random.uniform(key, shape, minval=-lim, maxval=lim)
def seg_mean(vals, idx, valid, n):
    s = segment_sum(vals * valid[:, None], idx, n); c = segment_sum(valid, idx, n); return s / jnp.maximum(c, 1.0)[:, None]
def init_gnn(key, F, d, hetero, layers=2):
    ks = iter(jax.random.split(key, 64)); p = {}
    p['inp'] = glorot(next(ks), (3, F, d)) if hetero else glorot(next(ks), (F, d))
    p['inb'] = jnp.zeros((3, d)) if hetero else jnp.zeros(d)
    for l in range(layers):
        if hetero: p[f'self{l}'] = glorot(next(ks), (3, d, d)); p[f'rel{l}'] = glorot(next(ks), (6, d, d))
        else: p[f'self{l}'] = glorot(next(ks), (d, d)); p[f'in{l}'] = glorot(next(ks), (d, d)); p[f'out{l}'] = glorot(next(ks), (d, d))
        p[f'b{l}'] = jnp.zeros(d)
    return p
def gnn_apply(p, x, ntype, src, dst, hetero, layers=2):
    n = x.shape[0]; valid = (src < n - 1).astype(jnp.float32)  # dummy node = n-1
    onehot = jax.nn.one_hot(ntype, 3)
    if hetero: h = jnp.einsum('nf,tfd->ntd', x, p['inp']); h = jax.nn.relu(jnp.einsum('ntd,nt->nd', h + p['inb'][None], onehot))
    else: h = jax.nn.relu(x @ p['inp'] + p['inb'])
    for l in range(layers):
        if hetero:
            out = jnp.einsum('ntd,nt->nd', jnp.einsum('nd,tde->nte', h, p[f'self{l}']), onehot)
            for dr in range(2):
                own, peer = (dst, src) if dr == 0 else (src, dst)   # dr=0: incoming messages (peer->own)
                for t in range(3):
                    m = valid * (ntype[peer] == t).astype(jnp.float32); out = out + seg_mean(h[peer], own, m, n) @ p[f'rel{l}'][dr * 3 + t]
        else:
            out = h @ p[f'self{l}'] + seg_mean(h[src], dst, valid, n) @ p[f'in{l}'] + seg_mean(h[dst], src, valid, n) @ p[f'out{l}']
        h = jax.nn.relu(out + p[f'b{l}'])
    return h
def init_gru(key, d):
    k1, k2 = jax.random.split(key); return dict(Wx=glorot(k1, (d, 3 * d)), Wh=glorot(k2, (d, 3 * d)), b=jnp.zeros(3 * d))
def gru(p, h, x):
    d = h.shape[-1]; gx = x @ p['Wx'] + p['b']; gh = h @ p['Wh']
    r = jax.nn.sigmoid(gx[:, :d] + gh[:, :d]); z = jax.nn.sigmoid(gx[:, d:2 * d] + gh[:, d:2 * d]); n = jnp.tanh(gx[:, 2 * d:] + r * gh[:, 2 * d:]); return (1 - z) * n + z * h
def init_model(key, F, d, hetero, temporal, mlp_only=False):
    ks = jax.random.split(key, 5); p = {'static': init_gnn(ks[0], F, d, hetero)}
    if temporal: p['snap'] = init_gnn(ks[1], F, d, hetero); p['gru'] = init_gru(ks[2], d)
    din = d * (2 if temporal else 1)
    p['h1'] = glorot(ks[3], (din, d)); p['hb1'] = jnp.zeros(d); p['h2'] = glorot(ks[4], (d, 1)); p['hb2'] = jnp.zeros(1)
    return p
def n_params(p): return int(sum(np.prod(v.shape) for v in jax.tree_util.tree_leaves(p)))
def forward(p, hetero, temporal, ntype, xc, ec, xs=None, es=None):
    """xc:(N+1,F) cumulative features; ec=(src,dst); xs:(K,N+1,F) as-of snapshot features (oldest first); es=(K,Ew) src,dst."""
    h = gnn_apply(p['static'], xc, ntype, ec[0], ec[1], hetero)
    if temporal:
        def step(hg, inp):
            x, s, t = inp; z = gnn_apply(p['snap'], x, ntype, s, t, hetero); return gru(p['gru'], hg, z), None
        hg, _ = jax.lax.scan(jax.checkpoint(step), jnp.zeros_like(h), (xs, es[0], es[1])); h = jnp.concatenate([h, hg], axis=-1)
    z = jax.nn.relu(h @ p['h1'] + p['hb1']); return (z @ p['h2'] + p['hb2'])[:, 0]
