"""Candidate B graph generation: identical to scripts/transaction_graph_generator.py except that
degree pairs are re-assigned so that organization accounts (business_type == 'O') draw from the top 35% of
the degree distribution (seeded, sum-preserving permutation). Rationale: J&J (2025) report a thicker degree tail
for organizations. Compatibility shims: fractions.gcd, and random.sample on sets (sorted first), as for Candidate A.
"""
import sys, os, math, fractions, random, json, csv
fractions.gcd = math.gcd
_orig = random.sample
def _sample(pop, k, *a, **kw):
    if isinstance(pop, (set, frozenset)):
        pop = sorted(pop)
    return _orig(pop, k, *a, **kw)
random.sample = _sample

script = os.path.abspath(sys.argv[1]); conf_path = sys.argv[2]
sys.path.insert(0, os.path.dirname(script))
sys.argv = [script, conf_path]

def typed_degrees(pair):
    in_deg, out_deg = pair
    n = len(in_deg)
    conf = json.load(open(conf_path))
    acct_file = os.path.join(conf["input"]["directory"], conf["input"]["accounts"])
    org_ids, aid = [], 0
    for r in csv.DictReader(open(acct_file)):
        for _ in range(int(r["count"])):
            if r["business_type"] == "O":
                org_ids.append(aid)
            aid += 1
    assert aid == n, (aid, n)
    rng = random.Random(conf["general"]["random_seed"] * 7919 + 13)
    order = sorted(range(n), key=lambda i: (in_deg[i] + out_deg[i], i))
    heavy = order[int(0.65 * n):]
    chosen = rng.sample(heavy, len(org_ids))
    chosen_set = set(chosen); orgset = set(org_ids)
    rest = [i for i in range(n) if i not in chosen_set]
    rng.shuffle(rest)
    non_org = [i for i in range(n) if i not in orgset]
    new_in, new_out = [0] * n, [0] * n
    for a, s in zip(org_ids, chosen):
        new_in[a], new_out[a] = in_deg[s], out_deg[s]
    for a, s in zip(non_org, rest):
        new_in[a], new_out[a] = in_deg[s], out_deg[s]
    assert sum(new_in) == sum(in_deg) and sum(new_out) == sum(out_deg)
    return new_in, new_out

src = open(script).read()
needle = "in_deg, out_deg = get_degrees(deg_file, self.num_accounts)"
assert src.count(needle) == 1
src = src.replace(needle, "in_deg, out_deg = _typed_degrees(get_degrees(deg_file, self.num_accounts))")
g = {"__name__": "__main__", "__file__": script, "_typed_degrees": typed_degrees}
exec(compile(src, script, "exec"), g)
