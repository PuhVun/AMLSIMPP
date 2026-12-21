import sys, math, fractions, random, runpy
fractions.gcd = math.gcd
_orig = random.sample
def _sample(pop, k, *a, **kw):
    if isinstance(pop, (set, frozenset)):
        pop = sorted(pop)
    return _orig(pop, k, *a, **kw)
random.sample = _sample
import os; script = sys.argv[1]; sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
