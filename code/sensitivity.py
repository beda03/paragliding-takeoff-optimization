"""Sensitivity analysis of the decision rule.

For each setting one assumption is changed, the decision rule (a, b, W_ref, s0) is
re-optimized with CMA-ES on 1000 scenarios and tested on 2000 fresh ones. The rule found
under the base assumptions (results.json) is also tested under the changed assumption,
to show how much is lost if the assumption is wrong.
Writes sensitivity.json. Run after optimize.py. Takes about 4 minutes.
"""
import json, os, sys, time
import numpy as np, cma
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim, optimize as o

BASE = dict(slope=13.0, kw=sim.P['kw'], runway=sim.L_RUN, cross=o.CROSS_MAX, lam=o.LAM, eps=o.EPS, cats=(.45, .40, .15))
SETTINGS = [
    ('base', {}),
    ('slope 10 deg', dict(slope=10.0)), ('slope 16 deg', dict(slope=16.0)),
    ('runway 6 m', dict(runway=6.0)), ('runway 8 m', dict(runway=8.0)), ('runway 12 m', dict(runway=12.0)),
    ('kw 0.4', dict(kw=0.4)), ('kw 0.7', dict(kw=0.7)),
    ('crosswind limit 4 m/s', dict(cross=4.0)), ('crosswind limit 6 m/s', dict(cross=6.0)),
    ('lambda 0.25', dict(lam=0.25)), ('lambda 1.0', dict(lam=1.0)),
    ('eps 2%', dict(eps=0.02)), ('eps 10%', dict(eps=0.10)),
    ('calm mix 65/30/5', dict(cats=(.65, .30, .05))), ('windy mix 25/45/30', dict(cats=(.25, .45, .30))),
]


def apply(s):
    """Set the assumptions in this process (main and every pool worker)."""
    sim.BETA = np.radians(s['slope']); sim.P['kw'] = s['kw']; sim.L_RUN = s['runway']
    o.CROSS_MAX = s['cross']; o.LAM = s['lam']; o.EPS = s['eps']
    o.RUB[3] = s['runway']; o.UB[1] = s['runway']


def main():
    base_rule = np.array(json.load(open(os.path.join(HERE, 'results.json')))['comparison']['decision_rule']['x'])
    out = []
    for name, ov in SETTINGS:
        t0 = time.time(); s = dict(BASE, **ov); apply(s)
        o.SC = o.make_scenarios(o.NS, 1, cats=s['cats']); te = o.make_scenarios(2000, 99, cats=s['cats'])
        with Pool(initializer=apply, initargs=(s,)) as pool:
            o.pool = pool
            es = cma.CMAEvolutionStrategy([10., .5, 8., min(8., s['runway'])], 4.,
                                          dict(bounds=[list(o.RLB), list(o.RUB)], popsize=10, maxiter=40, verbose=-9, seed=3))
            while not es.stop():
                X = es.ask(); es.tell(X, [o.J_rule(np.array(x)) for x in X])
            p = np.clip(es.result.xbest, o.RLB, o.RUB)
            d, pf, c = o.evaluate_rule(p, te)
            bp = np.clip(base_rule, o.RLB, o.RUB); bd, bpf, bc = o.evaluate_rule(bp, te)
        r = dict(setting=name, rule=dict(zip(('a', 'b', 'W_ref', 's0'), map(float, p))), J=float(es.result.fbest),
                 test=dict(E_d=d, P_fail=pf, E_c=c), base_rule_test=dict(E_d=bd, P_fail=bpf, E_c=bc))
        out.append(r)
        print('%-24s a=%+5.1f b=%.2f Wref=%5.1f s0=%4.1f | E_d %.2f m  P_fail %5.1f%% | base rule: E_d %.2f m  P_fail %5.1f%%  (%.0fs)'
              % (name, *p, d, 100*pf, bd, 100*bpf, time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(HERE, 'sensitivity.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
