"""Why does each plan fail? Splits the failures on the 2000 test scenarios (seed 99, as in optimize.py)
into the two failure causes of the model (crosswind above the limit, or no lift-off before the edge)
and by wind class and direction, and reports the run length and the margin to the edge of the
successful take-offs. Reads results.json, writes failure_breakdown.json (about 1 min).
Usage: python3 failure_breakdown.py
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import optimize as o

CLASSES, DIRS = ('light', 'medium', 'strong'), ('head-on', 'NE', 'SE')


def detail(args):
    kind, x, s = args
    W0, phi, e, ph, err = s
    xx = np.array([o.heading(x, W0, phi + err), x[3], 0.0]) if kind == 'rule' else np.asarray(x, float)
    d, fail, c = o.one((xx, s))
    cross = abs(W0 * np.sin(np.radians(phi - xx[0]))) > o.CROSS_MAX
    cat = 0 if W0 < 5 else 1 if W0 < 10 else 2
    dirc = 0 if abs(phi) < 20 else (1 if phi < 0 else 2)
    return float(fail), float(fail and cross), float(fail and not cross), cat, dirc, d, xx[1]


if __name__ == '__main__':
    R = json.load(open(os.path.join(HERE, 'results.json')))['comparison']
    te = o.make_scenarios(2000, 99)
    out = {}
    with Pool() as pool:
        for k, v in R.items():
            kind = 'rule' if k == 'decision_rule' else 'fixed'
            r = np.array(pool.map(detail, [(kind, v['x'], s) for s in te], chunksize=20))
            f, cr, rw, cat, dirc, d, s0 = r.T
            ok = f == 0
            cells = {}
            for ci, cn in enumerate(CLASSES):
                for di, dn in enumerate(DIRS):
                    m = (cat == ci) & (dirc == di)
                    if m.sum(): cells['%s %s' % (cn, dn)] = dict(n=int(m.sum()), P_fail=float(f[m].mean()))
            out[k] = dict(P_fail=float(f.mean()), P_fail_crosswind=float(cr.mean()), P_fail_runway=float(rw.mean()),
                          cells=cells, d_success_mean=float(d[ok].mean()), d_success_p95=float(np.percentile(d[ok], 95)),
                          d_success_max=float(d[ok].max()), margin_mean=float((s0[ok] - d[ok]).mean()))
            q = out[k]
            print('%-18s fail %.1f%% = crosswind %.1f%% + runway %.1f%%; longest run %.2f m, margin %.2f m'
                  % (k, 100*q['P_fail'], 100*q['P_fail_crosswind'], 100*q['P_fail_runway'], q['d_success_max'], q['margin_mean']))
            for cn, c in cells.items():
                if c['P_fail'] > 0: print('    %-15s n=%4d fail %5.1f%%' % (cn, c['n'], 100*c['P_fail']))
    json.dump(out, open(os.path.join(HERE, 'failure_breakdown.json'), 'w'), indent=1)
    print('wrote failure_breakdown.json')
