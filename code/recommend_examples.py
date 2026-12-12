"""Recommendation examples and seed-stability check used in the paper (Table V).

For three pilot-wing combinations and three wind conditions it runs recommend.py with
seeds 0-5, reports the seed-0 answer, the range of headings over the seeds, and the
failure risk of every chosen heading on 10 000 independent wind samples.
Writes recommend_examples.json (about 10 minutes on 10 cores).
"""
import json, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import recommend as r

CASES = [('Sky Gaia 3 L', 88), ('BGD Epic Freestyle 2 M', 82), ('Niviuk Hook 5 S (22)', 80)]
CONDS = [(2, -45), (6, 0), (10, -45)]
SEEDS = range(6)
GEAR = 13.5
WINGS = r.load_wings()


def job(a):
    wing, kg, W, phi, seed = a
    x = r.recommend(W, phi, wing, kg - GEAR, GEAR, seed=seed, wings=WINGS)
    true = r.assess(x['theta'], W, phi, WINGS[wing][0], kg, r.sim.L_RUN, r.samples(W, 10000, 777))[1]
    return dict(wing=wing, kg=kg, W=W, phi=phi, seed=seed, go=x['go'], theta=x['theta'], E_d=x['E_d'],
                P_fail=x['P_fail'], P_fail_upper=float(x['P_fail_upper']), safe_range=x['safe_range'],
                loading=x['loading'], true_risk=true)


if __name__ == '__main__':
    jobs = [(w, k, W, p, s) for w, k in CASES for W, p in CONDS for s in SEEDS]
    with Pool() as pool:
        runs = pool.map(job, jobs)
    out = []
    for w, k in CASES:
        for W, p in CONDS:
            rs = [x for x in runs if x['wing'] == w and x['W'] == W and x['phi'] == p]
            e = dict(rs[0])
            e['theta_seeds'] = [min(x['theta'] for x in rs), max(x['theta'] for x in rs)]
            e['go_all_seeds'] = all(x['go'] for x in rs)
            e['true_risk_seeds'] = [min(x['true_risk'] for x in rs), max(x['true_risk'] for x in rs)]
            go = [x for x in rs if x['go']]
            e['n_go_seeds'] = len(go)
            e['true_risk_go_seeds'] = [min(x['true_risk'] for x in go), max(x['true_risk'] for x in go)] if go else None
            e['seeds'] = [dict(seed=x['seed'], go=x['go'], theta=x['theta'], true_risk=x['true_risk']) for x in rs]
            out.append(e)
            print('%-24s %3d kg  W=%4.1f phi=%+4d  theta=%+d (seeds %+d..%+d)  run %.1f m  risk %.1f%% (UB %.1f%%), true %.1f-%.1f%%, go in %d/6 seeds'
                  % (w, k, W, p, e['theta'], *e['theta_seeds'], e['E_d'], 100 * e['P_fail'], 100 * e['P_fail_upper'],
                     100 * e['true_risk_seeds'][0], 100 * e['true_risk_seeds'][1], e['n_go_seeds']))
    json.dump(out, open(os.path.join(HERE, 'recommend_examples.json'), 'w'), indent=1)
    print('wrote recommend_examples.json')
