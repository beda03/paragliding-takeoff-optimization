"""Take-off optimization at Badem Agaci.

Two kinds of decision are optimized and compared:
  * fixed plan   x = (theta, s0, t): one heading for every condition (baseline)
  * decision rule p = (a, b, W_ref, s0): the pilot looks at the windsock just before
    launch and picks the heading from what they see,
        g = min(1, W / W_ref)
        theta = (1 - g) * a + g * b * phi_obs
    light wind (g~0): run along heading a (near the fall line, where the slope helps most);
    strong wind (g=1): face the wind (b~1), so the crosswind stays small.
    phi_obs = true wind heading + reading error N(0, SIG_OBS).
The launch delay t is dropped from the rule: with an unknown gust phase it has no value
(see the fixed-plan results, where t goes to 0).
"""
import os, sys, time, json, numpy as np, cma
from multiprocessing import Pool
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import sim
EPS, LAM, MU, NS = 0.05, 0.5, 0.05, 1000   # 160 was too few: P_fail moves in 0.6% steps and the optimizer fits sample noise
CROSS_MAX = 5.0          # m/s crosswind limit in real wind; was 1.0 m/s 'effective' (=1.0/kw, kw=0.202), now independent of the fitted kw
SIG_OBS = 10.0           # deg, pilot's error reading the wind heading before launch
BURN = 300               # AR(1) burn-in steps
LB = np.array([-60., 2., 0.]); UB = np.array([60., 10., 20.])            # fixed plan (theta, s0, t)
RLB = np.array([-30., 0., 2., 2.]); RUB = np.array([40., 1.5, 15., 10.])  # rule (a, b, W_ref, s0)
DIR_MIX = (.72, .20, .08)  # head-on, north-east, south-east

def ar1(W0, rng):
    # AR(1) gust noise; the first BURN steps are dropped so the noise is already
    # stationary at t=0 (otherwise e[0]=0 makes early launches look calmer)
    e = np.zeros(BURN + 900)
    for i in range(1, BURN + 900): e[i] = .97*e[i-1] + rng.normal(0, .12*W0**.5)
    return e[BURN:]

def make_scenarios(n, seed, mix=DIR_MIX, cats=(.45, .40, .15)):
    rng = np.random.default_rng(seed); sc = []
    for _ in range(n):
        c = rng.choice(3, p=list(cats))   # light, medium, strong wind
        W0 = [rng.uniform(.5,5), rng.uniform(5,10), rng.uniform(10,12.5)][c]
        u = rng.random(); phi = rng.normal(0,9) if u<mix[0] else rng.normal(-40,9) if u<mix[0]+mix[1] else rng.normal(40,9)
        e = ar1(W0, rng)
        ph = rng.uniform(0, 2*np.pi)   # gust-cycle phase is unknown to the pilot at t=0
        sc.append([W0, float(np.clip(phi,-75,75)), e, ph])
    err = np.random.default_rng(seed + 10_000).normal(0, SIG_OBS, n)   # separate stream: scenarios stay the same
    return [tuple(s + [er]) for s, er in zip(sc, err)]
SC = make_scenarios(NS, 1)

def one(args):
    x, (W0, phi, e, ph, _) = args
    th, s0, t = x
    amp = 0.0 if ph is None else .3     # ph=None: mean-value scenario without gust cycle
    ph = 0.0 if ph is None else ph
    Wf = lambda tau: max(0.0, W0*(1+amp*np.sin(2*np.pi*(t+tau)/20 + ph)) + e[min(899,int((t+tau)/.05))])
    d, vr = sim.run(th, s0, Wf, phi)
    cross = abs(W0*np.sin(np.radians(phi-th)))
    fail = (d != d) or d > s0 or cross > CROSS_MAX
    clear = 0.0 if fail else (s0-d)*(np.tan(sim.slope_along(th))+.1)
    return (s0 if d != d else d), fail, clear

def heading(p, W, phi_obs):
    a, b, Wr = p[:3]; g = min(1.0, W/Wr)
    return float(np.clip((1-g)*a + g*b*phi_obs, LB[0], UB[0]))

def one_rule(args):
    p, s = args
    W0, phi, _, _, err = s
    return one((np.array([heading(p, W0, phi + err), p[3], 0.0]), s))

pool = None
def _stats(r):
    d = np.array([a[0] for a in r]); f = np.array([a[1] for a in r]); c = np.array([a[2] for a in r])
    return d.mean(), f.mean(), c.mean()

def evaluate(x, sc=None):
    x = np.clip(x, LB, UB); sc = SC if sc is None else sc
    return _stats(pool.map(one, [(x, s) for s in sc], chunksize=20))

def evaluate_rule(p, sc=None):
    p = np.clip(p, RLB, RUB); sc = SC if sc is None else sc
    return _stats(pool.map(one_rule, [(p, s) for s in sc], chunksize=20))

def J(x):
    x = np.asarray(x, float); xc = np.clip(x, LB, UB)
    d, pf, c = evaluate(xc)
    # bound penalty is measured on the raw x (before it was clipped, so it was always 0)
    return d + MU*xc[2] - LAM*c + 200*max(0, pf-EPS) + 5*np.sum(np.abs(x-xc))

def J_rule(p):
    p = np.asarray(p, float); pc = np.clip(p, RLB, RUB)
    d, pf, c = evaluate_rule(pc)
    return d - LAM*c + 200*max(0, pf-EPS) + 5*np.sum(np.abs(p-pc))

def ci95(p, n, z=1.96):
    # two-sided 95% Wilson score interval; unlike the normal approximation it stays
    # inside [0, 1] and is reliable for failure rates close to zero
    c = (p + z*z/(2*n)) / (1 + z*z/n)
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [max(0.0, c - h), min(1.0, c + h)]

def run_methods(f, grid, x0, sigma0, lb, ub, fmt):
    res = {}; t0 = time.time(); best = (1e9, None)
    for x in grid:
        v = f(np.array(x, float))
        if v < best[0]: best = (v, list(x))
    res['grid'] = dict(J=best[0], x=best[1], evals=len(grid), sec=time.time()-t0); t1 = time.time()
    r = minimize(f, x0, method='Nelder-Mead', options=dict(xatol=.3, fatol=1e-2, maxfev=150))
    res['nelder_mead'] = dict(J=r.fun, x=list(np.clip(r.x, lb, ub)), evals=r.nfev, sec=time.time()-t1); t2 = time.time()
    es = cma.CMAEvolutionStrategy(x0, sigma0, dict(bounds=[list(lb), list(ub)], popsize=10, maxiter=40, verbose=-9, seed=3))
    nev = 0
    while not es.stop():
        X = es.ask(); es.tell(X, [f(np.array(x)) for x in X]); nev += len(X)
    res['cma_es'] = dict(J=es.result.fbest, x=list(es.result.xbest), evals=nev, sec=time.time()-t2)
    for k, v in res.items(): print('  %-11s J=%7.3f  x=%s  evals=%d' % (k, v['J'], fmt(v['x']), v['evals']), file=sys.stderr)
    return res

def best_heading_for(W, phi, s0, n=60, seed=5):
    """Per-condition check: the pilot knows the mean wind (W, phi) exactly; search theta directly."""
    rng = np.random.default_rng(seed)
    sc = [(W, phi, ar1(W, rng), rng.uniform(0, 2*np.pi), 0.0) for _ in range(n)]
    cand = []
    for th in range(-60, 61, 5):
        d, pf, c = evaluate(np.array([th, s0, 0.]), sc); cand.append((pf > EPS, pf if pf > EPS else d - LAM*c, th, pf))
    _, _, th, pf = min(cand)
    return th, pf

if __name__ == '__main__':
    pool = Pool(); out = {}
    r2 = lambda v: [round(float(z), 2) for z in v]
    # A) fixed plan (one heading for all conditions) - baseline
    print('fixed plan (theta, s0, t):', file=sys.stderr)
    g = [(th, s0, t) for th in range(-60, 61, 10) for s0 in (2, 4, 6, 8, 10) for t in (0, 5, 10, 15, 20)]
    out['fixed_plan'] = run_methods(J, g, [0., 6., 8.], 8., LB, UB, r2)
    # B) decision rule theta = (1-g)*a + g*b*phi_obs, g = min(1, W/W_ref)
    print('decision rule (a, b, W_ref, s0):', file=sys.stderr)
    g = [(a, b, Wr, s0) for a in (-10, 0, 10, 20, 30) for b in (0, .3, .6, .9, 1.2) for Wr in (4, 7, 10, 13) for s0 in (6, 8, 10)]
    out['decision_rule'] = run_methods(J_rule, g, [10., .5, 8., 8.], 4., RLB, RUB, r2)
    # C) value of stochastic solution: deterministic (mean-wind) plan evaluated on scenarios
    #    mean-value scenario: mean wind, head-on, no gust cycle, no noise
    mean_sc = [(np.mean([s[0] for s in SC]), 0.0, np.zeros(900), None, 0.0)]
    def Jd(x):
        xc = np.clip(x, LB, UB); d, _, c = evaluate(xc, mean_sc)
        return d + MU*xc[2] - LAM*c + 5*np.sum(np.abs(np.asarray(x)-xc))
    rd = minimize(Jd, [0., 6., 8.], method='Nelder-Mead', options=dict(maxfev=60))
    xd = np.clip(rd.x, LB, UB); xs = np.clip(out['fixed_plan']['cma_es']['x'], LB, UB)
    pr = np.clip(out['decision_rule']['cma_es']['x'], RLB, RUB)
    NT = 2000; te = make_scenarios(NT, 99)
    te_se = make_scenarios(NT, 98, mix=(.72, .08, .20))          # SE and NE shares swapped
    te_obs20 = [s[:4] + (2*s[4],) for s in te]                      # 20 deg reading error
    plans = {'deterministic_plan': ('plan', xd), 'stochastic_plan': ('plan', xs), 'decision_rule': ('rule', pr)}
    out['comparison'] = {}
    for k, (kind, x) in plans.items():
        ev = evaluate if kind == 'plan' else evaluate_rule
        d, pf, c = ev(x); dt, pft, ct = ev(x, te)
        out['comparison'][k] = dict(x=list(x), train=dict(E_d=d, P_fail=pf, P_fail_ci95=ci95(pf, NS), E_c=c),
                                    test=dict(E_d=dt, P_fail=pft, P_fail_ci95=ci95(pft, NT), E_c=ct),
                                    test_more_SE=dict(zip(('E_d', 'P_fail', 'E_c'), ev(x, te_se))))
        if kind == 'rule':
            out['comparison'][k]['test_20deg_reading_error'] = dict(zip(('E_d', 'P_fail', 'E_c'), ev(x, te_obs20)))
    # D) decision table: heading from the rule vs. best heading searched per condition
    table = []
    for W in (2, 4, 6, 8, 10, 12):
        for phi in (-60, -45, -30, -15, 0, 15, 30, 45, 60):
            th_b, pf_b = best_heading_for(W, phi, pr[3])
            table.append(dict(W=W, phi=phi, theta_rule=round(heading(pr, W, phi), 1), theta_best=th_b, P_fail_best=pf_b))
    out['decision_table'] = table
    print(json.dumps(out, indent=1, default=float)); json.dump(out, open(os.path.join(HERE, 'results.json'), 'w'), indent=1, default=float)
