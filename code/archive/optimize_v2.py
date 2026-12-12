import os, sys, time, json, numpy as np, cma
from multiprocessing import Pool
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sim
EPS, LAM, MU, NS = 0.05, 0.5, 0.05, 1000   # 160 was too few: P_fail moves in 0.6% steps and the optimizer fits sample noise
CROSS_MAX = 1.0          # m/s effective crosswind limit (kw-scaled)
LB = np.array([-60., 2., 0.]); UB = np.array([60., 10., 20.])

def make_scenarios(n, seed):
    rng = np.random.default_rng(seed); sc = []
    for _ in range(n):
        c = rng.choice(3, p=[.45,.40,.15])
        W0 = [rng.uniform(.5,5), rng.uniform(5,10), rng.uniform(10,12.5)][c]
        u = rng.random(); phi = rng.normal(0,9) if u<.72 else rng.normal(-40,9) if u<.92 else rng.normal(40,9)
        # AR(1) gust noise; the first BURN steps are dropped so the noise is already
        # stationary at t=0 (otherwise e[0]=0 makes early launches look calmer)
        e = np.zeros(BURN + 900)
        for i in range(1, BURN + 900): e[i] = .97*e[i-1] + rng.normal(0, .12*W0**.5)
        ph = rng.uniform(0, 2*np.pi)   # gust-cycle phase is unknown to the pilot at t=0
        sc.append((W0, float(np.clip(phi,-75,75)), e[BURN:], ph))
    return sc
BURN = 300
SC = make_scenarios(NS, 1)

def one(args):
    x, (W0, phi, e, ph) = args
    th, s0, t = x
    amp = 0.0 if ph is None else .3     # ph=None: mean-value scenario without gust cycle
    ph = 0.0 if ph is None else ph
    Wf = lambda tau: max(0.0, W0*(1+amp*np.sin(2*np.pi*(t+tau)/20 + ph)) + e[min(899,int((t+tau)/.05))])
    d, vr = sim.run(th, s0, Wf, phi)
    cross = abs(sim.P['kw']*W0*np.sin(np.radians(phi-th)))
    fail = (d != d) or d > s0 or cross > CROSS_MAX
    clear = 0.0 if fail else (s0-d)*(np.tan(sim.slope_along(th))+.1)
    return (s0 if d != d else d), fail, clear

pool = None
def evaluate(x, sc=None):
    x = np.clip(x, LB, UB); sc = SC if sc is None else sc
    r = pool.map(one, [(x, s) for s in sc], chunksize=20)
    d = np.array([a[0] for a in r]); f = np.array([a[1] for a in r]); c = np.array([a[2] for a in r])
    return d.mean(), f.mean(), c.mean()

def J(x):
    x = np.asarray(x, float); xc = np.clip(x, LB, UB)
    d, pf, c = evaluate(xc)
    # bound penalty is measured on the raw x (before it was clipped, so it was always 0)
    return d + MU*xc[2] - LAM*c + 200*max(0, pf-EPS) + 5*np.sum(np.abs(x-xc))

def ci95(p, n):
    return [max(0.0, p - 1.96*np.sqrt(p*(1-p)/n)), min(1.0, p + 1.96*np.sqrt(p*(1-p)/n))]

if __name__ == '__main__':
    pool = Pool(); out = {}
    t0 = time.time()
    # 1) grid
    best = (1e9, None); n = 0
    for th in range(-60, 61, 10):
        for s0 in (2, 4, 6, 8, 10):
            for t in (0, 5, 10, 15, 20):
                v = J(np.array([th, s0, t], float)); n += 1
                if v < best[0]: best = (v, [th, s0, t])
    out['grid'] = dict(J=best[0], x=best[1], evals=n, sec=time.time()-t0); t1 = time.time()
    # 2) Nelder-Mead
    r = minimize(J, [0., 6., 8.], method='Nelder-Mead', options=dict(xatol=.3, fatol=1e-2, maxfev=120))
    out['nelder_mead'] = dict(J=r.fun, x=list(np.clip(r.x, LB, UB)), evals=r.nfev, sec=time.time()-t1); t2 = time.time()
    # 3) CMA-ES
    es = cma.CMAEvolutionStrategy([0., 6., 8.], 8., dict(bounds=[list(LB), list(UB)], popsize=10, maxiter=40, verbose=-9, seed=3))
    nev = 0
    while not es.stop():
        X = es.ask(); es.tell(X, [J(np.array(x)) for x in X]); nev += len(X)
    out['cma_es'] = dict(J=es.result.fbest, x=list(es.result.xbest), evals=nev, sec=time.time()-t2)
    # 4) value of stochastic solution: deterministic (mean-wind) plan evaluated on scenarios
    #    mean-value scenario: mean wind, head-on, no gust cycle, no noise
    mean_sc = [(np.mean([s[0] for s in SC]), 0.0, np.zeros(900), None)]
    def Jd(x):
        xc = np.clip(x, LB, UB); d, _, c = evaluate(xc, mean_sc)
        return d + MU*xc[2] - LAM*c + 5*np.sum(np.abs(np.asarray(x)-xc))
    rd = minimize(Jd, [0., 6., 8.], method='Nelder-Mead', options=dict(maxfev=60))
    xd = np.clip(rd.x, LB, UB); d, pf, c = evaluate(xd)
    out['deterministic_plan'] = dict(x=list(xd), E_d=d, P_fail=pf, P_fail_ci95=ci95(pf, NS), E_c=c)
    xs = np.array(out['cma_es']['x']); d, pf, c = evaluate(xs)
    out['stochastic_plan'] = dict(x=list(xs), E_d=d, P_fail=pf, P_fail_ci95=ci95(pf, NS), E_c=c)
    # 5) out-of-sample test
    NT = 2000; te = make_scenarios(NT, 99)
    for k in ('stochastic_plan', 'deterministic_plan'):
        d, pf, c = evaluate(np.array(out[k]['x']), te)
        out[k]['test'] = dict(E_d=d, P_fail=pf, P_fail_ci95=ci95(pf, NT), E_c=c)
    print(json.dumps(out, indent=1, default=float)); json.dump(out, open('results_v2_rerun.json','w'), indent=1, default=float)
