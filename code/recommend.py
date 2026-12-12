"""Take-off heading recommendation for one pilot at Badem Agaci.

Give the wind the pilot sees just before launch, the wing and the pilot's weight; the
script searches the run heading theta that minimises E[d] - lambda*E[c] subject to
P(fail) <= eps, with the same simulator, gust model, crosswind limit and wind-reading
error (SIG_OBS) as optimize.py. If no heading meets the risk limit it says "do not launch".

Risk check: two independent wind samples. The screening sample (n) only ranks the headings
and drops those whose estimated risk is above eps. The decision is made on a fresh sample
(n_check): the best-ranked candidates are checked in turn and the first whose one-sided 95%
Wilson upper bound is <= eps is recommended. If none passes, the answer is "do not launch".
Deciding on the same sample that picked the heading chose headings at the edge whose true risk
was above eps (winner's curse); deciding on a small sample rejected safe headings.

Wing area and weight range are read from the 'Kanatlar' sheet of the Excel data file.

Examples
  python3 recommend.py --wind 6 --compass 60 --wing "Sky Gaia 3 L" --pilot 82 --gear 12
  python3 recommend.py --wind 6 --dir -30 --wing "BGD Epic 2 S" --pilot 63 --gear 13.5 --table
  python3 recommend.py --list-wings

Angles: --dir / theta are degrees from east, positive towards south (NE = -45, E = 0,
SE = +45). --compass is the usual bearing from north (NE = 45, E = 90, SE = 135).
"""
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim, optimize as o

DEFAULT_XLSX = os.path.join(HERE, '..', 'Badem Agaci Take-off Veri Tablosu 60 satir.xlsx')
THETA_GRID = range(int(o.LB[0]), int(o.UB[0]) + 1, 5)


def load_wings(path=DEFAULT_XLSX):
    """wing key -> (projected area m2, min kg, max kg) from the 'Kanatlar' sheet."""
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)['Kanatlar']
    wings = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if len(row) >= 6 and row[5] and row[2]:
            wings[str(row[5]).strip()] = (float(row[2]), float(row[3]), float(row[4]))
    return wings


def samples(W, n, seed):
    """Gust noise, gust phase and wind-reading error; shared by every heading (common random numbers)."""
    rng = np.random.default_rng(seed)
    return [(o.ar1(W, rng), rng.uniform(0, 2*np.pi), rng.normal(0, o.SIG_OBS)) for _ in range(n)]


def assess(theta, W, phi_obs, S, m, s0, smp):
    """E[d], P(fail), E[clearance] of running along theta."""
    ds, fs, cs = [], [], []
    for e, ph, err in smp:
        phi = phi_obs + err                       # true wind heading, given what the pilot saw
        Wf = lambda tau: max(0.0, W*(1 + .3*np.sin(2*np.pi*tau/20 + ph)) + e[min(899, int(tau/.05))])
        d, _ = sim.run(theta, s0, Wf, phi, S=S, m=m)
        cross = abs(W*np.sin(np.radians(phi - theta))) > o.CROSS_MAX
        fail = (d != d) or d > s0 or cross
        ds.append(s0 if d != d else d); fs.append(fail)
        cs.append(0.0 if fail else (s0 - d)*(np.tan(sim.slope_along(theta)) + .1))
    return float(np.mean(ds)), float(np.mean(fs)), float(np.mean(cs))


def wilson_upper(p, n, z=1.645):
    """One-sided 95% Wilson upper bound of a failure rate p observed on n samples."""
    return (p + z*z/(2*n) + z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))) / (1 + z*z/n)


def recommend(W, phi_obs, wing, pilot_kg, gear_kg, s0=sim.L_RUN, n=1000, n_check=4000, seed=0, wings=None,
              max_checks=5):
    """Two independent samples. The screening sample (n) only ranks headings and drops the clearly unsafe
    ones (point estimate above EPS). The decision is made on a fresh sample (n_check): candidates are
    checked in order of the objective and the first whose one-sided 95% Wilson upper bound is <= EPS is
    returned with go=True. go=False only if no checked heading passes, so a heading that passes the
    fresh check is never reported as 'do not launch'."""
    wings = wings or load_wings()
    if wing not in wings:
        raise ValueError('unknown wing %r; choose one of: %s' % (wing, ', '.join(wings)))
    S, lo, hi = wings[wing]; m = pilot_kg + gear_kg
    warnings = []
    if not lo <= m <= hi:
        warnings.append('take-off weight %.1f kg is outside the wing range %g-%g kg' % (m, lo, hi))
    if W > 12.5:
        warnings.append('wind %.1f m/s is above the range the model was built for (0-12.5 m/s)' % W)
    smp = samples(W, n, seed)
    res = {th: assess(th, W, phi_obs, S, m, s0, smp) for th in THETA_GRID}
    passes = lambda pf: wilson_upper(pf, n_check) <= o.EPS

    def key(th):                                       # candidates first, by objective; the rest by risk
        d, pf, c = res[th]
        cand = pf <= o.EPS
        return (not cand, d - o.LAM*c if cand else pf)
    th0 = min(res, key=key)
    for th in range(max(int(o.LB[0]), th0 - 4), min(int(o.UB[0]), th0 + 4) + 1):   # refine to 1 deg
        if th not in res:
            res[th] = assess(th, W, phi_obs, S, m, s0, smp)
    order = sorted(res, key=key)
    to_check = [t for t in order if res[t][1] <= o.EPS][:max_checks] or order[:1]
    chk = samples(W, n_check, seed + 1)                # fresh sample, independent of the ranking
    checked = {}
    for th in to_check:
        checked[th] = assess(th, W, phi_obs, S, m, s0, chk)
        if passes(checked[th][1]):
            break
    go = bool(passes(checked[th][1]))
    if not go:                                         # report the least risky heading on the fresh sample
        th = min(checked, key=lambda t: checked[t][1])
    d, pf, c = checked[th]
    ok = sorted(t for t in res if wilson_upper(res[t][1], n) <= o.EPS)
    return dict(go=go, theta=th, compass=(90 + th) % 360, E_d=d, P_fail=pf, P_fail_upper=wilson_upper(pf, n_check), E_c=c,
                safe_range=(ok[0], ok[-1]) if ok else None, wing=wing, S=S, mass=m, loading=m/S,
                warnings=warnings, n=n, n_check=n_check, n_checked=len(checked))


def _cell(args):
    W, phi, wing, pk, gk, s0, wings = args
    return recommend(W, phi, wing, pk, gk, s0, n=300, n_check=1000, wings=wings)


def print_table(wing, pilot_kg, gear_kg, s0, wings):
    from multiprocessing import Pool
    Ws, phis = (2, 4, 6, 8, 10, 12), (-60, -45, -30, -15, 0, 15, 30, 45, 60)
    with Pool() as pool:
        r = pool.map(_cell, [(W, p, wing, pilot_kg, gear_kg, s0, wings) for W in Ws for p in phis])
    print('\nRecommended heading theta (deg from east, + south); "--" = do not launch')
    print('wind from ->' + ''.join('%7s' % ('%+d' % p) for p in phis))
    for i, W in enumerate(Ws):
        row = r[i*len(phis):(i+1)*len(phis)]
        print('%4g m/s    ' % W + ''.join('%7s' % ('%+d' % x['theta'] if x['go'] else '--') for x in row))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--wind', type=float, help='mean wind speed seen before launch, m/s')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--dir', type=float, help='wind-from heading, deg from east, + towards south')
    g.add_argument('--compass', type=float, help='wind-from compass bearing, deg from north')
    ap.add_argument('--wing', help='wing key as in the Kanatlar sheet, e.g. "Sky Gaia 3 L"')
    ap.add_argument('--pilot', type=float, help='pilot weight, kg')
    ap.add_argument('--gear', type=float, default=13.5, help='equipment weight, kg (default 13.5)')
    ap.add_argument('--runway', type=float, default=sim.L_RUN, help='usable run from start to edge, m (default %g)' % sim.L_RUN)
    ap.add_argument('--samples', type=int, default=1000, help='screening wind samples per heading (default 1000)')
    ap.add_argument('--table', action='store_true', help='also print the heading table for this pilot and wing')
    ap.add_argument('--excel', default=DEFAULT_XLSX, help='Excel file with the Kanatlar sheet')
    ap.add_argument('--list-wings', action='store_true', help='list the wings and exit')
    a = ap.parse_args()
    wings = load_wings(a.excel)
    if a.list_wings:
        for k, (S, lo, hi) in wings.items(): print('%-26s %6.2f m2  %g-%g kg' % (k, S, lo, hi))
        return
    if a.wind is None or a.wing is None or a.pilot is None or (a.dir is None and a.compass is None):
        ap.error('--wind, --dir or --compass, --wing and --pilot are required')
    phi = a.dir if a.dir is not None else ((a.compass - 90 + 180) % 360) - 180
    try:
        r = recommend(a.wind, phi, a.wing, a.pilot, a.gear, a.runway, n=a.samples, wings=wings)
    except ValueError as e:
        ap.error(str(e))
    print('Wing %s (%.2f m2), take-off weight %.1f kg, loading %.2f kg/m2' % (r['wing'], r['S'], r['mass'], r['loading']))
    print('Wind %.1f m/s from %+.0f deg (compass %.0f)' % (a.wind, phi, (phi + 90) % 360))
    for w in r['warnings']: print('WARNING:', w)
    if r['go']:
        print('-> LAUNCH: run towards theta = %+d deg (compass %d)' % (r['theta'], r['compass']))
        print('   expected run %.1f m, failure risk %.1f%% (95%% upper bound %.1f%%, %d fresh samples)'
              % (r['E_d'], 100*r['P_fail'], 100*r['P_fail_upper'], r['n_check']))
        if r['safe_range']:
            print('   headings whose risk upper bound is under %.0f%% on the screening sample: %+d to %+d deg'
                  % (100*o.EPS, *r['safe_range']))
    else:
        print('-> DO NOT LAUNCH: no heading kept the 95%% upper bound of the failure risk under %.0f%%' % (100*o.EPS))
        print('   least risky heading checked: theta = %+d deg (compass %d), risk %.1f%% (95%% upper bound %.1f%%), '
              'expected run %.1f m' % (r['theta'], r['compass'], 100*r['P_fail'], 100*r['P_fail_upper'], r['E_d']))
    if a.table:
        print_table(a.wing, a.pilot, a.gear, a.runway, wings)


if __name__ == '__main__':
    main()
