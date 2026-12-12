"""Fit the five simulator parameters to the run lengths in the Excel data sheet.

Reads the 'Videolar' and 'Kanatlar' sheets, fits (a_leg, CL, tau, vmax, kw) by bounded
Nelder-Mead, reports train / 5-fold / leave-one-pilot-out errors and, when there are rows
marked 'Gerçek video', the error on those rows. Writes params.json, which sim.py loads,
and calibration_fit.json (observed vs predicted, for the figures).

Usage: python3 calibrate.py [--excel FILE] [--real-only]
Rows without wind speed, wind direction or run length are skipped (and listed).
Optional columns 'Koşu yönü (pusula °)' and 'Kenara uzaklık (m)' give the run heading and the
start distance from the edge; when empty the row is simulated running east (compass 90) from
sim.L_RUN. 'Rüzgâr yönü' is the wind angle relative to the run heading.
"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sim

DEFAULT_XLSX = os.path.join(HERE, '..', 'Badem Agaci Take-off Veri Tablosu 60 satir.xlsx')
NAMES = ['a_leg', 'CL', 'tau', 'vmax', 'kw']
X0 = [2.4, 1.0, 1.2, 6.0, 0.7]
BOUNDS = [(0.5, 5.0), (0.5, 2.0), (0.3, 2.0), (3.0, 7.5), (0.05, 1.0)]   # vmax: a runner on a slope; kw: share of wind felt
NO_LIFTOFF = 12.0   # run length used when the model does not lift off within 10 m


def num(v):
    try:
        return float(str(v).replace(',', '.'))
    except (TypeError, ValueError):
        return None


def load_rows(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    area = {str(r[5]).strip(): float(r[2]) for r in wb['Kanatlar'].iter_rows(min_row=2, values_only=True) if r[5] and r[2]}
    it = wb['Videolar'].iter_rows(values_only=True)
    head = [str(h).strip() if h else '' for h in next(it)]
    col = lambda name: next(i for i, h in enumerate(head) if h.startswith(name))
    opt = lambda name: next((i for i, h in enumerate(head) if h.startswith(name)), None)
    c_head, c_s0 = opt('Koşu yönü'), opt('Kenara uzaklık')
    c = dict(no=col('Video'), wing=col('Kanat ve beden'), pilot=col('Pilot'), kg=col('Pilot kilosu'), gear=col('Ekipman'),
             cat=col('Rüzgâr (kategori)'), w=col('Rüzgâr (m/s)'), th=col('Rüzgâr yönü'), d=col('Koşu mesafesi'), note=col('Not'))
    rows, skipped = [], []
    for r in it:
        if r[c['no']] is None:
            continue
        rec = dict(no=r[c['no']], key=str(r[c['wing']] or '').strip(), pilot=str(r[c['pilot']] or ''),
                   kg=num(r[c['kg']]), gear=num(r[c['gear']]), cat=r[c['cat']], w=num(r[c['w']]),
                   theta=num(r[c['th']]), d=num(r[c['d']]), real='erçek' in str(r[c['note']] or ''))
        compass = num(r[c_head]) if c_head is not None else None
        rec['run'] = 0.0 if compass is None else ((compass - 90 + 180) % 360) - 180   # deg from east, + south
        s0 = num(r[c_s0]) if c_s0 is not None else None
        rec['s0'] = sim.L_RUN if s0 is None else s0
        missing = [k for k in ('kg', 'gear', 'w', 'theta', 'd') if rec[k] is None] + ([] if rec['key'] in area else ['wing'])
        if missing:
            skipped.append((rec['no'], missing)); continue
        rec['S'] = area[rec['key']]; rec['m'] = rec['kg'] + rec['gear']
        rows.append(rec)
    return rows, skipped


def pred(x, R):
    p = dict(sim.P); p.update(zip(NAMES, x)); out = []
    for r in R:
        # theta is the wind angle relative to the run, so the wind heading is run + theta
        d, _ = sim.run(r['run'], r['s0'], r['w'], r['run'] + r['theta'], S=r['S'], m=r['m'], p=p)
        out.append(d if d == d else NO_LIFTOFF)
    return np.array(out)


def fit(R):
    y = np.array([r['d'] for r in R])
    f = lambda x: np.mean((pred(x, R) - y)**2)
    return minimize(f, X0, method='Nelder-Mead', bounds=BOUNDS, options=dict(xatol=1e-3, fatol=1e-4, maxiter=600)).x


def cv(R, groups):
    y = np.array([r['d'] for r in R]); out = np.zeros(len(R))
    for g in sorted(set(groups)):
        te = [i for i, gi in enumerate(groups) if gi == g]
        x = fit([R[i] for i in range(len(R)) if i not in te]); out[te] = pred(x, [R[i] for i in te])
    return np.sqrt(np.mean((out - y)**2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--excel', default=DEFAULT_XLSX)
    ap.add_argument('--real-only', action='store_true', help='fit on rows marked Gerçek video only')
    a = ap.parse_args()
    R, skipped = load_rows(a.excel)
    if a.real_only:
        R = [r for r in R if r['real']]
    for no, miss in skipped:
        print('row %s skipped, missing: %s' % (no, ', '.join(miss)))
    nreal = sum(r['real'] for r in R)
    print('%d rows used (%d real, %d AI-generated); %d with a run heading, %d with a start distance'
          % (len(R), nreal, len(R) - nreal, sum(r['run'] != 0 for r in R), sum(r['s0'] != sim.L_RUN for r in R)))
    if len(R) < 10:
        sys.exit('too few rows to fit 5 parameters')
    y = np.array([r['d'] for r in R])
    x = fit(R); yp = pred(x, R)
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b)**2)))
    hit = [n for n, v, (lo, hi) in zip(NAMES, x, BOUNDS) if min(v - lo, hi - v) < 1e-3*(hi - lo) + 1e-6]
    res = dict(params=dict(zip(NAMES, map(float, x))),
               fit=dict(n=len(R), n_real=nreal, rmse_train=rmse(yp, y), rmse_constant=float(y.std()),
                        corr=float(np.corrcoef(yp, y)[0, 1]),
                        rmse_cv5=float(cv(R, np.random.default_rng(0).permutation(len(R)) % 5)),
                        rmse_leave_pilot_out=float(cv(R, [r['pilot'] for r in R])),
                        at_bound=hit, source=os.path.basename(a.excel), real_only=a.real_only))
    if nreal:
        m = np.array([r['real'] for r in R]); res['fit']['rmse_real_rows'] = rmse(yp[m], y[m])
        res['fit']['rmse_constant_real'] = float(y[m].std())
    if 0 < nreal < len(R) - 10:
        # held-out check: fit on the AI-generated rows only, predict the video rows
        x_ai = fit([r for r in R if not r['real']])
        res['fit']['rmse_real_holdout'] = rmse(pred(x_ai, [r for r in R if r['real']]), y[m])
        res['fit']['params_ai_only'] = dict(zip(NAMES, map(float, x_ai)))
    print('params  ' + '  '.join('%s=%.3f' % kv for kv in res['params'].items()) + ('   at bound: %s' % hit if hit else ''))
    f = res['fit']
    print('RMSE train %.3f | 5-fold CV %.3f | leave-one-pilot-out %.3f | constant guess %.3f | corr %.2f'
          % (f['rmse_train'], f['rmse_cv5'], f['rmse_leave_pilot_out'], f['rmse_constant'], f['corr']))
    if nreal:
        print('RMSE on video rows %.3f (constant guess %.3f)' % (f['rmse_real_rows'], f['rmse_constant_real']))
    if 'rmse_real_holdout' in f:
        print('RMSE on video rows, model fitted on AI rows only: %.3f' % f['rmse_real_holdout'])
    real = np.array([r['real'] for r in R])
    for c in ('Hafif', 'Orta', 'Güçlü'):
        i = np.array([r['cat'] == c for r in R])
        if i.any():
            print('%-6s n=%2d  data mean %.1f m  model mean %.1f m' % (c, i.sum(), y[i].mean(), yp[i].mean())
                  + ('   video rows n=%d mean %.1f m' % ((i & real).sum(), y[i & real].mean()) if (i & real).any() else ''))
    json.dump(res, open(os.path.join(HERE, 'params.json'), 'w'), indent=1, ensure_ascii=False)
    json.dump([dict(no=r['no'], cat=r['cat'], w=r['w'], theta=r['theta'], run=r['run'], s0=r['s0'], loading=r['m']/r['S'], real=r['real'], d=r['d'], d_model=float(p))
               for r, p in zip(R, yp)], open(os.path.join(HERE, 'calibration_fit.json'), 'w'), indent=1, ensure_ascii=False)
    print('wrote params.json and calibration_fit.json')


if __name__ == '__main__':
    main()
