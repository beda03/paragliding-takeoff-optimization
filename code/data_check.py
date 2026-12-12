"""Are the 20 video records enough on their own? Compares calibration on the video records only
with calibration on all records (video + AI-generated).

For both data sets: fitted parameters, training error, 5-fold and leave-one-pilot-out cross-validation,
and the spread of each parameter over bootstrap resamples (how stable the fit is). Also the
cross-check: model fitted on the AI-generated records, tested on the video records.
Writes data_check.json (about 3 minutes on 10 cores). Does not change params.json.
Usage: python3 data_check.py
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import calibrate as c

B = 30   # bootstrap resamples per data set


def boot(args):
    rows, seed = args
    idx = np.random.default_rng(seed).integers(0, len(rows), len(rows))
    return c.fit([rows[i] for i in idx])


def summary(rows, pool):
    y = np.array([r['d'] for r in rows])
    x = c.fit(rows)
    P = np.array(pool.map(boot, [(rows, s) for s in range(B)]))
    return dict(n=len(rows), params=dict(zip(c.NAMES, map(float, x))),
                rmse_train=float(np.sqrt(np.mean((c.pred(x, rows) - y)**2))),
                rmse_cv5=float(c.cv(rows, np.random.default_rng(0).permutation(len(rows)) % 5)),
                rmse_leave_pilot_out=float(c.cv(rows, [r['pilot'] for r in rows])),
                rmse_constant=float(y.std()),
                boot_sd=dict(zip(c.NAMES, map(float, P.std(0)))))


if __name__ == '__main__':
    R, _ = c.load_rows(c.DEFAULT_XLSX)
    V = [r for r in R if r['real']]; A = [r for r in R if not r['real']]
    with Pool() as pool:
        out = dict(video_only=summary(V, pool), all_rows=summary(R, pool))
    yv, ya = np.array([r['d'] for r in V]), np.array([r['d'] for r in A])
    out['ai_fit_on_video'] = float(np.sqrt(np.mean((c.pred(c.fit(A), V) - yv)**2)))
    out['video_fit_on_ai'] = float(np.sqrt(np.mean((c.pred(np.array(list(out['video_only']['params'].values())), A) - ya)**2)))
    out['n_strong_video'] = sum(r['cat'] == 'Güçlü' for r in V)
    for k in ('video_only', 'all_rows'):
        s = out[k]
        print('%-10s n=%d  train %.2f  CV5 %.2f  LOPO %.2f  const %.2f' % (k, s['n'], s['rmse_train'], s['rmse_cv5'],
              s['rmse_leave_pilot_out'], s['rmse_constant']))
        print('           params ' + '  '.join('%s=%.3f' % kv for kv in s['params'].items()))
        print('           boot sd ' + '  '.join('%s=%.3f' % kv for kv in s['boot_sd'].items()))
    print('AI-only fit on video rows %.2f | video-only fit on AI rows %.2f' % (out['ai_fit_on_video'], out['video_fit_on_ai']))
    json.dump(out, open(os.path.join(HERE, 'data_check.json'), 'w'), indent=1)
    print('wrote data_check.json')
