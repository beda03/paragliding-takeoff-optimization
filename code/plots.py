"""Report figures. Run after calibrate.py, optimize.py and sensitivity.py.
Writes PNG files to ../figures/.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, '..', 'figures'); os.makedirs(OUT, exist_ok=True)

# palette: categorical slots 1-3 (validated all-pairs), chrome and diverging pair
C1, C2, C3 = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
DIVERGE = LinearSegmentedColormap.from_list('div', ['#0f4a96', '#519ced', '#efefef', '#f07f7f', '#b3262a'])
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False, 'legend.labelcolor': INK2,
    'axes.titlesize': 11, 'axes.titlecolor': INK, 'axes.titlelocation': 'left', 'figure.dpi': 150, 'savefig.bbox': 'tight'})
load = lambda f: json.load(open(os.path.join(HERE, f)))


def data_label(fit):
    return 'Data (%d rows)' % len(fit)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print('wrote figures/' + name)


def fig_calibration():
    fit, par = load('calibration_fit.json'), load('params.json')['fit']
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for cat, col, lab in (('Hafif', C1, 'Light (0–5 m/s)'), ('Orta', C2, 'Medium (5–10 m/s)'), ('Güçlü', C3, 'Strong (>10 m/s)')):
        r = [x for x in fit if x['cat'] == cat]
        ax.scatter([x['d'] for x in r], [x['d_model'] for x in r], s=34, color=col, edgecolor='white', linewidth=1, label=lab, zorder=3)
    real = [x for x in fit if x['real']]
    if real:
        ax.scatter([x['d'] for x in real], [x['d_model'] for x in real], s=80, facecolor='none', edgecolor=INK, linewidth=1.2, label='Video rows (%d)' % len(real), zorder=4)
    top = max(10.0, np.ceil(max(max(x['d'], x['d_model']) for x in fit) + 0.5))   # keep runs > 10 m and no-lift-off (12 m) visible
    lim = [0, top]; ax.plot(lim, lim, color=AXIS, lw=1, zorder=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.text(0.96*top, 0.91*top, 'model = data', color=INK2, ha='right', fontsize=9)
    ax.set_xlabel('Run length in data (m)'); ax.set_ylabel('Run length from simulator (m)')
    ax.set_title('Calibration fit')
    txt = ('RMSE %.2f m (train), %.2f m (5-fold CV)\nconstant guess %.2f m, n = %d'
           % (par['rmse_train'], par['rmse_cv5'], par['rmse_constant'], par['n']))
    if 'rmse_real_holdout' in par:
        txt += '\nvideo rows, fit on AI rows only: %.2f m' % par['rmse_real_holdout']
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va='top', color=INK2, fontsize=9)
    ax.legend(loc='lower right'); save(fig, '1_calibration_fit.png')


def fig_run_vs_wind():
    import sim
    fit = load('calibration_fit.json')
    fig, ax = plt.subplots(figsize=(6, 4))
    weff = [x['w']*np.cos(np.radians(x['theta'])) for x in fit]
    ai = [i for i, x in enumerate(fit) if not x['real']]; vid = [i for i, x in enumerate(fit) if x['real']]
    ax.scatter([weff[i] for i in ai], [fit[i]['d'] for i in ai], s=30, color=C1, edgecolor='white', linewidth=1,
               label='AI-generated rows (%d)' % len(ai), zorder=3)
    if vid:
        ax.scatter([weff[i] for i in vid], [fit[i]['d'] for i in vid], s=46, marker='D', color=C3, edgecolor='white',
                   linewidth=1, label='Video rows (%d)' % len(vid), zorder=4)
    W = np.linspace(0, 12.5, 60)
    d = [sim.run(0, 10, w, 0)[0] for w in W]
    ax.plot(W, d, color=C2, lw=2, label='Simulator, 21 m² wing, 82 kg, head-on wind', zorder=4)
    ax.set_xlabel('Head-on wind component W·cos δ (m/s)'); ax.set_ylabel('Run length (m)')
    ax.set_xlim(0, max(12.7, max(weff) + 0.3)); ax.set_ylim(0, max(10, max(x['d'] for x in fit) + 0.5)); ax.set_title('Run length against wind')
    ax.legend(loc='upper right'); save(fig, '2_run_vs_wind.png')


def fig_methods():
    r = load('results.json')
    ms = [('grid', 'Grid', C1), ('nelder_mead', 'Nelder–Mead', C2), ('cma_es', 'CMA-ES', C3)]
    probs = (('fixed_plan', r'Fixed plan ($\theta$, $s_0$, $t_d$)'), ('decision_rule', r'Decision rule ($a$, $b$, $W_{ref}$, $s_0$)'))
    # wide version (two panels side by side) and column version (stacked, for a two-column paper)
    for name, shape, size, fs in (('3_optimizer_comparison.png', (1, 2), (8.4, 3.4), 8.5),
                                  ('3_optimizer_comparison_column.png', (2, 1), (3.6, 4.4), 8)):
        fig, axs = plt.subplots(*shape, figsize=size, sharey=False)
        for ax, (key, title) in zip(axs, probs):
            J = [r[key][m]['J'] for m, _, _ in ms]
            bars = ax.bar(range(3), J, color=[c for _, _, c in ms], width=0.6, edgecolor='white', linewidth=2)
            for i, (b, (m, lab, _)) in enumerate(zip(bars, ms)):
                ax.text(b.get_x() + b.get_width()/2, b.get_height(), '%.2f\n%d evals' % (J[i], r[key][m]['evals']),
                        ha='center', va='bottom', fontsize=fs, color=INK)
            ax.set_xticks(range(3)); ax.set_xticklabels([lab for _, lab, _ in ms]); ax.grid(axis='x', visible=False)
            ax.set_ylim(0, max(J)*1.45); ax.set_title(title, fontsize=10 if shape == (2, 1) else 11)
            ax.set_ylabel('Objective J' if shape == (2, 1) else '')
        if shape == (1, 2):
            axs[0].set_ylabel('Objective J (lower is better)')
        else:
            fig.tight_layout(h_pad=1.2)
        save(fig, name)


def fig_plans():
    c = load('results.json')['comparison']
    plans = [('deterministic_plan', 'Deterministic\n(mean wind)', C1), ('stochastic_plan', 'Fixed plan\n(stochastic)', C2), ('decision_rule', 'Decision rule\n(windsock)', C3)]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.6))
    pf = [100*c[k]['test']['P_fail'] for k, _, _ in plans]
    lo = [pf[i] - 100*c[k]['test']['P_fail_ci95'][0] for i, (k, _, _) in enumerate(plans)]
    hi = [100*c[k]['test']['P_fail_ci95'][1] - pf[i] for i, (k, _, _) in enumerate(plans)]
    axs[0].bar(range(3), pf, color=[p[2] for p in plans], width=0.6, yerr=[lo, hi], ecolor=INK2, capsize=3, edgecolor='white', linewidth=2)
    axs[0].axhline(5, color=INK2, lw=1, ls='--'); axs[0].text(2.45, 5.6, 'ε = 5%', color=INK2, fontsize=8.5, ha='right')
    for i, v in enumerate(pf): axs[0].text(i + 0.33, v + 0.4, '%.1f%%' % (int(v * 10 + 0.5 + 1e-9) / 10), fontsize=9, color=INK)
    axs[0].set_ylabel('Failure probability (%)'); axs[0].set_title('Failure probability, 2000 test scenarios')
    ed = [c[k]['test']['E_d'] for k, _, _ in plans]
    axs[1].bar(range(3), ed, color=[p[2] for p in plans], width=0.6, edgecolor='white', linewidth=2)
    for i, v in enumerate(ed): axs[1].text(i, v + 0.08, '%.2f m' % v, ha='center', fontsize=9, color=INK)
    axs[1].set_ylabel('Expected run length (m)'); axs[1].set_title('Expected run length'); axs[1].set_ylim(0, max(ed)*1.2)
    for ax in axs:
        ax.set_xticks(range(3)); ax.set_xticklabels([p[1] for p in plans], fontsize=9); ax.grid(axis='x', visible=False)
    save(fig, '4_plan_comparison.png')
    # one-column version for the paper: failure probability, run length in the labels
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.bar(range(3), pf, color=[p[2] for p in plans], width=0.6, yerr=[lo, hi], ecolor=INK2, capsize=3, edgecolor='white', linewidth=2)
    ax.axhline(5, color=INK2, lw=1, ls='--'); ax.text(2.45, 5.6, 'ε = 5%', color=INK2, fontsize=8.5, ha='right')
    for i, v in enumerate(pf): ax.text(i + 0.33, v + 0.4, '%.1f%%' % (int(v * 10 + 0.5 + 1e-9) / 10), fontsize=9, color=INK)
    ax.set_ylabel('Failure probability (%)')
    ax.set_xticks(range(3)); ax.grid(axis='x', visible=False)
    ax.set_xticklabels(['%s\nE[d] %.2f m' % (p[1].split('\n')[0], e) for p, e in zip(plans, ed)], fontsize=8.5)
    save(fig, '4_plan_comparison_column.png')


def fig_decision_table():
    t = load('results.json')['decision_table']
    Ws = sorted({x['W'] for x in t}); phis = sorted({x['phi'] for x in t})
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    norm = TwoSlopeNorm(vmin=-60, vcenter=0, vmax=60)
    for ax, key, title in ((axs[0], 'theta_rule', 'Heading from the decision rule'), (axs[1], 'theta_best', 'Best heading searched per condition')):
        M = np.array([[next(x[key] for x in t if x['W'] == W and x['phi'] == p) for p in phis] for W in Ws])
        im = ax.imshow(M, cmap=DIVERGE, norm=norm, aspect='auto', origin='lower')
        for i in range(len(Ws)):
            for j in range(len(phis)):
                ax.text(j, i, '%+d' % int(round(M[i, j])) if round(M[i, j]) else '0', ha='center', va='center', fontsize=8.5, color='white' if abs(M[i, j]) > 35 else INK)
        ax.set_xticks(range(len(phis))); ax.set_xticklabels(['%+d' % p if p else '0' for p in phis])
        ax.set_yticks(range(len(Ws))); ax.set_yticklabels(Ws); ax.grid(False); ax.set_title(title)
        ax.set_xlabel('Wind from (deg from east; − = NE, + = SE)')
        for s in ax.spines.values(): s.set_visible(False)
    axs[0].set_ylabel('Wind speed (m/s)')
    cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.02); cb.set_label('Run heading θ (deg from east; − = north, + = south)', color=INK2)
    cb.outline.set_visible(False)
    save(fig, '5_decision_table.png')


def fig_sensitivity():
    s = load('sensitivity.json')
    names = [x['setting'] for x in s][::-1]; y = np.arange(len(names)); h = 0.38
    re = [100*x['test']['P_fail'] for x in s][::-1]; ba = [100*x['base_rule_test']['P_fail'] for x in s][::-1]
    red = [x['test']['E_d'] for x in s][::-1]; bad = [x['base_rule_test']['E_d'] for x in s][::-1]
    fig, axs = plt.subplots(1, 2, figsize=(10, 6.2), sharey=True)
    for ax, a, b, xl, ttl in ((axs[0], re, ba, 'Failure probability (%)', 'Failure probability'),
                              (axs[1], red, bad, 'Expected run length (m)', 'Expected run length')):
        ax.barh(y + h/2, a, height=h, color=C1, edgecolor='white', linewidth=1, label='Rule re-optimized for the setting')
        ax.barh(y - h/2, b, height=h, color=C2, edgecolor='white', linewidth=1, label='Base rule used anyway')
        ax.set_xlabel(xl); ax.set_title(ttl); ax.grid(axis='y', visible=False)
    axs[0].axvline(5, color=INK2, lw=1, ls='--'); axs[0].text(5.4, len(names) - 0.6, 'ε = 5%', color=INK2, fontsize=8.5)
    axs[0].set_xscale('symlog', linthresh=2); axs[0].set_xticks([0, 1, 2, 5, 10, 20, 40]); axs[0].set_xticklabels(['0', '1', '2', '5', '10', '20', '40'])
    for i, v in enumerate(re):
        if v > 10: axs[0].text(v, i + h/2, ' %.0f%%' % v, va='center', fontsize=8.5, color=INK)
    axs[0].set_yticks(y); axs[0].set_yticklabels(names)
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.03), fontsize=9)
    save(fig, '6_sensitivity.png')


def fig_scenarios():
    import optimize as o
    fit = load('calibration_fit.json')
    sc = o.make_scenarios(2000, 99)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, sv, dv, bins, xl in ((axs[0], [s[0] for s in sc], [x['w'] for x in fit], np.arange(0, 13.5, 1), 'Wind speed (m/s)'),
                                 (axs[1], [s[1] for s in sc], [x['theta'] for x in fit], np.arange(-75, 80, 10), 'Wind from (deg rel. to launch; − = NE)')):
        ax.hist(sv, bins=bins, density=True, color=C1, alpha=0.85, edgecolor='white', linewidth=1.5, label='Optimization scenarios (2000)')
        ax.hist(dv, bins=bins, density=True, histtype='step', color=C2, linewidth=2, label=data_label(fit))
        ax.set_xlabel(xl); ax.set_ylabel('Density'); ax.grid(axis='x', visible=False)
    axs[0].set_title('Wind speed'); axs[1].set_title('Wind direction'); axs[1].legend(loc='upper right', fontsize=8.5)
    save(fig, '7_wind_scenarios.png')


if __name__ == '__main__':
    for f in (fig_calibration, fig_run_vs_wind, fig_methods, fig_plans, fig_decision_table, fig_sensitivity, fig_scenarios):
        f()
