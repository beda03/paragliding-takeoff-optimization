"""Graphical abstract of the paper. Run after optimize.py.
Writes figures/graphical_abstract.png and .pdf.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'figures')
C1, C2 = '#257de0', '#f47230'
INK, INK2, GRID, BASE, FILL = '#191919', '#666666', '#e7e7e7', '#b8b8b8', '#f4f6f8'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 11, 'text.color': INK})

C = json.load(open(os.path.join(HERE, 'results.json')))['comparison']
rule = C['decision_rule']['x']
plans = [('Deterministic\nplan', C['deterministic_plan']['test']), ('Fixed\nplan', C['stochastic_plan']['test']),
         ('Decision\nrule', C['decision_rule']['test'])]

fig = plt.figure(figsize=(13, 5.2))
fig.text(0.015, 0.95, 'Which way should a paraglider run at launch when the wind keeps changing?',
         fontsize=16, weight='bold', va='top')

# ---- panel 1: the decision (top view of the launch) ----
ax = fig.add_axes([0.015, 0.06, 0.30, 0.78]); ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis('off')
ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 7.4, boxstyle='round,pad=0,rounding_size=0.25', fc=FILL, ec='none'))
ax.text(0.5, 7.0, '1  The decision', fontsize=13, weight='bold', va='top')
ax.add_patch(Polygon([[6.6, 0.6], [9.6, 0.6], [9.6, 6.2], [6.6, 6.2]], closed=True, fc='#dfe9f5', ec='none'))
ax.plot([6.6, 6.6], [0.6, 6.2], color=INK2, lw=2)
ax.text(8.1, 0.9, 'slope edge\n(13° slope)', ha='center', fontsize=9, color=INK2)
ax.plot(2.0, 3.4, 'o', color=INK, ms=9, zorder=4)
ax.text(2.0, 2.75, 'start s₀', ha='center', fontsize=9.5, color=INK2)
ax.add_patch(FancyArrowPatch((2.2, 3.45), (6.4, 4.5), arrowstyle='-|>', mutation_scale=20, lw=2.6, color=C1))
ax.text(4.0, 4.45, 'run heading θ', color=C1, fontsize=11, weight='bold', rotation=13)
for y, a in ((5.6, -18), (2.0, 15)):
    ax.add_patch(FancyArrowPatch((9.4, y + 0.0), (7.2, y - a / 30), arrowstyle='-|>', mutation_scale=16, lw=1.8, color=C2))
ax.text(9.5, 6.55, 'gusty wind,\nuncertain direction', ha='right', fontsize=9.5, color=C2)
ax.text(0.5, 1.55, 'Fail if no lift-off before the edge\nor crosswind > 5 m/s', fontsize=9.5, color=INK2, va='top')

# ---- panel 2: model and method ----
ax = fig.add_axes([0.335, 0.06, 0.30, 0.78]); ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis('off')
ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 7.4, boxstyle='round,pad=0,rounding_size=0.25', fc=FILL, ec='none'))
ax.text(0.5, 7.0, '2  Model and method', fontsize=13, weight='bold', va='top')
steps = [('Take-off simulator', 'point mass, calibrated on 59 records (20 from videos)'),
         ('Chance-constrained program', 'min E[run] − λ·E[clearance]  s.t.  P(fail) ≤ 5%'),
         ('Sample average approximation', '1000 wind scenarios, common random numbers'),
         ('CMA-ES vs Nelder–Mead vs grid', 'derivative-free, noisy objective'),
         ('Decision rule', 'θ = (1−g)·a + g·b·φ_obs,  g = min(1, W/W_ref)')]
y = 6.0
for i, (h, t) in enumerate(steps):
    ax.text(0.6, y, h, fontsize=11, weight='bold', color=C1 if i == len(steps) - 1 else INK)
    ax.text(0.6, y - 0.45, t, fontsize=9.5, color=INK2)
    if i < len(steps) - 1:
        ax.annotate('', xy=(0.35, y - 1.05), xytext=(0.35, y + 0.15), arrowprops=dict(arrowstyle='-|>', color=BASE, lw=1.4))
    y -= 1.2

# ---- panel 3: result ----
ax = fig.add_axes([0.70, 0.17, 0.285, 0.52])
pf = [100 * p[1]['P_fail'] for p in plans]
cols = [BASE, BASE, C1]
bars = ax.bar(range(3), pf, width=0.62, color=cols, zorder=3)
ax.axhline(5, color=INK2, lw=1.2, ls='--', zorder=2)
ax.text(2.42, 5.6, 'limit ε = 5%', ha='right', fontsize=9.5, color=INK2)
for i, (v, p) in enumerate(zip(pf, plans)):
    ax.text(i, v + 0.6, '%.1f%%' % (int(v * 10 + 0.5 + 1e-9) / 10), ha='center', fontsize=12, weight='bold', color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(['%s\nrun %.1f m' % (p[0], p[1]['E_d']) for p in plans], fontsize=10)
ax.set_ylim(0, max(pf) * 1.2); ax.set_ylabel('Failure probability (test, %)', color=INK2)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.spines['left'].set_color(BASE); ax.spines['bottom'].set_color(BASE)
ax.tick_params(colors=INK2, length=0, pad=6, axis='x'); ax.tick_params(colors=INK2, axis='y')
ax.grid(axis='y', color=GRID, zorder=0)
fig.text(0.70, 0.86, '3  Result', fontsize=13, weight='bold', va='top')
fig.text(0.70, 0.81, 'Run near the fall line in light wind, turn into the\nwind as it strengthens (a = %.0f°, b = %.2f):\nfailure %.0f× lower than the fixed plan.'
         % (rule[0], rule[1], C['stochastic_plan']['test']['P_fail'] / C['decision_rule']['test']['P_fail']),
         fontsize=9.5, color=INK2, va='top')

for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(OUT, 'graphical_abstract.' + ext), dpi=200)
print('wrote figures/graphical_abstract.png and .pdf')
