"""S1 analysis: evaluates the frozen criteria (spec §37) and draws objective vs landscape.

Usage: python analyze.py [results.npz]. Writes s1-summary.csv and s1-figure.png beside
the results file. Reads only saved evidence; computes nothing new.
"""
import csv
import itertools
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent/'s1-results.npz'
with np.load(path, allow_pickle=False) as saved:
    meta = json.loads(str(saved['metadata/json']))
beta = meta['primary_beta']
land = {(r['split'], r['energy']): r for r in meta['landscape'] if r['beta'] in (beta, None)}
GATED_ARMS = ('supervised', 'combined', 'conditional')

rows = []
for r in meta['objective']:
    ebm, arm, seed = r['energy'].split('/')
    row = dict(energy=r['energy'], mode=ebm, objective=arm, seed=int(seed[4:]), val_rho=r['val_rho'],
               gate_passed=r['gate_passed'], nonconservative=r['nonconservative_fraction'],
               anchor_rho_id=r['id_rho'], anchor_rho_shift=r['shift_rho'])
    for s in ('id', 'shift'):
        for name in (r['energy'], r['energy']+'/flipped'):
            if (s, name) in land:
                tag = '' if name == r['energy'] else '_flipped'
                row[f'partial_{s}{tag}'] = land[s, name]['partial_rho']
                row[f'partial_{s}{tag}_ci'] = land[s, name]['partial_rho_ci95']
    rows.append(row)
oracle = {s: land[s, 'oracle'] for s in ('id', 'shift')}

# ---- Frozen criteria -------------------------------------------------------------------
verdict = {}
verdict['S1-V'] = oracle['id']['partial_rho_ci95'][0] > 0
verdict['S1-N'] = all(r['partial_id_ci'][0] <= 0 <= r['partial_id_ci'][1] and r['partial_shift_ci'][0] <= 0 <= r['partial_shift_ci'][1]
                      for r in rows if r['objective'] == 'shuffled')
groups = {}
for r in rows:
    if r['objective'] in GATED_ARMS and r['gate_passed']:
        groups.setdefault((r['mode'], r['objective']), []).append(r)
groups = {k: v for k, v in groups.items() if len(v) >= 2}  # a seed range needs two seeds
mean = lambda g, key: float(np.mean([r[key] for r in g]))
spread = lambda g, key: float(np.ptp([r[key] for r in g]))
d_a = [dict(groups=[k1, k2], val_gap=abs(mean(g1, 'val_rho')-mean(g2, 'val_rho')),
            landscape_gap=abs(mean(g1, 'partial_id')-mean(g2, 'partial_id')),
            seed_ranges=spread(g1, 'partial_id')+spread(g2, 'partial_id'))
       for (k1, g1), (k2, g2) in itertools.combinations(groups.items(), 2)
       if abs(mean(g1, 'val_rho')-mean(g2, 'val_rho')) <= 0.02]
d_b = [dict(group=k, recovered_id=mean(g, 'partial_id')/oracle['id']['partial_rho'],
            recovered_shift=mean(g, 'partial_shift')/oracle['shift']['partial_rho'],
            objective_drop=mean(g, 'anchor_rho_id')-mean(g, 'anchor_rho_shift'))
       for k, g in groups.items()]
verdict['S1-D(a)'] = any(x['landscape_gap'] > x['seed_ranges'] for x in d_a)
verdict['S1-D(b)'] = any(x['recovered_id']-x['recovered_shift'] > 0.2 and x['objective_drop'] < 0.05 for x in d_b)
verdict['S1-D'] = verdict['S1-V'] and verdict['S1-N'] and (verdict['S1-D(a)'] or verdict['S1-D(b)'])

print(f"oracle partial rho: ID {oracle['id']['partial_rho']:.3f} {np.round(oracle['id']['partial_rho_ci95'], 3).tolist()}, "
      f"shift {oracle['shift']['partial_rho']:.3f} {np.round(oracle['shift']['partial_rho_ci95'], 3).tolist()}")
print(f"{'fit':32} {'val':>6} {'gate':>5} {'ID':>6} {'shift':>6} {'curl':>7}")
for r in rows:
    val = '  —  ' if r['val_rho'] is None else f"{r['val_rho']:6.3f}"
    print(f"{r['energy']:32} {val} {str(r['gate_passed']):>5} {r['partial_id']:6.3f} {r['partial_shift']:6.3f} {r['nonconservative']:7.4f}")
print('S1-D(a) candidates:', json.dumps(d_a))
print('S1-D(b) groups:', json.dumps(d_b))
for k, v in verdict.items():
    print(f'{k}: {"PASS" if v else "FAIL"}')

with open(path.with_name('s1-summary.csv'), 'w', newline='') as f:
    keys = sorted({k for r in rows for k in r})
    writer = csv.DictWriter(f, keys)
    writer.writeheader()
    writer.writerows(rows)

# ---- Figure: objective (x) vs landscape (y), one panel per split ------------------------
COLOR = {'direct': '#2a78d6', 'l2': '#eb6834', 'dot': '#1baf7a', 'none': '#eda100'}  # validated, fixed order
MARKER = {'supervised': 'o', 'combined': 's', 'eqm_only': 'v', 'shuffled': 'x', 'conditional': 'D'}
LABEL = {'direct': 'direct scalar', 'l2': 'field vector (l2)', 'dot': 'dot', 'none': 'base EqM'}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
for ax, s, title in zip(axes, ('id', 'shift'), ('Same difficulty as training (6–10 clues)', 'Sparser boards (3–5 clues)')):
    ax.axhline(oracle[s]['partial_rho'], color='#8a8a85', lw=1.5, ls='--', zorder=1)
    ax.text(0.99, oracle[s]['partial_rho'], 'perfect energy', transform=ax.get_yaxis_transform(),
            ha='right', va='bottom', fontsize=9, color='#55554f')
    ax.axvline(meta['gate'], color='#c3c2b7', lw=1, zorder=1)
    ax.text(meta['gate'], 0.02, ' fit gate', transform=ax.get_xaxis_transform(), fontsize=9, color='#55554f')
    ax.axhline(0, color='#e3e2dc', lw=1, zorder=0)
    for r in rows:
        if r['val_rho'] is None:
            continue  # unlabeled base EqM has no per-board objective; it is in the table
        lo, hi = r[f'partial_{s}_ci']
        ax.plot([r['val_rho']]*2, [lo, hi], color=COLOR[r['mode']], lw=1, alpha=.35, zorder=2)
        filled = r['objective'] not in ('shuffled',)
        ax.scatter(r['val_rho'], r[f'partial_{s}'], s=46, marker=MARKER[r['objective']], zorder=3,
                   color=COLOR[r['mode']], edgecolors='white' if filled else None, linewidths=1 if filled else 1.5)
    ax.set_title(title, fontsize=11, loc='left')
    ax.set_xlabel('Objective: validation Spearman with solvedness')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9)
axes[0].set_ylabel('Landscape: partial Spearman with completion overlap')
handles = [plt.Line2D([], [], color=c, marker='o', ls='', label=LABEL[m]) for m, c in COLOR.items()]
handles += [plt.Line2D([], [], color='#55554f', marker=mk, ls='', mfc='none' if o == 'shuffled' else '#55554f', label=o)
            for o, mk in MARKER.items()]
fig.legend(handles=handles, loc='lower center', ncol=9, frameon=False, fontsize=9)
fig.suptitle('Does fitting the per-board objective buy a useful landscape? (β = 1; bars: 95% anchor-bootstrap CI)',
             fontsize=12, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(path.with_name('s1-figure.png'), dpi=160)
print('wrote', path.with_name('s1-summary.csv'), path.with_name('s1-figure.png'))
