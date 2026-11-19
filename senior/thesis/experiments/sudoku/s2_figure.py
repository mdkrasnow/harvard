"""S2 figure (spec §39): objective quality (x) vs baseline-subtracted landscape quality (y).
Reads s2-results.json only; writes s2-figure.png and prints a summary table."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import os
HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get('S2_RESULTS', HERE/'s2-results.json'))
OUT = SRC.with_name('s2-figure.png')
R = json.loads(SRC.read_text())
E, FB, BAND = R['energies'], R['free_baseline'], R['null_band']
final_step = max(v['step'] for v in E.values() if 'step' in v)

# ---- Table: controls --------------------------------------------------------------
print(f"free baseline (median untrained): ID {FB['id']:+.3f}  shift {FB['shift']:+.3f}")
print(f"null band (2.5-97.5%):           ID {BAND['id'][0]:+.3f}..{BAND['id'][1]:+.3f}  shift {BAND['shift'][0]:+.3f}..{BAND['shift'][1]:+.3f}")
print(f"{'control':34} {'L_id':>7} {'CI':>17} {'L_shift':>8} {'CI':>17}")
for n, v in E.items():
    if not n.startswith(('trained/', 'shuffled/')) or (n.startswith('shuffled/') and v['step'] == final_step):
        ci = lambda s: f"[{v[f'L_{s}_ci95'][0]:+.3f},{v[f'L_{s}_ci95'][1]:+.3f}]"
        print(f"{n:34} {v['L_id']:+7.3f} {ci('id'):>17} {v['L_shift']:+8.3f} {ci('shift'):>17}")
print('D1', json.dumps(R['D1']))
print('V', json.dumps(R['V']))
print('D2', json.dumps({k: v for k, v in R['D2'].items() if k != 'top'}))
for t in R['D2']['top'][:8]:
    print(f"  {t['split']:5} dX {t['dX']:+.3f} dXsub {t['dX_subgraph']:+.3f} dL {t['dL']:+.3f} p {t['p']:.2g} holm {t['holm_reject']} range {t['exceeds_seed_range']}  {t['a']}  vs  {t['b']}")
print(f"\n{'trained (final)':34} {'R2_id':>6} {'Y_id':>7} {'R2_sh':>6} {'Y_sh':>7} {'R2_sub':>7}")
for n, v in E.items():
    if n.startswith('trained/') and v['step'] == final_step:
        print(f"{n:34} {v['id']['r2']:6.3f} {v['L_id']-FB['id']:+7.3f} {v['shift']['r2']:6.3f} {v['L_shift']-FB['shift']:+7.3f} {v['subgraph_boards']['r2']:7.3f}")

# ---- Figure -------------------------------------------------------------------------
COLOR = {'direct': '#2a78d6', 'dot': '#1baf7a', 'mlp': '#6250d6'}  # validated (light); direct/dot as in S1
MARK = {'direct': 'o', 'dot': 's', 'mlp': '^'}
LABEL = {'direct': 'direct scalar', 'dot': 'dot', 'mlp': 'plain MLP'}
SIZE = {4000: 22, 16000: 46, 64000: 90} if not os.environ.get('S2_RESULTS') else {300: 46}
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
for ax, s, title in zip(axes, ('id', 'shift'), ('Same difficulty as training anchors (6–10 clues)', 'Sparser anchors (3–5 clues)')):
    lo, hi = BAND[s][0]-FB[s], BAND[s][1]-FB[s]
    ax.axhspan(lo, hi, color='#e3e2dc', zorder=0)
    ax.text(0.01, lo, ' untrained networks (95% range)', transform=ax.get_yaxis_transform(), va='bottom', fontsize=8.5, color='#52514e')
    count = E['count/-k'][f'L_{s}']-FB[s]
    ax.axhline(count, color='#8a8a85', lw=1, ls=':', zorder=1)
    ax.text(0.99, count, 'clue-count energy (0 by construction)', transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=8.5, color='#52514e')
    oracle = E['oracle'][f'L_{s}']-FB[s]
    ax.axhline(oracle, color='#8a8a85', lw=1.5, ls='--', zorder=1)
    ax.text(0.01, oracle, ' perfect energy', transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=9, color='#52514e')
    left = min(v[s]['r2'] for n, v in E.items() if n.startswith('trained/'))-0.1
    for n, v in E.items():
        if not n.startswith(('trained/', 'shuffled/')):
            continue
        x, y = max(v[s]['r2'], left+0.02), v[f'L_{s}']-FB[s]  # shuffled fits (R² ≪ 0) pinned to the left edge
        if n.startswith('shuffled/'):
            if v['step'] == final_step:
                ax.scatter(x, y, marker='x', s=40, color='#52514e', lw=1.5, zorder=3)
            continue
        final = v['step'] == final_step
        ax.scatter(x, y, s=SIZE[v['size']], marker=MARK[v['kind']], zorder=3 if final else 2,
                   facecolor=COLOR[v['kind']] if final else 'none', edgecolor='white' if final else COLOR[v['kind']],
                   linewidths=1 if final else 1.2, alpha=1 if final else .8)
    ax.set_xlim(left, 1)
    ax.set_title(title, fontsize=11, loc='left')
    ax.set_xlabel('Objective: R² of predicted solvedness on the evaluation boards')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9)
axes[0].set_ylabel('Landscape: partial ρ minus untrained baseline')
h = [plt.Line2D([], [], color=COLOR[k], marker=MARK[k], ls='', label=LABEL[k]) for k in COLOR]
h += [plt.Line2D([], [], color='#52514e', marker='o', ls='', ms=np.sqrt(SIZE[n]), mfc='#52514e', label=f'{n//1000}k boards') for n in SIZE]
h += [plt.Line2D([], [], color='#52514e', marker='o', ls='', mfc='none', label='earlier checkpoint'),
      plt.Line2D([], [], color='#52514e', marker='x', ls='', label='shuffled labels (R² ≪ 0, at left edge)')]
fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=9)
fig.suptitle('S2: objective vs landscape on clue-count-invariant fresh pairs (β = 1; 3 seeds)', fontsize=12, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.12, 1, 0.95))
fig.savefig(OUT, dpi=160)
print('wrote', OUT)
