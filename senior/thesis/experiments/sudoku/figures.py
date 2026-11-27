"""Figures for S3 (spec §40), S4 (§41) and S5 (§42). Reads saved results only.

    python figures.py   -> fit-figure.png, landscape-figure.png, s4-figure.png, solve-figure.png (if each has results)
"""
import io
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
COLOR = {'direct': '#2a78d6', 'dot': '#eb6834', 'l2': '#1baf7a', 'none': '#eda100', 'fm': '#e87ba4', 'mlp': '#6250d6'}  # validated
MARK = {'direct': 'o', 'dot': 's', 'l2': 'D', 'none': 'v', 'fm': 'P', 'mlp': '^'}
LABEL = {'direct': 'direct scalar EqM', 'dot': 'dot EqM', 'l2': 'l2 EqM', 'none': 'base EqM', 'fm': 'Flow Matching', 'mlp': 'MLP'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e3e2dc'


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9, colors=MUTED)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fit_figure():
    R = json.loads((HERE/'fit-results.json').read_text())
    print(f"{'fit':44} {'params':>9} {'train':>6} {'R1-dev':>7} {'R2-dev':>7} {'sparse':>7} {'EMA R1':>7} {'rnd ρ R1':>8}")
    for r in sorted(R, key=lambda r: (r['objective'], r['kind'], r['n_train'], r['depth'])):
        e = r['evals'][-1]
        if not e['raw']:
            continue
        raw = e['raw']
        name = f"{r['kind']}/{r['objective']}/d{r['depth']}w{r['width']}/n{r['n_train']}/s{r['seed']}/lr{r['lr']:g}"
        print(f"{name:44} {r['params']:9,d} {raw['train']['r2']:6.3f} {raw['R1-dev']['r2']:7.3f} {raw['R2-dev']['r2']:7.3f} "
              f"{raw['sparse-dev']['r2']:7.3f} {e['ema']['R1-dev']['r2']:7.3f} {raw['R1-dev']['spearman_rounded']:8.3f}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for r in R:
        if r['objective'] not in ('supervised', 'combined') or r['n_train'] != 64000 or r['seed'] != 0:
            continue
        steps = [e['step'] for e in r['evals']]
        r2 = [e['raw']['R1-dev']['r2'] for e in r['evals']]
        ls = '--' if r['objective'] == 'combined' else ('-' if r['depth'] != 4 else ':')
        a.plot(steps, r2, ls=ls, color=COLOR[r['kind']], marker=MARK[r['kind']], ms=5, lw=2)
    a.set_xlabel('Training step', color=INK)
    a.set_ylabel('R1-dev R² (raw weights)', color=INK)
    a.set_title('Learning curves, 64k boards', loc='left', fontsize=11)
    style(a)
    for r in R:
        if r['objective'] != 'supervised' or r['n_train'] != 64000:
            continue
        b.scatter(r['params'], r['evals'][-1]['raw']['R1-dev']['r2'], s=60, color=COLOR[r['kind']], marker=MARK[r['kind']],
                  edgecolor='white', lw=1, zorder=3)
    b.set_xscale('log')
    b.set_xlabel('Parameters (log)', color=INK)
    b.set_ylabel('Final R1-dev R² (raw weights)', color=INK)
    b.set_title('Supervised fits by model size', loc='left', fontsize=11)
    style(b)
    h = [Line2D([], [], color=COLOR[k], marker=MARK[k], ls='', label=LABEL[k]) for k in ('direct', 'dot', 'l2', 'mlp')]
    h += [Line2D([], [], color=MUTED, ls=s, label=l) for s, l in (('-', 'supervised'), ('--', 'combined'), (':', 'depth 4'))]
    fig.legend(handles=h, loc='lower center', ncol=7, frameon=False, fontsize=9)
    fig.suptitle('S3 Phase 3: does faithful EqM fit the per-board objective?', x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(HERE/'fit-figure.png', dpi=160)


def landscape_figure():
    path = HERE/'landscape-results.json'
    if not path.exists():
        return
    R = json.loads(path.read_text())
    E, band = R['energies'], R['null_band']
    print('GATE', json.dumps(R['gate']))
    print(f"{'energy':48} {'L_id':>7} {'CI':>17} {'premise pooled':>15} {'within-k':>9} {'curl':>8}")
    for n, v in E.items():
        if n.startswith('init/'):
            continue
        p = v.get('premise', {})
        print(f"{n:48} {v['L_id']:+7.3f} [{v['L_id_ci95'][0]:+.3f},{v['L_id_ci95'][1]:+.3f}] {p.get('pooled', np.nan):15.3f} "
              f"{p.get('within_k', np.nan):9.3f} {v.get('nonconservative_fraction', np.nan):8.4f}")
    for t in R.get('eqm_vs_fm', []):
        print(f"  {t['split']:5} {t['a']} vs FM: ΔL {t['dL']:+.3f} p {t['p']:.2g} holm {t['holm_reject']}")
    panels = 2 if 'above_curve' in R else 1
    fig, axes = plt.subplots(1, panels, figsize=(6.2*panels, 4.8), squeeze=False)
    a = axes[0, 0]
    rows = [(n, v) for n, v in E.items() if not n.startswith('init/') and n not in ('oracle',)
            and (n == 'sampler_density' or n.split('/')[1] in ('eqm_only', 'fm'))]
    for i, (n, v) in enumerate(rows):
        kind = n.split('/')[0]
        c = COLOR.get(kind, MUTED)
        lo, hi = v['L_id_ci95']
        a.plot([lo, hi], [i, i], color=c, lw=2)
        a.scatter(v['L_id'], i, color=c, marker=MARK.get(kind, 'o'), s=50, zorder=3,
                  facecolor='white' if n.endswith('/flipped') else c)
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([n.replace('/d2w128/n64000/s0', '') for n, _ in rows], fontsize=8)
    a.axvspan(*band['id'], color=GRID, zorder=0)
    a.axvline(E['oracle']['L_id'], color=MUTED, ls='--', lw=1.2)
    a.text(E['oracle']['L_id'], len(rows)-0.4, ' oracle', fontsize=8, color=MUTED)
    a.axvline(0, color=MUTED, lw=0.8)
    a.set_xlabel('Landscape score L on ordinary boards (95% CI; band = untrained networks)', color=INK, fontsize=9)
    a.set_title('Phase 4a: label-free landscapes (hollow = sign-flipped)', loc='left', fontsize=11)
    style(a)
    if panels == 2:
        b = axes[0, 1]
        blob = subprocess.run(['git', 'show', 'c0ce5a9:senior/thesis/experiments/sudoku/s2-results.json'], cwd=HERE,
                              check=True, capture_output=True).stdout
        ref = json.load(io.BytesIO(blob))['energies']
        pts = np.array([(v['id']['r2'], v['L_id']) for n, v in ref.items() if n.startswith('trained/') and n.endswith('step10000')])
        b.scatter(*pts.T, color='#c3c2b7', s=30)
        order = np.argsort(pts[:, 0])
        iso = IsotonicRegression(out_of_bounds='clip').fit(*pts.T)
        grid = np.linspace(pts[:, 0].min(), 0.72, 200)
        b.plot(grid, iso.predict(grid), color=MUTED, lw=1.2)
        b.axvline(pts[order[-1], 0], color=GRID, lw=1, ls=':')  # right of this, the curve is extrapolated flat
        for r in R['above_curve']:
            kind = r['name'].split('/')[0]
            b.scatter(r['r2_id'], r['L_id'], color=COLOR[kind], marker=MARK[kind], s=60, edgecolor=INK if r['above'] else 'white', zorder=3)
        confirm = HERE/'landscape-confirm.json'
        if confirm.exists():  # S3b: d4 seeds on fresh pairs (hollow)
            for r in json.loads(confirm.read_text())['above_curve']:
                if '/d4w' in r['name']:
                    b.scatter(r['r2_id'], r['L_id'], facecolor='white', edgecolor=COLOR['direct'], marker='o', s=60, lw=1.5, zorder=3)
        h = [Line2D([], [], color='#c3c2b7', marker='o', ls='', label='S2 reference fits'),
             Line2D([], [], color=MUTED, label='isotonic S2 curve')]
        h += [Line2D([], [], color=COLOR[k], marker=MARK[k], ls='', label=LABEL[k]) for k in ('direct', 'dot', 'l2', 'mlp')]
        h += [Line2D([], [], color=COLOR['direct'], marker='o', ls='', markeredgecolor=INK, label='above (S2 pairs)')]
        if confirm.exists():
            h += [Line2D([], [], color=COLOR['direct'], marker='o', ls='', markerfacecolor='white', label='depth 4, fresh pairs (S3b)')]
        b.legend(handles=h, fontsize=8, frameon=False, loc='lower right')
        b.set_xlabel('Objective R² on ID pair boards', color=INK)
        b.set_ylabel('Landscape L (ID)', color=INK)
        b.set_title('Phase 4b: above the S2 curve?', loc='left', fontsize=11)
        style(b)
    fig.tight_layout()
    fig.savefig(HERE/'landscape-figure.png', dpi=160)


def s4_figure():
    """§41: (a) label-free landscape vs training (flipped L, EMA, S3b pairs) with the sampler-density
    reference; (b) supervised fits on the noisy-oracle and S2 curves."""
    rpath, lpath = HERE/'s4-results.json', HERE/'s4-landscape.jsonl'
    if not rpath.exists():
        return
    R = json.loads(rpath.read_text())
    rows = [json.loads(l) for l in lpath.read_text().splitlines()]
    curves = json.loads((HERE/'s4-curves.json').read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    for kind in ('dot', 'direct', 'none', 'fm'):
        for size, ls in (('S', '-'), ('M', '--')):
            for seed in ('s0', 's1'):
                run = f"{kind}-{'fm' if kind == 'fm' else 'eqm_only'}-{size}-{seed}"
                pts = sorted((r['step'], r['L_flipped']['id'][0]) for r in rows if r['run'] == run and r['tag'] == 'ema' and r['graph'] == 's3b')
                if pts:
                    a.plot(*zip(*pts), ls=ls, color=COLOR[kind], marker=MARK[kind], ms=4, lw=1.6, alpha=0.9)
    dens = R['sampler_density_reference']['s3b']['flipped_L_id']
    a.axhline(dens, color=INK, ls=':', lw=1.2)
    a.text(5200, dens+0.01, 'exact sampler density (flipped)', fontsize=8, color=MUTED)
    a.axhspan(-0.036, 0.040, color=GRID, zorder=0)  # S3b untrained-network band (§40 S3b)
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_xscale('log')
    a.set_xlabel('Training step (EMA weights)', color=INK)
    a.set_ylabel('Flipped landscape L, S3b pairs', color=INK)
    a.set_title('(a) Label-free landscapes during training', loc='left', fontsize=11)
    style(a)
    h = [Line2D([], [], color=COLOR[k], marker=MARK[k], label=LABEL[k]) for k in ('dot', 'direct', 'none', 'fm')]
    h += [Line2D([], [], color=MUTED, ls='-', label='size S'), Line2D([], [], color=MUTED, ls='--', label='size M')]
    a.legend(handles=h, fontsize=8, frameon=False, loc='center left', bbox_to_anchor=(0, 0.55))
    pts = curves['s3b']
    grid = np.linspace(min(r['r2_id'] for r in pts if r['r2_id'] > -2), 1, 300)
    iso = IsotonicRegression(out_of_bounds='clip').fit([r['r2_id'] for r in pts], [r['L_id'] for r in pts])
    b.scatter([r['r2_id'] for r in pts if r['r2_id'] > -2], [r['L_id'] for r in pts if r['r2_id'] > -2], color='#c3c2b7', s=18)
    b.plot(grid, iso.predict(grid), color=MUTED, lw=1.2)
    for x in R['supervised']:
        if x['graph'] == 's3b':
            b.scatter(x['r2_id'], x['L_id'], color=COLOR['direct'], marker='o' if '-S-' in x['run'] else 's', s=60, edgecolor='white', zorder=3)
    b.set_xlim(0.4, 1.01)  # the relevant range; σ = 0 is the exact oracle (tie-inflated L)
    b.set_xlabel('Objective R² on S3b ID endpoint boards', color=INK)
    b.set_ylabel('Landscape L, S3b pairs', color=INK)
    b.set_title('(b) Supervised direct EqM vs the noisy-oracle curve', loc='left', fontsize=11)
    style(b)
    b.legend(handles=[Line2D([], [], color='#c3c2b7', marker='o', ls='', label='true solvedness + i.i.d. noise'),
                      Line2D([], [], color=MUTED, label='isotonic fit'),
                      Line2D([], [], color=COLOR['direct'], marker='o', ls='', label='supervised, size S'),
                      Line2D([], [], color=COLOR['direct'], marker='s', ls='', label='supervised, size M')],
             fontsize=8, frameon=False, loc='upper left')
    fig.suptitle('S4: canonical-scale EqM (200k steps, A100)', x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE/'s4-figure.png', dpi=160)


def solve_figure():
    """§42: (a) greedy solve rate by clue count, per model and baseline; (b) energy-ranking AUROC at the puzzle."""
    path = HERE/'solve-results.json'
    if not path.exists():
        return
    R = json.loads(path.read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    for run, r in R['greedy'].items():
        kind, objective, size = run.split('-')[:3]
        ls, mk = ('-' if size == 'S' else '--'), ('^' if objective == 'supervised' else MARK[kind])
        color = COLOR['mlp'] if objective == 'supervised' else COLOR[kind]
        for ax, key in ((a, 'solve'), (b, 'auroc')):
            ks = sorted(r[key]['by_k'], key=int)
            ax.plot([int(k) for k in ks], [r[key]['by_k'][k] for k in ks], ls=ls, color=color, marker=mk, ms=4, lw=1.5, alpha=0.9)
    for rule, ls in (('oracle', ':'), ('local', '-.'), ('random', (0, (1, 3)))):
        by_k = R['baselines'][rule]['solve']['by_k']
        a.plot([int(k) for k in by_k], list(by_k.values()), color=INK if rule == 'oracle' else MUTED, ls=ls, lw=1.4, zorder=1)
    a.set_xlabel('Clue count k of the puzzle', color=INK)
    a.set_ylabel('Greedy solve rate (exact)', color=INK)
    a.set_title('(a) Energy-guided completion', loc='left', fontsize=11)
    style(a)
    b.axhline(0.5, color=MUTED, lw=0.8)
    b.set_xlabel('Clue count k of the puzzle', color=INK)
    b.set_ylabel('AUROC: valid vs contradictory one-step additions', color=INK)
    b.set_title('(b) Energy ranks consistent additions first', loc='left', fontsize=11)
    style(b)
    h = [Line2D([], [], color=COLOR[k], marker=MARK[k], label=f'{LABEL[k]} (label-free)') for k in ('direct', 'dot')]
    h += [Line2D([], [], color=COLOR['mlp'], marker='^', label='direct, supervised'),
          Line2D([], [], color=MUTED, ls='-', label='size S'), Line2D([], [], color=MUTED, ls='--', label='size M'),
          Line2D([], [], color=INK, ls=':', label='oracle'), Line2D([], [], color=MUTED, ls='-.', label='local rules'),
          Line2D([], [], color=MUTED, ls=(0, (1, 3)), label='random')]
    a.legend(handles=h, fontsize=8, frameon=False, loc='best')
    fig.suptitle('S5: solving held-out 4×4 puzzles with the S4 energies (greedy, final EMA weights)', x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(HERE/'solve-figure.png', dpi=160)


if __name__ == '__main__':
    fit_figure()
    landscape_figure()
    s4_figure()
    solve_figure()
