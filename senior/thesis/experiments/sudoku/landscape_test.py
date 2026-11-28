"""Phase 4 (spec §40): score trained models on the S2 pairs with the clue-count-invariant instrument.

4a (always): label-free arms (direct/dot/l2 eqm_only, base EqM via Hodge potential, Flow Matching
via Hodge potential at t = 0.9), the sampler-density reference E = −log p_sampler, an untrained
null band, and the premise check Spearman(−E, log p_sampler).
4b (only if the §40 gate passes): supervised/combined residuals above the S2 fit-to-landscape curve.

S3b (--confirm, spec §40 S3b registration): 4b on fresh pairs by S2's construction, endpoints
disjoint from the S2 pairs and the training pool; the confirmation family is the d4 seeds.

    python landscape_test.py [--smoke]   -> landscape-results.json, landscape-distances.npz
    python landscape_test.py --confirm   -> landscape-confirm.json, landscape-confirm-distances.npz
"""
import io
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import gammaln
import os
from scipy.stats import norm, spearmanr
from sklearn.isotonic import IsotonicRegression
import torch

import fit
import landscape
import sudoku

HERE = Path(__file__).resolve().parent
FIT_DIR = Path(os.environ.get('S3_FIT_DIR', HERE))  # smoke tests point this at a scratch directory
SMOKE, CONFIRM = '--smoke' in sys.argv, '--confirm' in sys.argv
OUT, DIST = ((HERE/'landscape-confirm.json', HERE/'landscape-confirm-distances.npz') if CONFIRM else
             (HERE/'landscape-results.json', HERE/'landscape-distances.npz'))
LABEL_FREE = ('direct/eqm_only', 'dot/eqm_only', 'l2/eqm_only', 'none/eqm_only', 'fm/fm')
SEED_RANGE_S2 = 0.033


def log_p_sampler(B):
    """The training sampler's within-k board law, log(|S(b)| / (288·C(16, k))) − log 7 (for 4 ≤ k ≤ 10)."""
    k = (B > 0).sum(1)
    n = sudoku.popcount(sudoku.completions(B))
    return np.log(n)-np.log(288)-(gammaln(17)-gammaln(k+1)-gammaln(17-k))-np.log(7)


def premise_check(e, boards, logp):
    """Spearman(−E, log p_sampler) on boards with 4 ≤ k ≤ 10: pooled, and board-weighted mean within k."""
    kb = (boards > 0).sum(1)
    sup = (kb >= 4) & (kb <= 10)
    pooled = float(spearmanr(-e[sup], logp[sup])[0])
    within = [(np.sum(kb == k), spearmanr(-e[kb == k], logp[kb == k])[0]) for k in range(4, 11)]
    return dict(pooled=pooled, within_k=float(sum(n*r for n, r in within)/sum(n for n, _ in within)))


# ---- Model evaluation in parallel workers (spawn: fork deadlocks after torch init on macOS) ------
def _init(mu, sd):
    global _MU, _SD
    torch.set_num_threads(1)
    _MU, _SD = mu, sd


def _energy_chunk(args):
    """Energy of a model on boards (raw values)."""
    kind, depth, width, state, B = args
    model = fit.make(kind, depth, width, 0)
    model.load_state_dict(state)
    return fit.board_energy(model, B, _MU, _SD, chunk=4096)  # float32, as S3 stored


def _work_chunk(args):
    """Edge work along add-a-clue edges (fit.edge_work)."""
    kind, depth, width, state, small, cell, digit = args
    model = fit.make(kind, depth, width, 0)
    model.load_state_dict(state)
    return fit.edge_work(model, kind, small, cell, digit, _MU, _SD, chunk=4096)


def main():
    assert SMOKE or not OUT.exists(), 'refusing to overwrite'
    s2 = sudoku.s2_pairs()
    if CONFIRM:  # fresh pairs; no endpoint is an S2 pair board or a training board
        s2_codes = np.union1d(s2['A'] @ sudoku.P5, s2['B'] @ sudoku.P5)
        train, _ = sudoku.pools(s2_codes)
        s2 = sudoku.fresh_pairs(20261120, np.union1d(s2_codes, train @ sudoku.P5),
                                n_anchors=20 if SMOKE else 300)
    keep = np.isin(s2['anchor_id'], np.unique(s2['anchor_id'])[::25]) if SMOKE and not CONFIRM else np.ones(len(s2['A']), bool)
    P = landscape.Pairs(s2['A'][keep], s2['B'][keep], s2['split'][keep], s2['anchor_id'][keep])
    records = {fit.name_of(r): r for r in json.loads((FIT_DIR/'fit-results.json').read_text())}
    states = torch.load(FIT_DIR/'fit-states.pt', weights_only=False)
    std = states.pop('_standardization')
    chunks = np.array_split(np.arange(len(P.boards)), 28)
    pool = mp.get_context('spawn').Pool(7, initializer=_init, initargs=(std['mu'], std['sd']))

    def energy_of(kind, depth, width, state):
        return np.concatenate(pool.map(_energy_chunk, [(kind, depth, width, state, P.boards[c]) for c in chunks]))

    def potential_of(kind, depth, width, state):
        small = P.edge_keys//80
        cell, digit = (P.edge_keys % 80)//5, P.edge_keys % 5
        parts = np.array_split(np.arange(len(small)), 56)
        work = np.concatenate(pool.map(_work_chunk, [(kind, depth, width, state, small[p], cell[p], digit[p]) for p in parts]))
        return P.hodge(work)

    E, meta = {}, {}
    logp = log_p_sampler(P.boards)
    E['oracle'] = -sudoku.solvedness(P.boards)
    E['sampler_density'] = -logp  # reference row: within-k law extended to every k on the paths
    for kind in ('direct', 'dot', 'l2'):  # untrained null band (xavier readout, as S2)
        for seed in range(2 if SMOKE else 5):
            model = fit.make(kind, 2, 128, seed)
            torch.nn.init.xavier_uniform_((model.energy_head if kind == 'direct' else model.final_layer).linear.weight)
            E[f'init/{kind}/s{seed}'] = energy_of(kind, 2, 128, model.state_dict())
    print('controls done', flush=True)

    # 4a: label-free arms
    for name, r in records.items():
        tag = f"{r['kind']}/{r['objective']}"
        if tag not in LABEL_FREE or CONFIRM:
            continue
        st = states[name]['raw']
        if r['kind'] in ('none', 'fm'):
            E[name], curl = potential_of(r['kind'], r['depth'], r['width'], st)
            meta[name] = dict(nonconservative_fraction=curl)
        else:
            E[name] = energy_of(r['kind'], r['depth'], r['width'], st)
        E[name+'/flipped'] = -E[name]
        print('4a', name, meta.get(name, ''), flush=True)

    # Gate (§40): best SiT-EqM supervised/combined vs the stronger MLP, on final raw-weight R1-dev R².
    r1 = lambda r: r['evals'][-1]['raw']['R1-dev']['r2']  # raw weights (§40 amendment)
    eqm = {n: r1(r) for n, r in records.items() if r['kind'] in ('direct', 'dot', 'l2') and r['objective'] in ('supervised', 'combined')}
    mlp = {n: r1(r) for n, r in records.items() if r['kind'] == 'mlp'}
    seeds = [r1(r) for n, r in records.items() if r['kind'] == 'direct' and r['depth'] == 4]
    best, best_mlp = max(eqm, key=eqm.get), max(mlp, key=mlp.get)
    margin, seed_range = eqm[best]-mlp[best_mlp], float(np.ptp(seeds)) if len(seeds) > 1 else np.nan
    gate = dict(best_eqm=best, best_eqm_r2=eqm[best], best_mlp=best_mlp, best_mlp_r2=mlp[best_mlp], margin=margin,
                seed_range=seed_range, passed=bool(margin >= 0.05 and margin > seed_range))
    print('GATE', json.dumps(gate), flush=True)

    # 4b: supervised/combined energies (only if the gate passes)
    if gate['passed']:
        for name, r in records.items():
            if r['objective'] in ('supervised', 'combined'):
                E[name] = energy_of(r['kind'], r['depth'], r['width'], states[name]['raw'])
                print('4b', name, flush=True)
    pool.close()

    names = list(E)
    D = P.distances([E[n] for n in names])
    for n in names:  # clue-count invariance is exact on these pairs; any energy of k alone would score 0
        assert np.isfinite(D[names.index(n)]).all(), n
    L = P.score(D, n_boot=50 if SMOKE else 1000)
    if not SMOKE:
        np.savez_compressed(DIST, names=np.array(names), D=D)

    premise = lambda e: premise_check(e, P.boards, logp)

    result = dict(protocol='spec §40', smoke=SMOKE, n_pairs=len(P.A), gate=gate, energies={})
    init = [names.index(n) for n in names if n.startswith('init/')]
    result['null_band'] = {s: np.percentile(L[s][init, 0], [2.5, 97.5]).tolist() for s in L}
    for j, n in enumerate(names):
        row = dict(meta.get(n, {}), **{f'L_{s}': float(L[s][j, 0]) for s in L},
                   **{f'L_{s}_ci95': np.nanpercentile(L[s][j, 1:], [2.5, 97.5]).tolist() for s in L})
        if n in records or n == 'sampler_density' or (n.endswith('/flipped') and n[:-8] in records):
            row['premise'] = premise(E[n])
        result['energies'][n] = row

    # 4a comparisons: each label-free EqM arm vs Flow Matching (paired bootstrap; Holm across them).
    fm_name = next((n for n in names if n.startswith('fm/fm/')), None)
    tests = [dict(split=s, a=n, b=fm_name, **dict(zip(('dL', 'z', 'p'), landscape.paired_z(L[s][names.index(n)], L[s][names.index(fm_name)]))))
             for s in L for n in names if fm_name and n in records and n != fm_name
             and f"{records[n]['kind']}/{records[n]['objective']}" in LABEL_FREE]
    for t, rej in zip(tests, landscape.holm(np.array([t['p'] for t in tests]))):
        t['holm_reject'] = bool(rej)
    result['eqm_vs_fm'] = tests

    if gate['passed']:  # 4b: residual vs the isotonic S2 curve on ID
        blob = subprocess.run(['git', 'show', 'c0ce5a9:senior/thesis/experiments/sudoku/s2-results.json'], cwd=HERE,
                              check=True, capture_output=True).stdout
        ref = json.load(io.BytesIO(blob))['energies']
        pts = [(v['id']['r2'], v['L_id']) for n, v in ref.items() if n.startswith('trained/') and n.endswith('step10000')]
        assert len(pts) == 27
        curve = IsotonicRegression(out_of_bounds='clip').fit(*zip(*pts))
        id_boards = sudoku.decode(np.union1d(P.A[P.split == 'id'] @ sudoku.P5, P.B[P.split == 'id'] @ sudoku.P5))
        u_id = sudoku.solvedness(id_boards)
        idx = np.searchsorted(P.needed, id_boards @ sudoku.P5)
        res = []
        for n in names:
            if n in records and records[n]['objective'] in ('supervised', 'combined'):
                uhat = np.log(288)-E[n][idx]*states[n]['sd_u']
                r2 = float(1-np.sum((uhat-u_id)**2)/np.sum((u_id-u_id.mean())**2))
                f = float(curve.predict([r2])[0])
                rows = L['id'][names.index(n)]-f
                sd = np.nanstd(rows[1:])
                z = float(rows[0]/sd) if sd > 0 else 0.
                res.append(dict(name=n, r2_id=r2, L_id=float(L['id'][names.index(n), 0]), curve=f, residual=float(rows[0]),
                                ci95=np.nanpercentile(rows[1:], [2.5, 97.5]).tolist(), z=z, p=float(2*norm.sf(abs(z)))))
        family = [r for r in res if not CONFIRM or '/d4w' in r['name']]  # S3b: Holm over the d4 seeds only
        for r, rej in zip(family, landscape.holm(np.array([r['p'] for r in family]))):
            r['above'] = bool(rej and r['ci95'][0] > 0 and r['residual'] > SEED_RANGE_S2)
        result['above_curve'] = res
        if CONFIRM:
            oracle = L['id'][names.index('oracle'), 0]
            for r in res:
                r['L_over_oracle'] = float(r['L_id']/oracle)
            d2 = names.index(next(n for n in names if n.startswith('direct/supervised/d2w128/n64000/')))
            result['d4_vs_d2'] = [dict(a=n, **dict(zip(('dL', 'z', 'p'), landscape.paired_z(L['id'][names.index(n)], L['id'][d2]))))
                                  for n in names if n.startswith('direct/supervised/d4w')]
            result['confirmed'] = bool(all(r['above'] for r in family))

    print(json.dumps({n: {k: v for k, v in r.items() if k.startswith('L_') and not k.endswith('ci95')}
                      for n, r in result['energies'].items() if not n.startswith('init/')}, indent=0), flush=True)
    if SMOKE:
        print('SMOKE OK; nothing written')
    else:
        OUT.write_text(json.dumps(result, indent=1))
        print('wrote', OUT, DIST)



# ---- §41 (S4): score GPU dumps locally; reference curves; analysis -------------------------------
S4_OUT = HERE/'s4-landscape.jsonl'


def s4_pairs(graphs_path):
    """The S2 and S3b Pairs, checked against the graphs the GPU jobs evaluated on."""
    s2 = sudoku.s2_pairs()
    s2_codes = np.union1d(s2['A'] @ sudoku.P5, s2['B'] @ sudoku.P5)
    s3_train, _ = sudoku.pools(s2_codes)
    s3b = sudoku.fresh_pairs(20261120, np.union1d(s2_codes, s3_train @ sudoku.P5))
    out = {}
    with np.load(graphs_path) as z:
        for g, pr in (('s2', s2), ('s3b', s3b)):
            P = landscape.Pairs(pr['A'], pr['B'], pr['split'], pr['anchor_id'])
            assert np.array_equal(P.needed, z[f'{g}/needed']) and np.array_equal(P.edge_keys, z[f'{g}/edge_keys'])
            out[g] = P
    return out


def score_energy(P, e, n_boot, label_free):
    """L (point + replicates) per split for e (and −e when label-free), plus the premise check."""
    rows = [e, -e] if label_free else [e]
    L = P.score(P.distances(rows), n_boot=n_boot)
    out = dict(L={s: L[s][0].tolist() for s in L})
    if label_free:
        out['L_flipped'] = {s: L[s][1].tolist() for s in L}
        out['premise'] = premise_check(e, P.boards, log_p_sampler(P.boards))
    return out


def score_dumps(runs_dir, graphs_path, out=S4_OUT):
    """Score every new eval dump under runs_dir; append one row per (run, step, tag, graph) to S4_OUT.
    Bootstrap: 1000 replicates at the final step, 200 before (interim rows are descriptive)."""
    done = set()
    out = Path(out)
    if out.exists():
        done = {(r['run'], r['step'], r['tag'], r['graph']) for r in map(json.loads, out.read_text().splitlines())}
    pairs = None
    for path in sorted(Path(runs_dir).glob('*/evals/step-*.npz')):
        run, step = path.parents[1].name, int(path.stem.split('-')[1])
        kind, objective = run.split('-')[:2]
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        for tag in ('ema', 'raw'):
            for g in ('s2', 's3b'):
                if (run, step, tag, g) in done:
                    continue
                pairs = pairs or s4_pairs(graphs_path)
                P, row = pairs[g], dict(run=run, step=step, tag=tag, graph=g)
                if kind in ('none', 'fm'):
                    e, row['nonconservative_fraction'] = P.hodge(arrays[f'{tag}/{g}/work'].astype(np.float64))
                else:
                    e = arrays[f'{tag}/{g}/energy']
                row.update(score_energy(P, e, 1000 if step == fit.S4_STEPS else 200, objective != 'supervised'))
                if objective == 'supervised':
                    ends = np.union1d(P.A[P.split == 'id'] @ sudoku.P5, P.B[P.split == 'id'] @ sudoku.P5)
                    idx = np.searchsorted(P.needed, ends)
                    u = sudoku.solvedness(P.boards[idx])
                    uh = np.log(288)-e[idx].astype(np.float64)*fit_sd_u(graphs_path)
                    row['r2_id'] = float(1-np.sum((uh-u)**2)/np.sum((u-u.mean())**2))
                with open(out, 'a') as f:
                    f.write(json.dumps(row)+'\n')
                print('SCORED', run, step, tag, g, f"L_id {row['L']['id'][0]:+.3f}", flush=True)


def fit_sd_u(graphs_path):
    with np.load(Path(graphs_path).with_name('s4-data.npz')) as z:
        return float(z['sd_u'])


def s4_curves(graphs_path, out=HERE/'s4-curves.json'):
    """Reference curves per pair set: the noisy-oracle null (exact) and, for S2 pairs, the S2 fits."""
    assert not out.exists(), 'refusing to overwrite'
    pairs, res = s4_pairs(graphs_path), {}
    for g, P in pairs.items():
        res[g] = landscape.noisy_oracle(P, sudoku.solvedness(P.boards),
                                        sigmas=(0, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5))
        print(g, json.dumps([(r['sigma'], round(r['r2_id'], 3), round(r['L_id'], 3)) for r in res[g] if r['seed'] == 0]), flush=True)
    out.write_text(json.dumps(res, indent=1))



def s4_analyze(runs_dir, out=HERE/'s4-results.json'):
    """§41 analysis from S4_OUT, the curves and the runs' evals.jsonl. (b) supervised residuals vs the
    noisy-oracle and S2 isotonic curves (final step, EMA), paired anchor bootstrap, Holm; "above" needs
    CI > 0 and residual > 0.033 on both curves on S3b. (a) label-free: final-step L / flipped L with CIs,
    premise ρ, generative quality, Spearman across checkpoints; EqM vs FM paired tests, Holm."""
    rows = [json.loads(l) for l in S4_OUT.read_text().splitlines()]
    curves = json.loads((HERE/'s4-curves.json').read_text())
    blob = subprocess.run(['git', 'show', 'c0ce5a9:senior/thesis/experiments/sudoku/s2-results.json'], cwd=HERE,
                          check=True, capture_output=True).stdout
    ref = json.load(io.BytesIO(blob))['energies']
    s2pts = [(v['id']['r2'], v['L_id']) for n, v in ref.items() if n.startswith('trained/') and n.endswith('step10000')]
    iso = {'s2_curve': IsotonicRegression(out_of_bounds='clip').fit(*zip(*s2pts))}
    for g, pts in curves.items():
        iso[f'noisy_oracle/{g}'] = IsotonicRegression(out_of_bounds='clip').fit([r['r2_id'] for r in pts], [r['L_id'] for r in pts])
    quality = {}
    for path in Path(runs_dir).glob('*/evals.jsonl'):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            quality[(path.parent.name, r['step'])] = {t: r[t] for t in ('ema', 'raw')}
    key = {(r['run'], r['step'], r['tag'], r['graph']): r for r in rows}
    final = {run: max(st for (rr, st, _, _) in key if rr == run) for run in {r['run'] for r in rows}}
    done = {run for run in final if (Path(runs_dir)/run/'DONE').exists()}
    ci = lambda reps: np.nanpercentile(np.asarray(reps[1:], float), [2.5, 97.5]).tolist()
    res = dict(protocol='spec §41', final_step=final, done=sorted(done), supervised=[], label_free=[], eqm_vs_fm=[])

    # (b) supervised vs both curves
    for run in sorted(r for r in final if '-supervised-' in r):
        for g in ('s2', 's3b'):
            r = key.get((run, final[run], 'ema', g))
            if r is None:
                continue
            L = np.asarray(r['L']['id'], float)
            row = dict(run=run, step=final[run], graph=g, r2_id=r['r2_id'], L_id=float(L[0]), L_id_ci95=ci(L))
            for c in ('s2_curve', f'noisy_oracle/{g}'):
                f = float(iso[c].predict([r['r2_id']])[0])
                d = L-f
                sd = np.nanstd(d[1:])
                z = float(d[0]/sd) if sd > 0 else 0.
                row[c.split('/')[0]] = dict(curve=f, residual=float(d[0]), ci95=ci(d), z=z, p=float(2*norm.sf(abs(z))))
            res['supervised'].append(row)
    fam = [x for x in res['supervised'] if x['graph'] == 's3b']
    for c in ('s2_curve', 'noisy_oracle'):
        for x, rej in zip(fam, landscape.holm(np.array([x[c]['p'] for x in fam])) if fam else []):
            x[c]['holm_reject'] = bool(rej)
    for x in fam:
        x['above'] = all(x[c].get('holm_reject') and x[c]['ci95'][0] > 0 and x[c]['residual'] > SEED_RANGE_S2
                         for c in ('s2_curve', 'noisy_oracle'))

    # (a) label-free
    for run in sorted(r for r in final if '-supervised-' not in r):
        steps = sorted({st for (rr, st, t, g) in key if rr == run})
        for g in ('s2', 's3b'):
            r = key.get((run, final[run], 'ema', g))
            if r is None:
                continue
            q = quality.get((run, final[run]), {}).get('ema', {}).get('samples', {})
            traj = [(quality.get((run, st), {}).get(t, {}).get('samples', {}).get('valid'), key[(run, st, t, g)]['L_flipped']['id'][0])
                    for st in steps for t in ('ema', 'raw') if (run, st, t, g) in key]
            traj = [(v, l) for v, l in traj if v is not None]
            res['label_free'].append(dict(
                run=run, step=final[run], graph=g,
                **{f'L_{s}': float(r['L'][s][0]) for s in r['L']}, **{f'L_{s}_ci95': ci(r['L'][s]) for s in r['L']},
                **{f'flipped_L_{s}': float(r['L_flipped'][s][0]) for s in r['L_flipped']},
                **{f'flipped_L_{s}_ci95': ci(r['L_flipped'][s]) for s in r['L_flipped']},
                premise=r['premise'], nonconservative_fraction=r.get('nonconservative_fraction'),
                valid=q.get('valid'), k_tv=q.get('k_tv'), copies_train=q.get('copies_train'),
                spearman_validity_vs_flipped_L=float(spearmanr(*zip(*traj))[0]) if len(traj) > 2 else None))
    for g in ('s2', 's3b'):
        tests = []
        for run in sorted(final):
            kind, obj, size, seed = run.split('-')
            if obj != 'eqm_only':
                continue
            fm = f'fm-fm-{size}-{seed}'
            a, b = key.get((run, final[run], 'ema', g)), key.get((fm, final.get(fm, -1), 'ema', g))
            if a is None or b is None or final[run] != final[fm]:  # paired only at the same step (same replicate set)
                continue
            for s in a['L']:
                dL, z, pv = landscape.paired_z(np.asarray(a['L'][s], float), np.asarray(b['L'][s], float))
                tests.append(dict(graph=g, split=s, a=run, b=fm, dL=dL, z=z, p=pv))
        for t, rej in zip(tests, landscape.holm(np.array([t['p'] for t in tests])) if tests else []):
            t['holm_reject'] = bool(rej)
        res['eqm_vs_fm'] += tests
    out.write_text(json.dumps(res, indent=1))
    print('SUPERVISED (EMA, final step)')
    for x in res['supervised']:
        print(f"  {x['run']:24} {x['graph']:3} R2 {x['r2_id']:.3f} L {x['L_id']:+.3f}  vs noisy-oracle {x['noisy_oracle']['residual']:+.3f} "
              f"{[round(v, 3) for v in x['noisy_oracle']['ci95']]}  vs S2 {x['s2_curve']['residual']:+.3f}" + (f"  above={x['above']}" if 'above' in x else ''))
    print('LABEL-FREE (EMA, final step)')
    for x in res['label_free']:
        print(f"  {x['run']:24} {x['step']:6} {x['graph']:3} L {x['L_id']:+.3f} flip {x['flipped_L_id']:+.3f} {[round(v, 3) for v in x['flipped_L_id_ci95']]} "
              f"rho_k {x['premise']['within_k']:+.2f} valid {x['valid']} curl {x['nonconservative_fraction']}")
    print('EqM vs FM (Holm within pair set):', sum(t['holm_reject'] for t in res['eqm_vs_fm']), 'of', len(res['eqm_vs_fm']), 'rejected')
    return res


# ---- §44 (S6): the density-matched null ------------------------------------------------------------
DENSITY_OUT, DENSITY_SIGMAS = HERE/'s6-density-curve.json', (0, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5)


def density_curve(graphs_path, out=DENSITY_OUT, sigmas=None, seeds=(0, 1, 2)):
    """§44: E = −log p + σ·sd(log p)·ε, i.i.d. per board. Rows of (sigma, seed, premise ρ, flipped L per split).
    The fit axis is the within-k premise ρ, the statistic already reported for every trained model."""
    assert not Path(out).exists(), 'refusing to overwrite'
    res = {}
    for g, P in s4_pairs(graphs_path).items():
        logp = log_p_sampler(P.boards)
        energies, rows = [], []
        for sigma in (DENSITY_SIGMAS if sigmas is None else sigmas):
            for seed in seeds:
                e = -logp+sigma*logp.std()*np.random.default_rng(seed).standard_normal(len(logp))
                rows.append(dict(sigma=float(sigma), seed=seed, premise=premise_check(e, P.boards, logp)['within_k']))
                energies.append(-e)  # flipped orientation, as density predicts
        L = P.score(P.distances(energies), n_boot=0)
        for j, r in enumerate(rows):
            r.update({f'L_flipped_{s}': float(L[s][j, 0]) for s in L})
        res[g] = rows
        print(g, json.dumps([(r['sigma'], round(r['premise'], 3), round(r['L_flipped_id'], 3)) for r in rows if r['seed'] == 0]), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


def beyond_density(runs_dir, out=HERE/'s6-results.json', curve_path=DENSITY_OUT):
    """§44: place each final-step label-free run on its pair set's density curve. Residual = flipped L −
    curve(premise ρ), with the stored anchor bootstrap; Holm over the eight dot/direct runs per pair set."""
    assert not Path(out).exists(), 'refusing to overwrite'
    curve = json.loads(Path(curve_path).read_text())
    iso = {g: IsotonicRegression(out_of_bounds='clip', increasing=True).fit([r['premise'] for r in pts],
                                                                           [r['L_flipped_id'] for r in pts])
           for g, pts in curve.items()}
    rows = [json.loads(l) for l in S4_OUT.read_text().splitlines()]
    key = {(r['run'], r['step'], r['tag'], r['graph']): r for r in rows}
    final = {run: max(st for (rr, st, _, _) in key if rr == run) for run in {r['run'] for r in rows}}
    res = dict(protocol='spec §44', sigmas=list(DENSITY_SIGMAS), runs=[])
    for run in sorted(r for r in final if '-supervised-' not in r):
        for g in curve:
            r = key.get((run, final[run], 'ema', g))
            if r is None or 'premise' not in r:
                continue
            L = np.asarray(r['L_flipped']['id'], float)
            rho = r['premise']['within_k']
            c = float(iso[g].predict([rho])[0])
            d = L-c
            sd = np.nanstd(d[1:])
            z = float(d[0]/sd) if sd > 0 else 0.
            res['runs'].append(dict(run=run, graph=g, step=final[run], premise=rho, L_flipped=float(L[0]),
                                    curve=c, residual=float(d[0]),
                                    ci95=np.nanpercentile(d[1:], [2.5, 97.5]).tolist() if len(d) > 1 else None,
                                    z=z, p=float(2*norm.sf(abs(z)))))
    for g in curve:  # Holm within each pair set, over the dot/direct family only
        fam = [x for x in res['runs'] if x['graph'] == g and x['run'].split('-')[0] in ('dot', 'direct')]
        for x, rej in zip(fam, landscape.holm(np.array([x['p'] for x in fam]))):
            x['holm_reject'] = bool(rej)
    above = {}
    for arm in ('dot', 'direct'):
        fam = [x for x in res['runs'] if x['run'].startswith(arm+'-')]
        above[arm] = bool(fam) and all(x.get('holm_reject') and x['residual'] > 0 for x in fam)
    res['above_density_curve'] = above
    res['reading'] = ('no arm beyond density: the label-free landscape is the density landscape' if not any(above.values())
                      else f"beyond density: {[a for a, v in above.items() if v]}")
    Path(out).write_text(json.dumps(res, indent=1))
    for x in res['runs']:
        print(f"{x['run']:26} {x['graph']:4} ρ {x['premise']:.3f} flipped L {x['L_flipped']:+.3f} curve {x['curve']:+.3f} "
              f"residual {x['residual']:+.3f} holm {x.get('holm_reject')}")
    print(json.dumps({k: res[k] for k in ('above_density_curve', 'reading')}, indent=1))


if __name__ == '__main__':
    if '--dumps' in sys.argv:  # python landscape_test.py --dumps RUNSDIR GRAPHS.npz [OUT.jsonl]
        i = sys.argv.index('--dumps')
        score_dumps(sys.argv[i+1], sys.argv[i+2], *sys.argv[i+3:i+4])
    elif '--s4-analyze' in sys.argv:  # python landscape_test.py --s4-analyze RUNSDIR
        s4_analyze(sys.argv[sys.argv.index('--s4-analyze')+1])
    elif '--s4-curves' in sys.argv:  # python landscape_test.py --s4-curves GRAPHS.npz
        s4_curves(sys.argv[sys.argv.index('--s4-curves')+1])
    elif '--density-curve' in sys.argv:  # §44: python landscape_test.py --density-curve GRAPHS.npz
        density_curve(sys.argv[sys.argv.index('--density-curve')+1])
    elif '--beyond-density' in sys.argv:  # §44: python landscape_test.py --beyond-density RUNSDIR [OUT CURVE]
        i = sys.argv.index('--beyond-density')
        beyond_density(sys.argv[i+1], *sys.argv[i+2:i+4])
    elif '--density-refine' in sys.argv:  # §44 robustness: denser sigma grid near the models' rho
        density_curve(sys.argv[sys.argv.index('--density-refine')+1], out=HERE/'s6-density-extra.json',
                      sigmas=(0.05, 0.12, 0.15, 0.18, 0.22, 0.25, 0.3), seeds=(0, 1, 2, 3, 4))
    else:
        main()
