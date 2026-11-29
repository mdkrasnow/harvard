"""G2 (spec §47): GB1 Phase 2, the label-free arm.

"Label-free" for a protein means a generative density over the *support of viable genotypes* — the
analogue of the Sudoku arm's density over valid grids. Training sees which measured genotypes clear
the §45 floor and nothing else; fitness magnitudes are never shown. The matched null is an exact
pairwise Potts density fit to the same support, which carries the same one bit per genotype.

Every predictor is read out the same way: isotonic regression of fitness on −E, fit on an inner
split of the training folds only, so the evolvability margin (0.05 of wild-type) means the same
thing for a density and for a regression.

    python g1_eqm.py --self-test             # Potts recovery, encoding, split and readout checks
    python g1_eqm.py --potts DATA            # the null alone -> g2-potts.json
    python g1_eqm.py --p2-smoke DATA         # tiny CPU run of every arm; resume check; writes nothing
    python g1_eqm.py --p2-run INDEX OUTDIR DATA   # one of the 40 runs (array task), preemption-safe
    python g1_eqm.py --p2-analyze OUTDIR DATA     # -> g2-results.json
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

from audit import AA, FLOOR
import gb1

HERE = Path(__file__).resolve().parent
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
DIGITS = np.stack([(np.arange(160000)//20**p) % 20 for p in (3, 2, 1, 0)], 1)
SITE39 = 20**3

P2_FOLDS = ('K', 'C', 'W', 'I', 'M')  # §46 pairwise-score percentiles 10/30/50/70/90, fixed in §47
P2_ARMS = (('direct', 'eqm_only'), ('dot', 'eqm_only'), ('direct', 'combined'), ('dot', 'combined'))
P2_SEEDS = (0, 1)
P2_GRID = [dict(kind=k, objective=o, fold=v, seed=s)
           for k, o in P2_ARMS for v in P2_FOLDS for s in P2_SEEDS]
P2_SIZE, P2_STEPS, P2_EVALS, P2_EMA, P2_LR = (6, 256), 20000, (5000, 10000, 20000), 0.999, 1e-4
INNER_FRAC, SPLIT_SEED = 0.1, 20261128
POTTS_L2, POTTS_STEPS, POTTS_LR = (1e-4, 1e-3, 1e-2, 1e-1, 1.0), 1000, 0.1
POTTS_CV_GROUPS, POTTS_CV_STEPS = 4, 500  # cross-residue penalty selection (§47 amendment); 500 steps
# is converged: nll is flat to 4 decimals and the score ordering stable to rho 0.9994 out to 4,000 steps
NOISE_SIGMAS, NOISE_SEEDS = (0, 0.25, 0.5, 1, 2, 4), (0, 1, 2)


def _fit():
    sys.path.insert(0, str(HERE.parent/'sudoku'))
    import fit
    return fit


def image(G):
    """(N, 21, 4, 4) float32 one-hot: cells 0–3 are the four sites over 20 residue channels,
    cells 4–15 are the padding channel 20."""
    cells = np.c_[DIGITS[G], np.full((len(G), 12), 20)]
    return np.eye(21, dtype=np.float32)[cells].reshape(len(G), 4, 4, 21).transpose(0, 3, 1, 2)


def split(F, fold, seed=SPLIT_SEED):
    """(train, inner, viable_train) genotype ids. `inner` is a random INNER_FRAC of the measured
    genotypes outside the fold, reserved for the readout, checkpoint selection and the Potts penalty."""
    a = AA.index(fold) if isinstance(fold, str) else fold
    out = np.flatnonzero(~np.isnan(F) & ((np.arange(160000)//SITE39) % 20 != a))
    rng = np.random.default_rng(seed+a)
    perm = rng.permutation(len(out))
    n = int(round(INNER_FRAC*len(out)))
    inner, train = out[perm[:n]], np.sort(out[perm[n:]])
    viable = train[F[train] >= FLOOR]
    return train, np.sort(inner), viable


def readout(e_inner, f_inner, e_all):
    """Isotonic fitness-on-(−E), fit on the inner split only, applied everywhere. A collapsed (constant)
    readout means −E and fitness are not positively ordered on the inner split -- usually a sign error,
    never a score -- so it raises instead of returning a silently unscoreable predictor."""
    iso = IsotonicRegression(out_of_bounds='clip').fit(-np.asarray(e_inner), np.asarray(f_inner))
    out = iso.predict(-np.asarray(e_all))
    if np.ptp(iso.predict(-np.asarray(e_inner))) == 0:
        raise ValueError('isotonic readout collapsed to a constant: -E is not increasing in fitness')
    return out


def calibrate(kind, e_inner, f_inner, e_all):
    """Map an energy to fitness units on the inner split only. `isotonic` is the registered readout.
    `linear` is the §47 amendment-2 sensitivity: least squares of fitness on −E, which is strictly
    increasing where the isotonic fit is piecewise constant, so the m = 0.05 margin is applied against
    a uniform scale instead of against pool boundaries placed by inner-split noise. Both raise on a
    non-positive relationship, so a collapse is recorded identically and is never retried."""
    if kind == 'isotonic':
        return readout(e_inner, f_inner, e_all)
    assert kind == 'linear', kind
    slope, intercept = np.polyfit(-np.asarray(e_inner), np.asarray(f_inner), 1)
    if not slope > 0:
        raise ValueError(f'linear readout is not increasing in -E (slope {slope:.3g})')
    return slope*(-np.asarray(e_all))+intercept


def auroc(score, positive):
    """P(score higher for a positive than for a negative), ties at half."""
    _, start, cnt = np.unique(np.sort(score), return_index=True, return_counts=True)
    mid = np.repeat(start+(cnt-1)/2, cnt)+1.0  # average rank within each tie group
    r = mid[np.argsort(np.argsort(score, kind='stable'), kind='stable')]
    p, n = positive.sum(), (~positive).sum()
    return float((r[positive].sum()-p*(p+1)/2)/(p*n)) if p and n else float('nan')


def potts_score(viable, support, l2, order=2, steps=POTTS_STEPS, lr=POTTS_LR, device='cpu'):
    """Exact regularized maximum-likelihood pairwise density over the four categorical sites, fit to
    `viable` with the partition function summed over `support`. Returns the unnormalized log-density
    over all 160,000 genotypes (normalization is a constant, and every downstream use is monotone).

    The objective is strictly convex (L2 breaks the Potts gauge), so the optimum is unique and the fit
    must be reproducible. In float32 with multithreaded reductions it was not: identical (l2, steps)
    gave walk-gain scores differing by up to 0.11, because summation order varies and the error is
    amplified along the directions L2 pins only weakly. float64 with one thread removes the variation
    at its source instead of averaging over it. `self_test` asserts bit-identical refits."""
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _potts_score(torch, viable, support, l2, order, steps, lr, device)
    finally:
        torch.set_num_threads(threads)


def _potts_score(torch, viable, support, l2, order, steps, lr, device):
    f64 = dict(dtype=torch.float64, device=device)
    d = torch.from_numpy(DIGITS).long().to(device)
    h = torch.zeros(4, 20, requires_grad=True, **f64)
    params = [h]
    J = None
    if order == 2:
        J = torch.zeros(len(PAIRS), 20, 20, requires_grad=True, **f64)
        params.append(J)
    sites = torch.arange(4, device=device)
    vi = torch.from_numpy(np.asarray(viable)).long().to(device)
    si = torch.from_numpy(np.asarray(support)).long().to(device)

    def score(idx):
        dd = d[idx]
        s = h[sites, dd].sum(1)
        if J is not None:
            for p, (i, j) in enumerate(PAIRS):
                s = s+J[p, dd[:, i], dd[:, j]]
        return s

    opt = torch.optim.Adam(params, lr=lr)
    logn, nll = float(np.log(len(si))), torch.zeros(())
    for _ in range(steps):
        nll = -score(vi).mean()+torch.logsumexp(score(si), 0)-logn
        loss = nll+l2*sum((p*p).sum() for p in params)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return score(torch.arange(160000, device=device)).cpu().numpy(), float(nll)



def potts(F, fold, order=2, l2s=POTTS_L2, cv_groups=POTTS_CV_GROUPS, cv_steps=POTTS_CV_STEPS, **kw):
    """Fit the null for one fold. The L2 penalty is chosen by cross-residue CV *within* the training
    folds: groups of site-39 residues are held out and scored by the held-out residues' viable
    log-likelihood. This matches the §46 ridge, whose penalty comes from GroupKFold grouped on site 39.
    Selecting on a random inner split instead leaves the 2,400 couplings under-regularized for the
    unseen-residue shift the model is actually evaluated under (§47 amendment, 2026-11-28).

    Returns (log-density over all 160,000 genotypes, info)."""
    train, _, viable = split(F, fold)
    s39 = (np.arange(160000)//SITE39) % 20
    groups = np.array_split(np.random.default_rng(SPLIT_SEED).permutation(np.unique(s39[train])),
                            cv_groups)
    best = (-np.inf, l2s[0])
    for l2 in l2s:
        ll = 0.0
        for g in groups:
            held = np.isin(s39, g)
            # Merge rather than pass steps= alongside **kw: a caller naming any argument this
            # wrapper also binds would otherwise raise TypeError. CV fits are deliberately
            # shorter than the final refit, so cv_steps wins here by construction.
            s, _ = potts_score(viable[~held[viable]], train[~held[train]], l2, order=order,
                               **{**kw, 'steps': cv_steps})
            hv, hs = viable[held[viable]], train[held[train]]
            ll += float(s[hv].mean()-logsumexp(s[hs])+np.log(len(hs)))
        if ll > best[0]:
            best = (ll, l2)
    s, nll = potts_score(viable, train, best[1], order=order, **kw)
    return s, dict(l2=best[1], cv_loglik=best[0]/cv_groups, train_nll=nll, order=order,
                   cv_groups=cv_groups)


def p2_train(cfg, F, run_dir, device, steps=P2_STEPS, evals=P2_EVALS, size=P2_SIZE, stop_at=None):
    """One §47 run. The label-free arm trains on the viable support only and sees no fitness; the
    combined arm trains on every measured training genotype, as the §46 ridge baselines do.
    Checkpoints every fit.CKPT_SECONDS and on SIGTERM, resumes from the newest, writes
    energy-<step>.npz (EMA and live energies over all 160,000) and DONE."""
    import copy
    import signal
    import torch
    fit = _fit()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir/'DONE').exists():
        return 'done'
    if device == 'cuda':
        fit._gpu_settings()
    train, _, viable = split(F, cfg['fold'])
    pool = viable if cfg['objective'] == 'eqm_only' else train
    Xall = image(np.arange(160000))
    mu, sd = Xall[train].mean((0, 2, 3), keepdims=True), Xall[train].std((0, 2, 3), keepdims=True)
    X = torch.from_numpy((Xall-mu)/np.maximum(sd, 1e-6)).to(device)
    m, s = F[train].mean(), F[train].std()
    T = torch.tensor(np.nan_to_num((F-m)/s), dtype=torch.float32, device=device)
    model = fit.make(cfg['kind'], *size, 0, num_heads=max(1, size[1]//64), in_channels=21).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=P2_LR, weight_decay=0)
    draws, step = np.random.default_rng(cfg['seed']), 0
    torch.manual_seed(cfg['seed'])
    state = fit._newest_checkpoint(run_dir)
    if state is not None:
        model.load_state_dict(state['model'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        draws.bit_generator.state = state['draws']
        torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng']:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        step = state['step']
    stop = []
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, lambda *_: stop.append(1))
    y = torch.zeros(fit.BATCH, dtype=torch.long, device=device)
    last = time.perf_counter()

    def energies(net):
        net.eval()
        with torch.no_grad():
            return torch.cat([fit.energy(net, X[i:i+4096])
                              for i in range(0, len(X), 4096)]).float().cpu().numpy()

    while step < steps:
        model.train()
        idx = torch.from_numpy(pool[draws.integers(len(pool), size=fit.BATCH)]).to(device)
        l = fit.loss(model, cfg['kind'], cfg['objective'], X[idx], T[idx], y)
        if not torch.isfinite(l):
            raise FloatingPointError(f'NaN/inf loss at step {step+1}')
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        fit.update_ema(ema, model, P2_EMA)
        step += 1
        if stop_at == step:
            stop.append(1)
        if stop or step in evals or time.perf_counter()-last > fit.CKPT_SECONDS or step == steps:
            fit._save_checkpoint(run_dir, step, model, ema, opt, draws)
            last = time.perf_counter()
            if stop:
                return 'stopped'
        if step in evals:
            np.savez(run_dir/f'energy-{step:07d}.npz', ema=energies(ema), raw=energies(model))
            print(json.dumps(dict(run=run_dir.name, step=step, loss=float(l))), flush=True)
    (run_dir/'DONE').write_text(json.dumps(dict(step=step)))
    return 'done'


def p2_name(c):
    return f"{c['kind']}-{c['objective']}-{c['fold']}-s{c['seed']}"


def score_one(F, folds, fold, fhat):
    """Walk-gain score and fit for one fold, using the §46 metric unchanged."""
    a = AA.index(fold)
    keep, folds.evaluable = folds.evaluable, [a]
    try:
        r = folds.score({a: fhat})['folds'][0]
    finally:
        folds.evaluable = keep
    return r


def fit_nulls(F, folds, save_to=None, curve=True):
    """The matched Potts density and the independent-site profile, scored on each §47 fold. With
    `curve`, also the registered secondary sweep: Gaussian noise on the Potts log-density traces
    (viability agreement, walk-gain score), the curve an EqM energy must sit above.

    Returns ({'potts': {fold: row}, 'profile': {fold: row}}, [curve rows])."""
    potts_r, profile_r, curve_r = {}, {}, []
    by_name = dict(potts=potts_r, profile=profile_r)
    for v in P2_FOLDS:
        _, inner, _ = split(F, v)
        nodes = folds.cubes[AA.index(v)][0]
        alive = (np.nan_to_num(F[nodes], nan=-1) >= FLOOR)
        keep = {}
        for name, order in (('potts', 2), ('profile', 1)):
            # The null is EVIDENCE, so store it and reuse it rather than refitting. potts_score is
            # single-thread float64 and self_test asserts bit-identical refits, so the fit is
            # deterministic ON ONE MACHINE -- but walk_gain is Spearman ρ of an evolvability DP, a
            # DISCONTINUOUS functional of the energy: last-bit differences from a different CPU's
            # reduction order reshape the improvement DAG and move ρ. Refitting on sapphire moved the
            # order-2 null's mean ρ 0.175 -> 0.120 while its smooth statistics (r², AUROC) held to
            # ±0.006, which is the signature of that discontinuity, not of a bad fit. Caching the
            # energy makes every later comparison reference one fixed artifact and removes the whole
            # cross-hardware drift class; order 1 is unaffected in practice (ρ reproduced exactly).
            cache = None if save_to is None else Path(save_to)/f'{name}-{v}.npz'
            if cache is not None and cache.exists():
                z = np.load(cache, allow_pickle=False)
                E, info = z['E'], json.loads(str(z['info']))
                info['cached'] = True
            else:
                s, info = potts(F, v, order=order)
                E = -s  # `potts` returns a LOG-DENSITY (higher = viable); the readout takes an energy
                if cache is not None:
                    np.savez(cache, E=E, info=json.dumps(info))
            r = score_one(F, folds, v, readout(E[inner], F[inner], E))
            r.update(info, viability_auroc=auroc(-E[nodes], alive))
            by_name[name][v] = r
            keep[name] = E
            print(name, v, 'walk %.3f r2 %+.3f auroc %.3f l2 %g'
                  % (r['walk_gain'], r['r2'], r['viability_auroc'], info['l2']), flush=True)
        if curve:
            sd = keep['potts'][~np.isnan(F)].std()
            for sig in NOISE_SIGMAS:
                for seed in (NOISE_SEEDS if sig else (0,)):
                    E = keep['potts']+sig*sd*np.random.default_rng(seed).standard_normal(160000)
                    try:
                        r = score_one(F, folds, v, readout(E[inner], F[inner], E))
                        row = dict(walk_gain=r['walk_gain'], r2=r['r2'], collapsed=False)
                    except ValueError:  # pure-noise end of the sweep: the readout has no ordering left
                        row = dict(walk_gain=0.0, r2=0.0, collapsed=True)
                    curve_r.append(dict(fold=v, sigma=sig, seed=seed, **row,
                                        viability_auroc=auroc(-E[nodes], alive)))
            print('  curve', v, [round(c['walk_gain'], 2) for c in curve_r if c['fold'] == v], flush=True)
    return dict(potts=potts_r, profile=profile_r), curve_r


def p2_analyze(root, data_dir):
    """Checkpoint selection on the inner split, then the §47 primary comparisons."""
    out = HERE/'g2-results.json'
    assert not out.exists(), 'refusing to overwrite'
    root = Path(root)
    # Read every external input BEFORE any compute. This file is the §46 reference and was previously
    # read only at the end, after the null refit and all 40 run scorings: a missing g1-results.json
    # therefore cost the whole analysis (job 64596502, FileNotFoundError at 22 min with nothing
    # written). Validating inputs up front makes the failure free instead of expensive -- the
    # precondition belongs where it can still be cheaply violated.
    pw = {f['fold']: f['walk_gain'] for f in
          json.loads((HERE/'g1-results.json').read_text())['pairwise']['folds']}
    F = gb1.load(data_dir)
    folds = gb1.Folds(F)
    res = dict(protocol='spec §47', folds=list(P2_FOLDS), arms=[list(a) for a in P2_ARMS],
               seeds=list(P2_SEEDS))
    runs = {}
    nulls, curve = fit_nulls(F, folds, save_to=root)

    for cfg in P2_GRID:  # EqM arms: select the eval step by inner-split calibrated R²
        d = root/p2_name(cfg)
        if not (d/'DONE').exists():
            print('MISSING', p2_name(cfg), flush=True)
            continue
        _, inner, _ = split(F, cfg['fold'])
        nodes = folds.cubes[AA.index(cfg['fold'])][0]
        alive = (F[nodes] >= FLOOR) & ~np.isnan(F[nodes])
        pick, last = None, None
        for step in P2_EVALS:
            p = d/f'energy-{step:07d}.npz'
            if not p.exists():
                continue
            e = np.load(p)['ema']
            last = (step, e)
            try:  # nothing supervises the sign of a label-free energy; a collapse here is a result
                fh = readout(e[inner], F[inner], e)
            except ValueError:
                print('COLLAPSED', p2_name(cfg), step, flush=True)
                continue
            r2 = float(1-np.var(fh[inner]-F[inner])/np.var(F[inner]))
            if pick is None or r2 > pick[0]:
                pick = (r2, step, fh, e)
        assert last is not None, f'no eval dumps in {d}'
        if pick is None:  # every checkpoint's energy is non-monotone in fitness: no ranking ability
            r = dict(fold=cfg['fold'], n=0, walk_gain=0.0, r2=0.0, collapsed=True, step=last[0],
                     inner_r2=0.0)
            r.update(cfg, viability_auroc=auroc(-last[1][nodes], alive))
        else:
            r = score_one(F, folds, cfg['fold'], pick[2])
            r.update(step=pick[1], inner_r2=pick[0], collapsed=False, **cfg,
                     viability_auroc=auroc(-pick[3][nodes], alive))
        runs[p2_name(cfg)] = r
        print(p2_name(cfg), 'step %d walk %.3f r2 %+.3f' % (r['step'], r['walk_gain'], r['r2']), flush=True)

    def cell(kind, obj, v):  # seeds averaged within an arm × fold cell, as registered
        w = [runs[p2_name(dict(kind=kind, objective=obj, fold=v, seed=s))]['walk_gain']
             for s in P2_SEEDS if p2_name(dict(kind=kind, objective=obj, fold=v, seed=s)) in runs]
        return float(np.mean(w)) if w else None

    comp = {}
    for name, left, right in (
            ('direct_labelfree_vs_potts', ('direct', 'eqm_only'), 'potts'),
            ('dot_labelfree_vs_potts', ('dot', 'eqm_only'), 'potts'),
            ('direct_vs_dot_labelfree', ('direct', 'eqm_only'), ('dot', 'eqm_only')),
            ('direct_labelfree_vs_ridge', ('direct', 'eqm_only'), 'ridge'),
            ('dot_labelfree_vs_ridge', ('dot', 'eqm_only'), 'ridge'),
            ('direct_combined_vs_labelfree', ('direct', 'combined'), ('direct', 'eqm_only')),
            ('dot_combined_vs_labelfree', ('dot', 'combined'), ('dot', 'eqm_only'))):
        per = {}
        for v in P2_FOLDS:
            a = cell(*left, v)
            b = (nulls['potts'][v]['walk_gain'] if right == 'potts' else
                 pw[v] if right == 'ridge' else cell(*right, v))
            if a is not None and b is not None:
                per[v] = round(a-b, 4)
        comp[name] = dict(per_fold=per, mean=round(float(np.mean(list(per.values()))), 4) if per else None,
                          n_folds=len(per), all_same_sign=bool(per) and len(set(np.sign(list(per.values())))) == 1)
    res.update(nulls, runs=runs, curve=curve, comparisons=comp)
    res['pairwise_ridge'] = pw
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(comp, indent=1))


def p2_rescore(root, data_dir):
    """§47 amendment 2: rescore the nulls and all 40 runs under both calibrations from the cached
    energies -- no retraining, no refit penalties, no new hyperparameter selection -- plus the
    ridge-through-isotonic fair-instrument control. The registered isotonic result stays primary."""
    out = HERE/'g2-rescore.json'
    assert not out.exists(), 'refusing to overwrite'
    root, F = Path(root), gb1.load(data_dir)
    folds = gb1.Folds(F)
    res = dict(protocol='spec §47 amendment 2', calibrations=['isotonic', 'linear'])

    for calib in res['calibrations']:
        nulls, runs = {}, {}
        for name in ('potts', 'profile'):
            nulls[name] = {}
            for v in P2_FOLDS:
                cache = root/f'{name}-{v}.npz'
                assert cache.exists(), f'{cache} missing: the null must be the cached artifact'
                E = np.load(cache, allow_pickle=False)['E']
                _, inner, _ = split(F, v)
                try:
                    nulls[name][v] = score_one(F, folds, v, calibrate(calib, E[inner], F[inner], E))
                except ValueError:
                    nulls[name][v] = dict(fold=v, walk_gain=0.0, r2=0.0, collapsed=True)
            print(calib, name, {v: round(nulls[name][v]['walk_gain'], 3) for v in P2_FOLDS}, flush=True)

        for cfg in P2_GRID:  # eval step selected under the SAME calibration it is scored under
            d = root/p2_name(cfg)
            if not (d/'DONE').exists():
                continue
            _, inner, _ = split(F, cfg['fold'])
            pick = None
            for step in P2_EVALS:
                p = d/f'energy-{step:07d}.npz'
                if not p.exists():
                    continue
                e = np.load(p)['ema']
                try:
                    fh = calibrate(calib, e[inner], F[inner], e)
                except ValueError:
                    continue
                r2 = float(1-np.var(fh[inner]-F[inner])/np.var(F[inner]))
                if pick is None or r2 > pick[0]:
                    pick = (r2, step, fh)
            if pick is None:
                runs[p2_name(cfg)] = dict(**cfg, walk_gain=0.0, r2=0.0, collapsed=True, step=None)
            else:
                r = score_one(F, folds, cfg['fold'], pick[2])
                r.update(cfg, step=pick[1], inner_r2=pick[0], collapsed=False)
                runs[p2_name(cfg)] = r
        res[calib] = dict(nulls=nulls, runs=runs, arms={
            f'{k}-{o}': {v: round(float(np.mean([runs[p2_name(dict(kind=k, objective=o, fold=v, seed=s))]['walk_gain']
                                                 for s in P2_SEEDS])), 4) for v in P2_FOLDS}
            for k, o in P2_ARMS})
        for a, cells in res[calib]['arms'].items():
            print('  %-18s %s mean %+.4f' % (a, cells, float(np.mean(list(cells.values())))), flush=True)

    # Fair-instrument control: the §46 ridge is the one predictor that never paid the readout cost,
    # because it already predicts fitness. Passing it through the registered isotonic readout is the
    # only way to put the bar and the supervised reference on one instrument.
    keep = folds.evaluable
    folds.evaluable = [AA.index(v) for v in P2_FOLDS]
    try:
        pred = gb1.ridge(folds, 2, cache_dir=root)
        ctrl = {}
        for v in P2_FOLDS:
            a = AA.index(v)
            _, inner, _ = split(F, v)
            raw = score_one(F, folds, v, pred[a])
            iso = score_one(F, folds, v, readout(-pred[a][inner], F[inner], -pred[a]))
            ctrl[v] = dict(no_readout=raw['walk_gain'], through_isotonic=iso['walk_gain'],
                           cost=round(raw['walk_gain']-iso['walk_gain'], 4))
            print('  ridge', v, ctrl[v], flush=True)
    finally:
        folds.evaluable = keep
    res['ridge_control'] = dict(per_fold=ctrl, mean_cost=round(float(np.mean(
        [c['cost'] for c in ctrl.values()])), 4))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({c: {a: round(float(np.mean(list(cells.values()))), 4)
                          for a, cells in res[c]['arms'].items()} for c in res['calibrations']}
                     | {'ridge_mean_cost': res['ridge_control']['mean_cost']}, indent=1))


P2_PROBE_T = 0.5  # a mid-path corruption level, squarely inside the training t distribution


def p2_support_probe(root, data_dir, t=P2_PROBE_T):
    """§47 amendment 3: is the label-free confound a property of EqM, or of this support geometry?

    §47 recorded that the eqm_only arms reach viability AUROC 0.65 against the nulls' 0.89 and read
    that as "these label-free fits are poor densities". That reading assumes the transport objective
    is even identified on a discrete support. It may not be. The corruption is Gaussian, so a training
    path runs from white noise to a viable one-hot image; the loss is driven by distinguishing where
    on that path a point lies. But a NON-viable genotype is also an exact one-hot image, with the same
    norm, the same per-site simplex structure and the same distance to noise as a viable one. Nothing
    in the objective forces the energy to separate the 23% viable one-hots from the other 77%: a model
    that has learned "clean one-hot" versus "corrupted" has already explained almost all of the loss.
    Viability is then a second-order refinement the objective barely pays for.

    If that is right, each eqm_only energy should discriminate clean-from-corrupt near-perfectly while
    discriminating viable-from-dead barely at all, and the gap is a property of the task, not a failed
    fit. The combined arm is the control: its supervised term is what buys viability, so it should score
    high on both. Also reported is how much of the null structure the label-free energy recovers (rho
    against the cached profile and Potts energies), which separates "learned nothing" from "learned the
    marginals but not the couplings". Forward passes only, no training. Writes g2-support.json."""
    import torch
    fit = _fit()
    root, out = Path(root), HERE/'g2-support.json'
    assert not out.exists(), 'refusing to overwrite'
    F = gb1.load(data_dir)
    folds = gb1.Folds(F)
    Xall = image(np.arange(160000))
    res = dict(protocol='spec §47 amendment 3', corrupt_t=t, runs={})
    for cfg in [c for c in P2_GRID if c['seed'] == 0]:
        name = p2_name(cfg)
        state = fit._newest_checkpoint(root/name)
        if state is None:
            print('  no checkpoint', name, flush=True)
            continue
        train, _, viable = split(F, cfg['fold'])
        mu, sd = Xall[train].mean((0, 2, 3), keepdims=True), Xall[train].std((0, 2, 3), keepdims=True)
        X = torch.from_numpy((Xall-mu)/np.maximum(sd, 1e-6))
        net = fit.make(cfg['kind'], *P2_SIZE, 0, num_heads=max(1, P2_SIZE[1]//64), in_channels=21)
        net.load_state_dict(state['ema'])
        net.eval()

        def energies(Z):
            with torch.no_grad():
                return torch.cat([fit.energy(net, Z[i:i+4096])
                                  for i in range(0, len(Z), 4096)]).float().numpy()

        # Raw `fit.energy`, NOT negated: p2_analyze scores auroc(-e, alive) on exactly this array and
        # readout() takes it directly, so the probe must carry the same orientation or every statistic
        # comes back reflected (AUROC -> 1-AUROC, rho -> -rho) and reads as a sign-inverted model.
        E = energies(X)
        nodes = folds.cubes[AA.index(cfg['fold'])][0]
        alive = (np.nan_to_num(F[nodes], nan=-1) >= FLOOR)
        # The clean/corrupt contrast uses the SAME genotypes on both sides, corrupted along the
        # training path x_t = t*x1 + (1-t)*x0, so the only difference is distance from the support.
        g = np.random.default_rng(cfg['seed']).choice(np.flatnonzero(folds.measured), 8000, replace=False)
        gen = torch.Generator().manual_seed(cfg['seed'])
        Xc = t*X[g] + (1-t)*torch.randn(X[g].shape, generator=gen)
        Ec, Eg = energies(Xc), E[g]
        r = dict(step=int(state['step']), viability_auroc=auroc(-E[nodes], alive),
                 clean_vs_corrupt_auroc=auroc(np.r_[-Eg, -Ec],
                                              np.r_[np.ones(len(g), bool), np.zeros(len(g), bool)]))
        for null in ('potts', 'profile'):
            z = np.load(root/f'{null}-{cfg["fold"]}.npz', allow_pickle=False)
            r[f'rho_vs_{null}'] = gb1.Folds._rho(E[viable], z['E'][viable])
        r['frac_viable'] = float(alive.mean())
        res['runs'][name] = r
        out.write_text(json.dumps(res, indent=1))  # per-run, so a late failure keeps the earlier runs
        print(f"  {name:26} viab {r['viability_auroc']:.3f} clean/corrupt "
              f"{r['clean_vs_corrupt_auroc']:.3f} rho_profile {r['rho_vs_profile']:+.3f} "
              f"rho_potts {r['rho_vs_potts']:+.3f}", flush=True)
    for arm in ('direct-eqm_only', 'dot-eqm_only', 'direct-combined', 'dot-combined'):
        sel = [v for k, v in res['runs'].items() if k.startswith(arm+'-')]
        if sel:
            print(arm, {k: round(float(np.mean([s[k] for s in sel])), 3) for k in
                        ('viability_auroc', 'clean_vs_corrupt_auroc', 'rho_vs_profile', 'rho_vs_potts')},
                  flush=True)


def p2_smoke(data_dir):
    """Every arm trains tiny on CPU and dumps energies; kill-and-resume is bit-exact; the null fits."""
    import tempfile
    F = gb1.load(data_dir)
    tmp = Path(tempfile.mkdtemp())
    for cfg in P2_GRID[::10]:
        assert p2_train(cfg, F, tmp/p2_name(cfg), 'cpu', steps=12, evals=(6, 12), size=(1, 64)) == 'done'
        e = np.load(tmp/p2_name(cfg)/'energy-0000012.npz')
        assert e['ema'].shape == (160000,) and np.isfinite(e['raw']).all(), p2_name(cfg)
    cfg = P2_GRID[0]  # must be one the loop above already trained, so there is a reference to match
    assert p2_train(cfg, F, tmp/'b', 'cpu', steps=12, evals=(6, 12), size=(1, 64), stop_at=5) == 'stopped'
    p2_train(cfg, F, tmp/'b', 'cpu', steps=12, evals=(6, 12), size=(1, 64))
    a, b = np.load(tmp/p2_name(cfg)/'energy-0000012.npz'), np.load(tmp/'b'/'energy-0000012.npz')
    assert np.array_equal(a['ema'], b['ema']) and np.array_equal(a['raw'], b['raw']), 'resume is not exact'
    s, info = potts(F, P2_FOLDS[0], l2s=(1e-2,), steps=60)
    assert np.isfinite(s).all() and info['l2'] == 1e-2
    print('PASS: every arm trains and dumps energies; kill-and-resume is bit-exact; the null fits.')


def self_test():
    rng = np.random.default_rng(0)
    X = image(np.array([0, 160000-1, 12345]))
    assert X.shape == (3, 21, 4, 4) and np.allclose(X.sum(1), 1)
    assert X[0, 0].ravel()[:4].tolist() == [1, 1, 1, 1], 'genotype 0 is AAAA on channel 0'
    assert np.allclose(X[:, 20].ravel().reshape(3, 16)[:, 4:], 1), 'cells 4-15 are padding'
    assert X[2, DIGITS[12345][1], 0, 1] == 1, 'cell 1 carries site 1'

    F = np.full(160000, np.nan)
    meas = rng.random(160000) < 0.9
    F[meas] = rng.random(meas.sum())
    tr, inner, viable = split(F, 'K')
    s39 = (np.arange(160000)//SITE39) % 20
    assert not np.intersect1d(tr, inner).size, 'inner split leaks into training'
    assert (s39[tr] != AA.index('K')).all() and (s39[inner] != AA.index('K')).all()
    assert set(viable) <= set(tr) and (F[viable] >= FLOOR).all()
    assert abs(len(inner)/(len(tr)+len(inner))-INNER_FRAC) < 0.01

    from sklearn.metrics import roc_auc_score  # reference for the tie-aware rank statistic
    for _ in range(5):
        pos = rng.random(400) < 0.3
        sc = np.round(rng.standard_normal(400)*(1 if _ else 0.3), 1)  # rounding forces ties
        assert abs(auroc(sc, pos)-roc_auc_score(pos, sc)) < 1e-9, 'AUROC disagrees with the reference'
    assert abs(auroc(np.zeros(6), np.array([1, 1, 0, 0, 1, 0], bool))-0.5) < 1e-9, 'all ties is 0.5'

    e = rng.standard_normal(500)
    f = -2*e+0.1*rng.standard_normal(500)
    assert spearmanr(readout(e, f, e), f)[0] > 0.99, 'readout must be increasing in -E'

    # A predictor with no variation scores 0 (no ranking), never nan: nan would survive every np.mean
    # downstream and misreport an uninformative arm as unevaluable. 8 of the 40 §47 runs hit this.
    assert gb1.Folds._rho(np.ones(50), rng.standard_normal(50)) == 0.0, 'constant predictor must score 0'
    assert gb1.Folds._rho(np.arange(50.0), np.arange(50.0)) > 0.999, 'rho must still be rho otherwise'

    # Both calibrations must agree on orientation and must refuse a negatively-ordered energy
    # identically, so a collapse means the same thing in the primary and in the sensitivity.
    for kind in ('isotonic', 'linear'):
        assert spearmanr(calibrate(kind, e, f, e), f)[0] > 0.99, f'{kind} must increase in -E'
        try:
            calibrate(kind, -e, f, -e)
            raise AssertionError(f'{kind} must raise on an energy that is not increasing in -E')
        except ValueError:
            pass
    # linear is strictly increasing where isotonic pools: that is the whole point of the sensitivity.
    assert len(np.unique(calibrate('linear', e, f, e))) > len(np.unique(calibrate('isotonic', e, f, e)))

    # the null recovers a landscape whose viability really is pairwise
    Jt = rng.standard_normal((len(PAIRS), 20, 20))
    true = sum(Jt[p, DIGITS[:, i], DIGITS[:, j]] for p, (i, j) in enumerate(PAIRS))
    support = np.flatnonzero(rng.random(160000) < 0.9)
    v = support[true[support] > np.quantile(true[support], 0.75)]
    s2, _ = potts_score(v, support, 1e-3, order=2, steps=400)
    s2b, _ = potts_score(v, support, 1e-3, order=2, steps=400)
    assert np.array_equal(s2, s2b), 'the Potts fit must be reproducible: a convex optimum is unique'
    # potts() binds steps= for its CV fits while also forwarding **kw to the same callee, so a
    # caller naming it used to raise TypeError. Exercise that path: p2_smoke is the only caller
    # that does, and it reached the GPU before anything caught it.
    Fsyn = rng.uniform(0.5, 2.0, 160000)
    potts(Fsyn, P2_FOLDS[0], l2s=(1e-2,), cv_groups=2, cv_steps=2, steps=3)

    s1, _ = potts_score(v, support, 1e-3, order=1, steps=400)
    r2, r1 = spearmanr(s2[support], true[support])[0], spearmanr(s1[support], true[support])[0]
    assert r2 > 0.9, f'pairwise Potts must recover a pairwise rule (got {r2:.3f})'
    assert r2 > r1+0.2, f'and must beat the independent-site model ({r2:.3f} vs {r1:.3f})'
    print(f'PASS: encoding, split, AUROC and readout check out; the Potts fit is reproducible and '
          f'recovers a pairwise rule (rho {r2:.3f} vs profile {r1:.3f}).')


if __name__ == '__main__':
    a = sys.argv
    if '--self-test' in a:
        self_test()
    elif '--nulls' in a:  # the matched null alone: no GPU, and it is the number the EqM arms must beat
        i = a.index('--nulls')
        F = gb1.load(a[i+1])
        out = HERE/'g2-nulls.json'
        assert not out.exists(), 'refusing to overwrite'
        o, curve = fit_nulls(F, gb1.Folds(F), save_to=a[i+2] if len(a) > i+2 else None)
        means = {k: round(float(np.mean([r['walk_gain'] for r in o[k].values()])), 4)
                 for k in ('potts', 'profile')}
        out.write_text(json.dumps(dict(o, curve=curve, mean=means), indent=1))
        print(json.dumps(means, indent=1))
    elif '--p2-rescore' in a:
        i = a.index('--p2-rescore')
        p2_rescore(a[i+1], a[i+2])
    elif '--p2-support-probe' in a:
        i = a.index('--p2-support-probe')
        p2_support_probe(a[i+1], a[i+2])
    elif '--p2-smoke' in a:
        p2_smoke(a[a.index('--p2-smoke')+1])
    elif '--p2-run' in a:
        i = a.index('--p2-run')
        cfg = P2_GRID[int(a[i+1])]
        print(json.dumps(cfg), flush=True)
        # Falling back to CPU silently is worse than failing: a CPU run is ~60x slower (0.13 vs 7.49
        # steps/s), so it never finishes, and it would put CPU- and GPU-trained runs in the same
        # grid -- a hardware term inside a paired comparison. A mispinned CUDA_VISIBLE_DEVICES is
        # exactly how that happens, so demand a GPU unless the caller opts out explicitly.
        cuda = __import__('torch').cuda.is_available()
        assert cuda or os.environ.get('G2_ALLOW_CPU'), (
            'no CUDA visible (CUDA_VISIBLE_DEVICES='
            f"{os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')!r}); "
            'set G2_ALLOW_CPU=1 to train on CPU deliberately')
        print(p2_train(cfg, gb1.load(a[i+3]), Path(a[i+2])/p2_name(cfg), 'cuda' if cuda else 'cpu'))
    elif '--p2-analyze' in a:
        i = a.index('--p2-analyze')
        p2_analyze(a[i+1], a[i+2])
