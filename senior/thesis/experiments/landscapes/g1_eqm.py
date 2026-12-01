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
    python g1_eqm.py --p2-ablate OUTDIR DATA      # §48 three-way ablation -> g2-ablation.json
    python g1_eqm.py --p2-evolve OUTDIR DATA      # §49 evolvability, no readout -> g2-evolve.json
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
P2_ARMS = (('direct', 'eqm_only'), ('dot', 'eqm_only'), ('direct', 'combined'), ('dot', 'combined'),
           # Checkpoint 2.4 requires the same scalar architecture trained ONLY on function labels, so
           # that §47's "+0.365 for adding labels" splits into architecture, EqM training and
           # supervision. Appended, never inserted: P2_GRID is indexed by the sbatch array and the
           # 40 runs of §47 are committed evidence, so indices 0-39 must keep their identities.
           ('direct', 'supervised'), ('dot', 'supervised'))
P2_SEEDS = (0, 1)
P2_FRACS = (0.5, 0.25)  # §48 training-set-size curve; the existing arms are the frac-1.0 point
P2_GRID = [dict(kind=k, objective=o, fold=v, seed=s)
           for k, o in P2_ARMS for v in P2_FOLDS for s in P2_SEEDS]
# Appended for the same reason the supervised arm was: P2_GRID is the sbatch array's index space and
# runs 0-59 are committed evidence. 60-79 are frac 0.5, 80-99 frac 0.25.
P2_GRID += [dict(kind=k, objective='supervised', fold=v, seed=s, frac=f)
            for f in P2_FRACS for k in ('direct', 'dot') for v in P2_FOLDS for s in P2_SEEDS]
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


def train_set(F, cfg):
    """(train, viable) for one run config, after the §48 training-set-size subsample.

    The subsample is drawn from SPLIT_SEED, not from cfg['seed']: the size axis must vary the DATA
    while the run seed varies only the optimizer, and a single permutation makes the smaller sizes
    nested subsets of the larger ones, so the curve is a refinement rather than a family of
    unrelated draws. Both p2_train and the analysis read sizes through here, so there is one
    definition of what a run's training set is."""
    train, _, viable = split(F, cfg['fold'])
    frac = cfg.get('frac', 1.0)
    if frac < 1:
        order = np.random.default_rng(SPLIT_SEED).permutation(len(train))
        train = np.sort(train[order[:int(round(frac*len(train)))]])
        viable = train[F[train] >= FLOOR]
    return train, viable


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
    train, viable = train_set(F, cfg)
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
    # The frac suffix appears only below 1.0, so every §47/§48 run directory keeps its name.
    frac = '' if c.get('frac', 1.0) == 1 else f"-f{int(round(100*c['frac']))}"
    return f"{c['kind']}-{c['objective']}-{c['fold']}-s{c['seed']}{frac}"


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


P2_ENRICH_Q = (0.01, 0.05, 0.10)  # top-fraction cutoffs for enrichment, as fractions of the fold
WT = 'VDGV'  # Wu et al. 2016 wild type at sites 39/40/41/54; F is in units of its fitness
P2_DIST_MIN = 50  # a mutation-distance stratum below this is not scored rather than scored noisily


def _rank(score, f, qs=P2_ENRICH_Q):
    """Calibration-invariant ranking summary of `score` (higher = predicted fitter) against `f`.

    Every statistic here is a function of the ORDER of `score` alone, so composing any strictly
    increasing calibration -- isotonic, linear, or none -- leaves all of them unchanged. That is
    what makes these numbers admissible under §47 amendment 2 rule 5, which forbids any statistic
    the readout can move. precision@k is reported with its own chance level q as `lift`, because
    the top-k of a fold with 23% viable genotypes is not a 50/50 baseline."""
    out = dict(n=int(len(f)), rho=gb1.Folds._rho(score, f))
    pred, truth = np.argsort(-score, kind='stable'), np.argsort(-f, kind='stable')
    for q in qs:
        k = max(1, int(round(q*len(f))))
        hit = len(np.intersect1d(pred[:k], truth[:k]))/k
        out[f'top{int(round(q*100))}'] = float(hit)        # precision@k == recall@k, chance is q
        out[f'lift{int(round(q*100))}'] = float(hit/q)
    return out


def p2_ablate(root, data_dir):
    """Checkpoints 2.3/2.4 (spec §48): the three-way ablation, on calibration-invariant metrics only.

    eqm_only / supervised / combined share one architecture, one split, one budget and one eval
    protocol, so §47's single "+0.365 for adding labels" lump decomposes additively:

        supervised - ridge      architecture, holding the label information fixed
        supervised - eqm_only   supervision, holding the architecture fixed
        combined   - supervised  what the transport term buys ON TOP of supervision
        (the last two sum to combined - eqm_only, the §47 lump)

    Only the order of -E is ever used. The eval step is therefore selected by inner-split SPEARMAN,
    not by the inner-split calibrated R² of p2_analyze: R² is a function of the calibration, so
    selecting on it would smuggle the retracted readout back in through the selection rule even
    though every reported statistic is invariant to it.

    Reads cached energies, cached nulls and cached ridge predictions only -- no retraining."""
    out = HERE/'g2-ablation.json'
    assert not out.exists(), 'refusing to overwrite'
    root, F = Path(root), gb1.load(data_dir)
    folds = gb1.Folds(F)
    wt = int(np.asarray([AA.index(c) for c in WT]) @ (20**np.arange(3, -1, -1)))
    assert abs(F[wt]-1) < 0.05, f'{WT} should have fitness 1 by construction, got {F[wt]}'
    dist = (DIGITS != DIGITS[wt]).sum(1)
    res = dict(protocol='spec §48', metrics='calibration-invariant only: Spearman and precision@k',
               enrich_q=list(P2_ENRICH_Q), wt=WT, step_selection='inner-split Spearman of -E vs fitness',
               folds=list(P2_FOLDS), seeds=list(P2_SEEDS), runs={}, baselines={}, distance={})
    meas = {v: folds.cubes[AA.index(v)][0][np.isfinite(F[folds.cubes[AA.index(v)][0]])] for v in P2_FOLDS}

    for v in P2_FOLDS:  # the supervised reference and the two densities, on the same held-out cubes
        res['baselines'][f'ridge-{v}'] = _rank(np.load(root/f'ridge-o2-{v}.npy')[meas[v]], F[meas[v]])
        for null in ('potts', 'profile'):  # cached `E` is -log-density, so the score is -E
            z = np.load(root/f'{null}-{v}.npz', allow_pickle=False)['E']
            res['baselines'][f'{null}-{v}'] = _rank(-z[meas[v]], F[meas[v]])

    for cfg in P2_GRID:
        d = root/p2_name(cfg)
        if not (d/'DONE').exists():
            print('MISSING', p2_name(cfg), flush=True)
            continue
        _, inner, _ = split(F, cfg['fold'])
        nodes, keep = folds.cubes[AA.index(cfg['fold'])][0], meas[cfg['fold']]
        pick, by_step = None, {}
        for step in P2_EVALS:
            p = d/f'energy-{step:07d}.npz'
            if not p.exists():
                continue
            e = np.load(p)['ema']
            ri = gb1.Folds._rho(-e[inner], F[inner])
            # Held-out rho at EVERY step, not just the selected one. §48 point 6 reads the shape of
            # this curve (label-free degrades with more transport training; supervised never peaks
            # inside the budget), and a claim whose numbers live only in prose is a claim nobody can
            # check -- the same defect as storing evidence as a recomputation.
            by_step[str(step)] = dict(inner_rho=ri, rho=gb1.Folds._rho(-e[keep], F[keep]))
            if pick is None or ri > pick[0]:
                pick = (ri, step, e)
        assert pick is not None, f'no eval dumps in {d}'
        e = pick[2]
        r = _rank(-e[keep], F[keep])
        r.update(cfg, frac=cfg.get('frac', 1.0), n_train=int(len(train_set(F, cfg)[0])),
                 step=pick[1], inner_rho=pick[0], by_step=by_step,
                 viability_auroc=auroc(-e[nodes], np.nan_to_num(F[nodes], nan=-1) >= FLOOR))
        res['runs'][p2_name(cfg)] = r
        res['distance'][p2_name(cfg)] = {
            str(dd): _rank(-e[s], F[s]) for dd in (1, 2, 3, 4)
            for s in [keep[dist[keep] == dd]] if len(s) >= P2_DIST_MIN}
        print(p2_name(cfg), 'step %d rho %+.3f top1 %.3f' % (r['step'], r['rho'], r['top1']), flush=True)

    def cell(kind, obj, v, key, frac=1.0):  # seeds averaged within an arm x fold cell, as in §47
        x = [res['runs'][n][key] for s in P2_SEEDS
             for n in [p2_name(dict(kind=kind, objective=obj, fold=v, seed=s, frac=frac))]
             if n in res['runs']]
        return float(np.mean(x)) if x else None

    # Training-set-size curve: the supervised arm only, refit at each size (the frac suffix keeps
    # those runs out of every frac-1.0 cell above, so the decomposition is unaffected).
    res['size_curve'] = {}
    for kind in ('direct', 'dot'):
        for frac in (1.0,)+P2_FRACS:
            per = {v: cell(kind, 'supervised', v, 'rho', frac) for v in P2_FOLDS}
            per = {v: x for v, x in per.items() if x is not None}
            if not per:
                continue
            n = [res['runs'][n]['n_train'] for n in res['runs']
                 if res['runs'][n].get('frac') == frac and res['runs'][n]['kind'] == kind]
            res['size_curve'][f'{kind}-f{int(round(100*frac))}'] = dict(
                frac=frac, n_train=int(np.mean(n)) if n else None,
                per_fold={v: round(x, 4) for v, x in per.items()},
                mean_rho=round(float(np.mean(list(per.values()))), 4),
                mean_top1=round(float(np.mean([cell(kind, 'supervised', v, 'top1', frac)
                                               for v in per])), 4))

    dec, defect = {}, []
    for key in ('rho', 'top1'):
        for kind in ('direct', 'dot'):
            rows = {}
            for v in P2_FOLDS:
                eqm, sup, comb = (cell(kind, o, v, key) for o in ('eqm_only', 'supervised', 'combined'))
                if None in (eqm, sup, comb):
                    continue
                rows[v] = dict(eqm_only=round(eqm, 4), supervised=round(sup, 4), combined=round(comb, 4),
                               ridge=round(res['baselines'][f'ridge-{v}'][key], 4),
                               architecture=round(sup-res['baselines'][f'ridge-{v}'][key], 4),
                               supervision=round(sup-eqm, 4), eqm_on_top=round(comb-sup, 4),
                               total=round(comb-eqm, 4))
            dec[f'{kind}-{key}'] = dict(per_fold=rows, mean={
                k: round(float(np.mean([r[k] for r in rows.values()])), 4) for k in next(iter(rows.values()))
            } if rows else None)
            if key == 'rho' and rows and dec[f'{kind}-{key}']['mean']['supervision'] <= 0:
                defect.append(kind)
    res['decomposition'] = dec
    # §48 point 6: ranking as a function of training step, pooled over kinds, folds and seeds.
    res['step_curve'] = {o: {str(s): round(float(np.mean(x)), 4) for s in P2_EVALS
                             for x in [[r['by_step'][str(s)]['rho'] for r in res['runs'].values()
                                        if r['objective'] == o and r.get('frac', 1.0) == 1
                                        and str(s) in r['by_step']]] if x}
                         for o in ('eqm_only', 'supervised', 'combined')}
    # A supervised regression that cannot out-rank a label-free density on held-out fitness is not a
    # finding about EqM: it is an arm that did not receive its labels. Record it as a defect.
    res['harness_defect_supervised_not_above_eqm_only'] = defect
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v['mean'] for k, v in dec.items()}, indent=1))
    if defect:
        print('HARNESS DEFECT: supervised does not beat eqm_only on rho for', defect, flush=True)


def p2_evolve(root, data_dir):
    """Spec §49: evolvability for all 100 cached runs, both nulls and the cached ridge predictions,
    on the calibration-invariant instrument. The predicted side of the DP runs on the prediction
    quantile-matched to the inner-split fitness, so no readout appears anywhere while the physical
    m = 0.05 still applies on both sides. No retraining."""
    out = HERE/'g2-evolve.json'
    assert not out.exists(), 'refusing to overwrite'
    root, F = Path(root), gb1.load(data_dir)
    folds = gb1.Folds(F)
    fref = {v: F[split(F, v)[1]] for v in P2_FOLDS}  # quantile-match reference: inner split only
    res = dict(protocol='spec §49 amendment 1', margin=float(folds.margin),
               step_selection='inner-split Spearman of -E vs fitness', runs={}, baselines={})

    def one(fold, pred):  # one fold, scored through Folds.score_q without disturbing `evaluable`
        a = AA.index(fold)
        keep, folds.evaluable = folds.evaluable, [a]
        try:
            return folds.score_q({a: pred}, fref)['folds'][0]
        finally:
            folds.evaluable = keep

    # The instrument's own ceiling, recorded beside the models: every rho below is read against it.
    # A metric whose ceiling is unknown cannot distinguish a weak model from a broken measurement,
    # which is exactly how the amendment-1 defect was caught.
    res['oracle'] = {v: one(v, F) for v in P2_FOLDS}
    print('oracle (predictor = true fitness)',
          {v: round(r['walk_gain'], 4) for v, r in res['oracle'].items()}, flush=True)
    assert min(r['walk_gain'] for r in res['oracle'].values()) > 0.95, \
        'the instrument cannot recover the truth from the truth: fix the metric, do not report models'

    for v in P2_FOLDS:
        res['baselines'][f'ridge-{v}'] = one(v, np.load(root/f'ridge-o2-{v}.npy'))
        for null in ('potts', 'profile'):  # cached `E` is -log-density, so the predictor is -E
            z = np.load(root/f'{null}-{v}.npz', allow_pickle=False)['E']
            res['baselines'][f'{null}-{v}'] = one(v, -z)
        print('  baselines', v, {k: round(res['baselines'][f'{k}-{v}']['walk_gain'], 3)
                                 for k in ('ridge', 'potts', 'profile')}, flush=True)

    for cfg in P2_GRID:
        d = root/p2_name(cfg)
        if not (d/'DONE').exists():
            print('MISSING', p2_name(cfg), flush=True)
            continue
        _, inner, _ = split(F, cfg['fold'])
        pick = None
        for step in P2_EVALS:
            p = d/f'energy-{step:07d}.npz'
            if not p.exists():
                continue
            e = np.load(p)['ema']
            ri = gb1.Folds._rho(-e[inner], F[inner])
            if pick is None or ri > pick[0]:
                pick = (ri, step, e)
        assert pick is not None, f'no eval dumps in {d}'
        r = one(cfg['fold'], -pick[2])
        r.update(cfg, frac=cfg.get('frac', 1.0), step=pick[1], inner_rho=pick[0])
        res['runs'][p2_name(cfg)] = r
        out.write_text(json.dumps(res, indent=1))  # per-run, so a late failure keeps the earlier work
        print(p2_name(cfg), 'step %d walk %+.3f ben %+.3f best %+.3f'
              % (r['step'], r['walk_gain'], r['beneficial'], r['best_step']), flush=True)

    def cell(kind, obj, v, key, frac=1.0):  # seeds averaged within an arm x fold cell, as in §47/§48
        x = [res['runs'][n][key] for s in P2_SEEDS
             for n in [p2_name(dict(kind=kind, objective=obj, fold=v, seed=s, frac=frac))]
             if n in res['runs']]
        return float(np.mean(x)) if x else None

    dec = {}
    for key in ('walk_gain', 'beneficial', 'best_step'):
        for kind in ('direct', 'dot'):
            rows = {}
            for v in P2_FOLDS:
                eqm, sup, comb = (cell(kind, o, v, key) for o in ('eqm_only', 'supervised', 'combined'))
                if None in (eqm, sup, comb):
                    continue
                b = {n: res['baselines'][f'{n}-{v}'][key] for n in ('ridge', 'potts', 'profile')}
                rows[v] = dict(eqm_only=round(eqm, 4), supervised=round(sup, 4), combined=round(comb, 4),
                               **{n: round(x, 4) for n, x in b.items()},
                               architecture=round(sup-b['ridge'], 4), supervision=round(sup-eqm, 4),
                               eqm_on_top=round(comb-sup, 4), total=round(comb-eqm, 4),
                               labelfree_vs_best_null=round(eqm-max(b['potts'], b['profile']), 4))
            dec[f'{kind}-{key}'] = dict(per_fold=rows, mean={
                k: round(float(np.mean([r[k] for r in rows.values()])), 4) for k in next(iter(rows.values()))
            } if rows else None)
    res['decomposition'] = dec
    res['direct_minus_dot'] = {
        f'{o}-{key}': dict(per_fold={v: round(cell('direct', o, v, key)-cell('dot', o, v, key), 4)
                                     for v in P2_FOLDS
                                     if cell('direct', o, v, key) is not None and cell('dot', o, v, key) is not None})
        for key in ('walk_gain',) for o in ('eqm_only', 'supervised', 'combined')}
    for k, v in res['direct_minus_dot'].items():
        p = list(v['per_fold'].values())
        v['mean'] = round(float(np.mean(p)), 4) if p else None
        v['all_same_sign'] = bool(p) and len(set(np.sign(p))) == 1
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v['mean'] for k, v in dec.items() if k.endswith('walk_gain')}, indent=1))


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

    # The size axis must be nested and must not touch the fold or the inner split, or a drop in rho
    # at 25% would be confounded with a different held-out region.
    base, _ = train_set(F, dict(fold='K'))
    half, hv = train_set(F, dict(fold='K', frac=0.5))
    quart, _ = train_set(F, dict(fold='K', frac=0.25))
    assert np.array_equal(base, tr), 'frac 1.0 must leave the training set exactly as split() made it'
    assert set(quart) <= set(half) <= set(base), 'the size curve must be nested'
    assert abs(len(half)/len(base)-0.5) < 1e-3 and abs(len(quart)/len(base)-0.25) < 1e-3
    assert not np.intersect1d(half, inner).size, 'the subsample must not reach the inner split'
    assert set(hv) <= set(half) and (F[hv] >= FLOOR).all()
    assert p2_name(dict(kind='direct', objective='supervised', fold='K', seed=0)) == \
        p2_name(dict(kind='direct', objective='supervised', fold='K', seed=0, frac=1.0)) == \
        'direct-supervised-K-s0', 'frac 1.0 must not rename the existing runs'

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

    # The §48 ranking metrics must be exactly invariant to any strictly increasing calibration --
    # that invariance is the whole licence for reporting them while the readout stays retracted.
    fv = rng.random(2000)
    sc = -(3*fv+0.3*rng.standard_normal(2000))          # an "energy": low where fitness is high
    base = _rank(-sc, fv)
    for g in (lambda z: 2*z+5, np.expm1, lambda z: np.sign(z)*np.abs(z)**1.7):
        assert _rank(g(-sc), fv) == base, 'rank metrics moved under a monotone calibration'
    assert _rank(fv, fv)['top1'] == 1.0 and _rank(fv, fv)['lift1'] == 100.0, 'perfect ranking is top1=1'
    assert abs(_rank(rng.random(4000), rng.random(4000))['lift5']-1) < 0.5, 'chance lift is ~1'

    # §49: the evolvability instrument must be EXACTLY invariant to any strictly increasing map of
    # the prediction. That invariance is the whole point of the section -- it is what retires the
    # readout rather than patching it -- so it is asserted on the real DP, not argued for in prose.
    Fq = np.full(160000, np.nan)
    sm = rng.random(160000) < 0.95
    Fq[sm] = rng.random(sm.sum())
    fq = gb1.Folds(Fq)
    a0 = fq.evaluable[0]
    fq.evaluable = [a0]  # score_q iterates `evaluable`; the synthetic landscape makes all 20 so
    fr = {AA[a0]: Fq[np.flatnonzero(sm)[:5000]]}
    pr = rng.standard_normal(160000)
    ref = fq.score_q({a0: pr}, fr)['folds'][0]
    for g in (lambda z: 7*z+3, np.expm1, lambda z: np.sign(z)*np.abs(z)**2.3):
        got = fq.score_q({a0: g(pr)}, fr)['folds'][0]
        assert all(got[k] == ref[k] for k in ('walk_gain', 'beneficial', 'best_step')), \
            'score_q moved under a monotone map of the prediction'
    # THE ORACLE PROPERTY. §49's first construction used a global quantile margin and silently failed
    # it -- on GB1's fitness distribution a 0.05 step spans 43% of the mass, so the predicted DAG was
    # nearly edgeless and even the truth scored 0.0. An instrument is only usable if it recovers the
    # truth from the truth, so that ceiling is asserted here rather than checked once by hand.
    orc = fq.score_q({a0: Fq}, fr)['folds'][0]
    assert all(orc[k] > 0.95 for k in ('walk_gain', 'beneficial', 'best_step')), \
        f'score_q must recover the truth from the truth, got {orc}'
    # A collapsed predictor must score 0, not manufacture structure out of the genotype index: the
    # quantile-match of a constant is constant only because quantile_match averages ties.
    cz = fq.score_q({a0: np.zeros(160000)}, fr)['folds'][0]
    assert cz['walk_gain'] == 0.0 and cz['beneficial'] == 0.0, 'a constant predictor must score 0'
    assert np.ptp(gb1.quantile_match(np.zeros(100), np.ones(100, bool), Fq[sm])) == 0, 'ties must average'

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
    elif '--p2-evolve' in a:
        i = a.index('--p2-evolve')
        p2_evolve(a[i+1], a[i+2])
    elif '--p2-ablate' in a:
        i = a.index('--p2-ablate')
        p2_ablate(a[i+1], a[i+2])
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
