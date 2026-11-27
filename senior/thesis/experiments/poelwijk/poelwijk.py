"""P1 (spec §43): Poelwijk pilot, evolvability on a measured landscape. Phase 1: exact metric, references, baselines.

The landscape is the complete 2^13 binary cube of Poelwijk et al. (2019). Evolvability of a genotype is the expected
gain of a random adaptive walk (exact dynamic programming), computed on a held-out 1,024-genotype subcube that the
predictor never saw. A predictor is scored by its fit (R²) and by how well the evolvability computed on its landscape
ranks the true evolvability (Spearman), against a noisy-oracle curve (fit explained, errors unstructured).

    python poelwijk.py --self-test     # metric checks on synthetic landscapes
    python poelwijk.py --run           # -> p1-results.json
Phase 2 (canonical EqM; spec §43 Phase 2 registration):
    python poelwijk.py --p2-smoke                 # CPU, tiny model, every arm; resume check; writes nothing
    python poelwijk.py --p2-run INDEX OUTDIR      # one of the 15 runs (array task), preemption-safe
    python poelwijk.py --p2-analyze OUTDIR        # -> p2-results.json
"""
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parents[1]/'Datasets and Data Loading'/'poelwijk'/'sources.zip'
SHA = {'41467_2019_12130_MOESM7_ESM.xlsx': 'd893d36645d10334b326696e98edbb7222b15bbeb946176482ed83637120904b',
       '41467_2019_12130_MOESM8_ESM.xlsx': '5674c3caecf4f777c7b203b135ac4e4607dad2e87433aec16c91835fbbbb85cb'}
N_SITES, MARGIN, RELIABLE_R2 = 13, 0.05, 0.5  # a fold is scored only if trial 2 explains ≥ half of trial 1 there
SIGMAS, NOISE_SEEDS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2), (0, 1, 2)
BITS = (np.arange(2**N_SITES)[:, None] >> np.arange(N_SITES-1, -1, -1)) & 1  # BITS[g, j]: site j of genotype g (string order)


def load():
    """Combined brightness, trials 1 and 2, indexed by genotype id (int of the 13-bit string), in red-parent units."""
    with zipfile.ZipFile(SOURCES) as z:
        raw = {name: z.read(name) for name in SHA}
    for name, sha in SHA.items():
        assert hashlib.sha256(raw[name]).hexdigest() == sha, name
    a = pd.read_excel(io.BytesIO(raw['41467_2019_12130_MOESM7_ESM.xlsx']), skiprows=2, header=None, usecols='A,J', names=['g', 'y1'])
    b = pd.read_excel(io.BytesIO(raw['41467_2019_12130_MOESM8_ESM.xlsx']), skiprows=2, header=None, usecols='A,E', names=['g', 'y2'])
    d = a.merge(b, on='g', validate='one_to_one')
    ids = d['g'].str.strip("'").map(lambda s: int(s, 2)).to_numpy()
    assert len(d) == 2**N_SITES and (np.sort(ids) == np.arange(2**N_SITES)).all()
    y1, y2 = np.empty(len(d)), np.empty(len(d))
    y1[ids], y2[ids] = d['y1'], d['y2']
    red = 2**N_SITES-1  # bit 1 = red parental residue at every site
    return y1/y1[red], y2/y2[red]


# ---- Exact evolvability on a subcube -------------------------------------------------------------
def subcube(fixed_sites, value):
    """Genotypes whose fixed_sites equal the bits of `value`, and their within-subcube neighbor lists (local indices)."""
    want = (value >> np.arange(len(fixed_sites)-1, -1, -1)) & 1
    nodes = np.flatnonzero((BITS[:, fixed_sites] == want).all(1))
    free = [j for j in range(N_SITES) if j not in fixed_sites]
    local = {g: i for i, g in enumerate(nodes)}
    nbr = np.array([[local[g ^ (1 << (N_SITES-1-j))] for j in free] for g in nodes])
    return nodes, nbr


def evolvability(f, nbr, margin=MARGIN):
    """Per node: expected adaptive-walk gain W − f (uniform over neighbors improving by > margin; exact DP over the
    improvement DAG, processed from the highest f down), beneficial fraction, best one-step gain."""
    up = f[nbr] > f[:, None]+margin
    W = f.copy()
    for i in np.argsort(-f, kind='stable'):  # improving neighbors have higher f, so are already final
        if up[i].any():
            W[i] = W[nbr[i][up[i]]].mean()
    return dict(walk_gain=W-f, beneficial=up.mean(1), best_step=np.maximum(0, f[nbr].max(1)-f))


class Folds:
    """8 held-out subcubes over the three sites of largest global effect (spec §43)."""

    def __init__(self, f):
        effect = np.abs([f[BITS[:, j] == 1].mean()-f[BITS[:, j] == 0].mean() for j in range(N_SITES)])
        self.fixed = sorted(np.argsort(-effect)[:3].tolist())
        self.cubes = [subcube(self.fixed, v) for v in range(8)]
        self.fold_of = np.empty(2**N_SITES, int)
        for v, (nodes, _) in enumerate(self.cubes):
            self.fold_of[nodes] = v
        self.reliable = None  # set by run(): folds whose replicate agreement makes the truth measurable

    def score(self, f, fhat_by_fold):
        """fhat_by_fold[v]: predictions on all genotypes from the model that did not train on fold v.
        Per fold: R² and Spearman(evolvability on f̂, on f) for each metric; plus the genotype-weighted means."""
        rows = []
        for v, (nodes, nbr) in enumerate(self.cubes):
            y, p = f[nodes], fhat_by_fold[v][nodes]
            et, ep = evolvability(y, nbr), evolvability(p, nbr)
            rows.append(dict(fold=v, r2=float(1-np.var(p-y)/np.var(y)),  # centered: walks ignore a constant offset (§43 amendment)
                             **{k: float(spearmanr(ep[k], et[k])[0]) for k in et}))
        use = [r for r in rows if self.reliable is None or r['fold'] in self.reliable]
        mean = {k: float(np.mean([r[k] for r in use])) for k in rows[0] if k != 'fold'}  # equal-size folds
        return dict(mean=mean, folds=rows)


# ---- References and baselines ---------------------------------------------------------------------
def features(order):
    X = BITS-0.5
    if order == 2:
        i, j = np.triu_indices(N_SITES, 1)
        X = np.c_[X, X[:, i]*X[:, j]]
    return X


def ridge(f, folds, order):
    """Ridge on additive (order 1) or pairwise (order 2) features; penalty by inner CV over the 7 training folds."""
    X, out = features(order), {}
    for v in range(8):
        train = folds.fold_of != v
        groups = folds.fold_of[train]
        splits = list(GroupKFold(7).split(X[train], f[train], groups))
        m = RidgeCV(alphas=np.logspace(-4, 3, 15), cv=splits).fit(X[train], f[train])
        out[v] = m.predict(X)
    return out


def noisy_oracle(f, folds):
    rows = []
    for s in SIGMAS:
        for seed in NOISE_SEEDS:
            eps = np.random.default_rng(seed).standard_normal(len(f))
            fhat = f.copy()
            for nodes, _ in folds.cubes:  # noise scaled to each held-out subcube's own spread (§43 amendment)
                fhat[nodes] += s*f[nodes].std()*eps[nodes]
            rows.append(dict(sigma=s, seed=seed, **folds.score(f, {v: fhat for v in range(8)})['mean']))
    return rows


def curve(rows, metric='walk_gain'):
    """Isotonic fit of the landscape score on R² (the §41 construction)."""
    iso = IsotonicRegression(out_of_bounds='clip').fit([r['r2'] for r in rows], [r[metric] for r in rows])
    return lambda r2: float(iso.predict([r2])[0])


def run():
    out = HERE/'p1-results.json'
    assert not out.exists(), 'refusing to overwrite'
    f, f2 = load()
    folds = Folds(f)
    scale = float(f @ f2/(f @ f))
    replicate = folds.score(f, {v: f2/scale for v in range(8)})
    folds.reliable = [r['fold'] for r in replicate['folds'] if r['r2'] >= RELIABLE_R2]
    res = dict(fixed_sites=folds.fixed, margin=MARGIN, replicate_scale=scale, reliable_folds=folds.reliable,
               replicate=folds.score(f, {v: f2/scale for v in range(8)}),
               additive=folds.score(f, ridge(f, folds, 1)), pairwise=folds.score(f, ridge(f, folds, 2)),
               noisy_oracle=noisy_oracle(f, folds))
    cv = {m: curve(res['noisy_oracle'], m) for m in ('walk_gain', 'beneficial', 'best_step')}
    for name in ('replicate', 'additive', 'pairwise'):
        r = res[name]['mean']
        res[name]['residual_vs_curve'] = {m: r[m]-cv[m](r['r2']) for m in cv}
    scores = [r['walk_gain'] for r in res['noisy_oracle']]
    ceiling = res['replicate']['mean']['walk_gain']
    res['gate'] = dict(curve_span=float(max(scores)-min(scores)),
                       best_baseline_gap_to_ceiling=float(ceiling-max(res[b]['mean']['walk_gain'] for b in ('additive', 'pairwise'))))
    res['gate']['pass'] = res['gate']['curve_span'] >= 0.3 and res['gate']['best_baseline_gap_to_ceiling'] >= 0.1
    out.write_text(json.dumps(res, indent=1))
    for name in ('replicate', 'additive', 'pairwise'):
        r = res[name]
        print(f"{name:9} R² {r['mean']['r2']:.3f}  walk {r['mean']['walk_gain']:.3f}  beneficial {r['mean']['beneficial']:.3f}  "
              f"best-step {r['mean']['best_step']:.3f}  residual(walk) {r['residual_vs_curve']['walk_gain']:+.3f}")
    for r in res['noisy_oracle'][::3]:
        print(f"oracle σ={r['sigma']:<4} R² {r['r2']:.3f}  walk {r['walk_gain']:.3f}")
    print('fixed sites', folds.fixed, 'gate', res['gate'])


# ---- Phase 2: canonical EqM ------------------------------------------------------------------------
P2_ARMS = (('direct', 'supervised'), ('direct', 'combined'), ('dot', 'combined'))
P2_FOLDS = (0, 2, 3, 4, 7)  # the reliable folds (§43 amendment)
P2_GRID = [dict(kind=k, objective=o, fold=v) for k, o in P2_ARMS for v in P2_FOLDS]
P2_SIZE, P2_STEPS, P2_EVALS, P2_EMA, P2_LR = (6, 256), 20000, (5000, 10000, 20000), 0.999, 1e-4


def _fit():
    sys.path.insert(0, str(HERE.parent/'sudoku'))
    import fit
    return fit


def image(G):
    """(N, 3, 4, 4) float32 one-hot: cells 0–12 = sites (channel 0 blue, 1 red), cells 13–15 = padding (channel 2)."""
    cells = np.c_[BITS[G], np.full((len(G), 3), 2)]
    return np.eye(3, dtype=np.float32)[cells].reshape(len(G), 4, 4, 3).transpose(0, 3, 1, 2)


def p2_train(cfg, f, run_dir, device, steps=P2_STEPS, evals=P2_EVALS, size=P2_SIZE, stop_at=None):
    """One Phase 2 run on the genotypes outside cfg['fold']. Checkpoints (fit._save_checkpoint) every
    fit.CKPT_SECONDS and on SIGTERM; resumes from the newest; writes pred-<step>.npz (EMA and raw f̂ on all 8,192
    genotypes) at each eval step and DONE at the end."""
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
    folds = Folds(f)
    train = np.flatnonzero(folds.fold_of != cfg['fold'])
    Xall = image(np.arange(2**N_SITES))
    mu, sd = Xall[train].mean((0, 2, 3), keepdims=True), Xall[train].std((0, 2, 3), keepdims=True)
    X = torch.from_numpy((Xall-mu)/sd).to(device)
    m, s = f[train].mean(), f[train].std()
    T = torch.tensor((f-m)/s, dtype=torch.float32, device=device)
    kind, objective = cfg['kind'], cfg['objective']
    model = fit.make(kind, *size, 0, num_heads=max(1, size[1]//64), in_channels=3).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=P2_LR, weight_decay=0)
    draws, step = np.random.default_rng(0), 0
    torch.manual_seed(0)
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

    def predict(net):
        net.eval()
        with torch.no_grad():
            E = torch.cat([fit.energy(net, X[i:i+4096]) for i in range(0, len(X), 4096)]).float().cpu().numpy()
        return m-E*s

    while step < steps:
        model.train()
        idx = torch.from_numpy(train[draws.integers(len(train), size=fit.BATCH)]).to(device)
        l = fit.loss(model, kind, objective, X[idx], T[idx], y)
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
            np.savez(run_dir/f'pred-{step:07d}.npz', ema=predict(ema), raw=predict(model))
            print(json.dumps(dict(run=run_dir.name, step=step, loss=float(l))), flush=True)
    (run_dir/'DONE').write_text(json.dumps(dict(step=step)))
    return 'done'


def p2_name(c):
    return f"{c['kind']}-{c['objective']}-fold{c['fold']}"


def p2_smoke():
    """Every arm trains (tiny, CPU) and predicts; an interrupted-then-resumed run equals an uninterrupted one."""
    import tempfile
    f, _ = load()
    tmp = Path(tempfile.mkdtemp())
    for cfg in P2_GRID[::5]:
        assert p2_train(cfg, f, tmp/p2_name(cfg), 'cpu', steps=12, evals=(6, 12), size=(1, 64)) == 'done'
        p = np.load(tmp/p2_name(cfg)/'pred-0000012.npz')
        assert p['ema'].shape == (2**N_SITES,) and np.isfinite(p['raw']).all()
    cfg = P2_GRID[5]
    assert p2_train(cfg, f, tmp/'b', 'cpu', steps=12, evals=(12,), size=(1, 64), stop_at=5) == 'stopped'
    p2_train(cfg, f, tmp/'b', 'cpu', steps=12, evals=(12,), size=(1, 64))
    a, b = np.load(tmp/p2_name(cfg)/'pred-0000012.npz'), np.load(tmp/'b'/'pred-0000012.npz')
    assert np.array_equal(a['ema'], b['ema']) and np.array_equal(a['raw'], b['raw']), 'resume is not exact'
    print('PASS: every arm trains and predicts; kill-and-resume is bit-exact.')


def p2_analyze(root):
    out = HERE/'p2-results.json'
    assert not out.exists(), 'refusing to overwrite'
    f, _ = load()
    folds = Folds(f)
    folds.reliable = list(P2_FOLDS)
    oracle = {v: [] for v in P2_FOLDS}  # per-fold noisy-oracle points (§43 noise)
    for s_ in SIGMAS:
        for seed in NOISE_SEEDS:
            eps, fhat = np.random.default_rng(seed).standard_normal(len(f)), f.copy()
            for nodes, _ in folds.cubes:
                fhat[nodes] += s_*f[nodes].std()*eps[nodes]
            for r in folds.score(f, {v: fhat for v in range(8)})['folds']:
                if r['fold'] in oracle:
                    oracle[r['fold']].append(r)
    curves = {v: curve(oracle[v]) for v in P2_FOLDS}
    res = {}
    for k, o in P2_ARMS:
        for step in P2_EVALS:
            for tag in ('ema', 'raw'):
                preds = {c['fold']: np.load(Path(root)/p2_name(c)/f'pred-{step:07d}.npz')[tag] for c in P2_GRID
                         if (c['kind'], c['objective']) == (k, o)}
                sc = folds.score(f, {v: preds.get(v, f) for v in range(8)})
                rows = [dict(r, residual=r['walk_gain']-curves[r['fold']](r['r2'])) for r in sc['folds'] if r['fold'] in P2_FOLDS]
                res[f'{k}-{o}/{step}/{tag}'] = dict(mean={**sc['mean'], 'residual': float(np.mean([r['residual'] for r in rows]))}, folds=rows)
    final = {f'{k}-{o}': res[f'{k}-{o}/{P2_STEPS}/ema'] for k, o in P2_ARMS}
    pair = folds.score(f, ridge(f, folds, 2))  # the best Phase 1 baseline, same folds
    final['pairwise'] = dict(mean=pair['mean'], folds=[r for r in pair['folds'] if r['fold'] in P2_FOLDS])
    above = {a: all(r['residual'] > 0 for r in v['folds']) and v['mean']['residual'] >= 0.05 for a, v in final.items() if a != 'pairwise'}

    def compare(a, b, key='walk_gain'):  # primary (amendment): paired per-fold difference in the walk-gain score
        d = [ra[key]-rb[key] for ra, rb in zip(final[a]['folds'], final[b]['folds'])]
        return dict(per_fold=d, mean=float(np.mean(d)), consistent=bool(all(x > 0 for x in d) or all(x < 0 for x in d)))
    res['summary'] = dict(primary=dict(combined_vs_supervised=compare('direct-combined', 'direct-supervised'),
                                       direct_vs_dot=compare('direct-combined', 'dot-combined'),
                                       **{f'{a}_vs_pairwise': compare(a, 'pairwise') for a in final if a != 'pairwise'}),
                          secondary_above_curve=above)
    out.write_text(json.dumps(res, indent=1))
    for a, v in final.items():
        print(f"{a:20} R² {v['mean']['r2']:.3f} walk {v['mean']['walk_gain']:.3f} best-step {v['mean']['best_step']:.3f}"
              + (f" residual {v['mean']['residual']:+.3f}" if a != 'pairwise' else ''))
    print(json.dumps(res['summary'], indent=1))


def self_test():
    rng = np.random.default_rng(0)
    nodes, nbr = subcube([0, 1, 2], 5)
    assert len(nodes) == 1024 and nbr.shape == (1024, 10) and (np.sort(nbr[nbr], axis=None) >= 0).all()
    assert all(i in nbr[j] for i in range(1024) for j in nbr[i])  # symmetric
    a = rng.uniform(0.2, 1, N_SITES)  # additive, all effects positive and > margin: every walk reaches the top
    f = BITS[nodes] @ a
    e = evolvability(f, nbr)
    assert np.allclose(e['walk_gain'], f.max()-f)
    # DP equals Monte-Carlo adaptive walks on a rugged landscape
    f = rng.standard_normal(1024)
    e = evolvability(f, nbr, margin=0.)
    for i in rng.choice(1024, 5, replace=False):
        ends = []
        for _ in range(4000):
            j = i
            while (up := nbr[j][f[nbr[j]] > f[j]]).size:
                j = rng.choice(up)
            ends.append(f[j])
        assert abs(np.mean(ends)-f[i]-e['walk_gain'][i]) < 5*np.std(ends)/np.sqrt(4000)+1e-9
    print('PASS: subcube graph; additive landscape walks reach the top; exact DP matches Monte-Carlo walks.')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    elif '--run' in sys.argv:
        run()
    elif '--p2-smoke' in sys.argv:
        p2_smoke()
    elif '--p2-run' in sys.argv:  # python poelwijk.py --p2-run INDEX OUTDIR
        i = sys.argv.index('--p2-run')
        cfg = P2_GRID[int(sys.argv[i+1])]
        print(cfg, p2_train(cfg, load()[0], Path(sys.argv[i+2])/p2_name(cfg), 'cuda'), flush=True)
    elif '--p2-analyze' in sys.argv:
        p2_analyze(sys.argv[sys.argv.index('--p2-analyze')+1])
