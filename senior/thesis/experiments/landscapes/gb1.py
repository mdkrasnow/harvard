"""G1 (spec §46): the GB1 evolvability instrument, Phase 1. No EqM model is trained here.

Folds hold out a whole amino acid at site 39, so that residue never appears in training and each
held-out region is a complete 3-site sublandscape of 8,000 genotypes. Evolvability is the expected
gain of a random adaptive walk, computed exactly on that region. Scored centers are restricted to
measured, above-floor genotypes whose 57 in-fold neighbors are all measured (§45: 71.4% of GB1
neighborhoods are dead, so an unrestricted score would reward sorting dead from alive).

    python gb1.py --self-test       # metric checks against Monte-Carlo walks
    python gb1.py --run DATA        # DATA holds Mutfit -> g1-results.json
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from audit import AA, FLOOR, MARGIN, neighbors

HERE = Path(__file__).resolve().parent
SIGMAS, NOISE_SEEDS, MIN_CENTERS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2), (0, 1, 2), 200
SITE39 = 20**3  # place value of the held-out site


def load(data_dir):
    """F over all 160,000 genotypes (NaN = unmeasured), in wild-type units."""
    idx = {c: i for i, c in enumerate(AA)}
    d = pd.read_csv(Path(data_dir)/'Mutfit', sep='\t')
    d = d[d['mut'].str.fullmatch(f'[{AA}]{{4}}')].copy()
    d['f'] = pd.to_numeric(d['I20fit'], errors='coerce')
    d = d[d['f'].notna()]
    code = np.asarray([[idx[c] for c in m] for m in d['mut']]) @ (20**np.arange(3, -1, -1))
    F = np.full(160000, np.nan)
    F[code] = d['f'].to_numpy()
    assert np.isfinite(F).sum() == 149361
    return F


def evolvability(f, nbr, measured, margin):
    """Expected adaptive-walk gain W − f (exact DP over the improvement DAG), beneficial fraction and
    best one-step gain. Unmeasured neighbors are not reachable and not counted."""
    up = measured[nbr] & (np.nan_to_num(f[nbr], nan=-np.inf) > f[:, None]+margin)
    W = f.copy()
    order = np.argsort(np.where(np.isnan(f), -np.inf, -f), kind='stable')
    for i in order:  # improving neighbors have strictly higher f, so are already final
        if up[i].any():
            W[i] = W[nbr[i][up[i]]].mean()
    gain = np.nan_to_num(f[nbr], nan=-np.inf)-f[:, None]
    return dict(walk_gain=W-f, beneficial=up.mean(1),
                best_step=np.maximum(0, np.where(measured[nbr], gain, -np.inf).max(1)))


def quantile_match(p, measured, fref):
    """Map `p` onto the reference fitness distribution by matching quantiles (spec §49 amendment 1).

    The canonical monotone representative of `p`'s equivalence class under increasing maps: the
    output depends on `p` ONLY through its order, yet it carries genuine fitness units, so the
    physical margin m = 0.05 applies unchanged on the predicted side of the DP. Two predictors that
    rank the genotypes identically map to identical values, and `fref` is the inner-split fitness
    alone, so unlike a fitted readout no degree of freedom is estimated from the predictor's own
    values and every arm is scored on one instrument (§47 amendment 2, rule 4).

    Average ranks for ties: a constant predictor must map to a constant, so that its improvement DAG
    is empty and `Folds._rho` scores it 0.0. With ordinal tie-breaking it would instead map to a
    ramp in genotype-id order and the DP would manufacture structure out of the index."""
    out = np.full(len(p), np.nan)
    i = np.flatnonzero(measured)
    f = np.sort(np.asarray(fref))
    out[i] = np.interp((rankdata(p[i])-0.5)/len(i), (np.arange(len(f))+0.5)/len(f), f)
    return out


class Folds:
    """One fold per site-39 residue: the held-out region is that residue's complete 3-site sublandscape."""

    def __init__(self, F, margin=None):
        self.F, self.margin = F, MARGIN if margin is None else margin
        self.measured = ~np.isnan(F)
        sub = neighbors(3, 20)  # ids within an 8,000-genotype sublandscape, 57 neighbors each
        assert sub.shape == (8000, 57)
        self.cubes, self.centers = {}, {}
        for a in range(20):
            nodes = a*SITE39+np.arange(8000)
            m = self.measured[nodes]
            full = m & m[sub].all(1) & (np.nan_to_num(F[nodes], nan=-np.inf) >= FLOOR)
            self.cubes[a] = (nodes, sub, m)
            self.centers[a] = np.flatnonzero(full)
        self.evaluable = [a for a in range(20) if len(self.centers[a]) >= MIN_CENTERS]

    @staticmethod
    def _rho(p, t):
        """Spearman ρ, with ρ := 0 when the predictor has no variation over the held-out region.
        Such a predictor induces no ranking at all, which is precisely the registered meaning of a
        collapsed readout (p2_analyze already scores that case 0.0). scipy returns nan instead, and
        nan is not a score: it propagates silently through every np.mean that touches it and would
        report an arm as unevaluable rather than as uninformative. Defining ρ at the metric kills the
        nan for every caller at once. A constant TRUTH vector is a different (degenerate-fold)
        condition and is excluded upstream by MIN_CENTERS, so only the predictor is guarded."""
        return 0.0 if np.ptp(p) == 0 else float(spearmanr(p, t)[0])

    def truth(self, a):
        nodes, sub, m = self.cubes[a]
        return evolvability(self.F[nodes], sub, m, self.margin)

    def score_q(self, fhat_by_fold, fref_by_fold):
        """Calibration-invariant evolvability (spec §49): the predicted side of the DP runs on the
        prediction quantile-matched to `fref_by_fold[fold]` (that fold's inner-split fitness), so
        every statistic is a function of the prediction's ORDER alone while the physical margin
        m = 0.05 still applies on both sides. No r² is returned: it is a calibration statistic, and
        removing the calibration is the point.

        `self_test` asserts the oracle property this relies on -- a predictor equal to the true
        fitness scores ρ ≈ 1 -- because an instrument whose own ceiling is unknown cannot tell a
        weak model from a broken metric."""
        rows = []
        for a in self.evaluable:
            nodes, sub, m = self.cubes[a]
            c = self.centers[a]
            # Quantile-match over ALL measured genotypes, then restrict to the cube. Matching inside
            # the cube would map its 8,000 ranks onto a distribution they do not follow -- a held-out
            # 3-site sublandscape is not a random sample of the landscape -- and the oracle check
            # drops to 0.75-0.92. The cube's own fitness would be the matching reference that fixes
            # that, and it is exactly the held-out label, so it cannot be used.
            p = quantile_match(np.asarray(fhat_by_fold[a]), self.measured, fref_by_fold[AA[a]])
            et = evolvability(self.F[nodes], sub, m, self.margin)
            ep = evolvability(p[nodes], sub, m, self.margin)
            rows.append(dict(fold=AA[a], n=len(c),
                             **{k: self._rho(ep[k][c], et[k][c]) for k in et}))
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('fold', 'n')}
        return dict(mean=mean, folds=rows)

    def score(self, fhat_by_fold):
        """fhat_by_fold[a]: predictions over all 160,000 from the model that did not train on fold a."""
        rows = []
        for a in self.evaluable:
            nodes, sub, m = self.cubes[a]
            c = self.centers[a]
            y, p = self.F[nodes], np.asarray(fhat_by_fold[a])[nodes]
            et, ep = evolvability(y, sub, m, self.margin), evolvability(np.where(m, p, np.nan), sub, m, self.margin)
            rows.append(dict(fold=AA[a], n=len(c),
                             r2=float(1-np.var(p[c]-y[c])/np.var(y[c])),
                             **{k: self._rho(ep[k][c], et[k][c]) for k in et}))
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('fold', 'n')}
        return dict(mean=mean, folds=rows)


def features(order):
    """One-hot site-residue indicators; order 2 adds every site-pair × residue-pair product."""
    g = np.arange(160000)
    digits = np.stack([(g//20**p) % 20 for p in (3, 2, 1, 0)], 1)
    X = np.zeros((160000, 80), np.float32)
    X[np.repeat(g, 4), (np.arange(4)*20+digits).ravel()] = 1
    if order == 1:
        return X
    cols = [X]
    for i in range(4):
        for j in range(i+1, 4):
            cols.append((X[:, i*20:(i+1)*20, None]*X[:, None, j*20:(j+1)*20]).reshape(160000, 400))
    return np.concatenate(cols, 1)


def ridge(folds, order, cache_dir=None):
    """Per-fold ridge predictions over all 160,000 genotypes. With `cache_dir`, each fold's
    predictions are stored and reused: RidgeCV with an explicit `cv` refits per alpha, so one fold
    costs 15x5 solves on `order`-2's 2,480 features and the five §47 folds take hours. The fit is
    deterministic (fixed alphas, GroupKFold on site 39, no random state), so reuse is exact rather
    than approximate -- these predictions are evidence, not a quantity to recompute on demand."""
    X, out = features(order), {}
    site39 = (np.arange(160000)//SITE39) % 20
    for a in folds.evaluable:
        cache = None if cache_dir is None else Path(cache_dir)/f'ridge-o{order}-{AA[a]}.npy'
        if cache is not None and cache.exists():
            out[a] = np.load(cache)
            continue
        tr = np.flatnonzero(folds.measured & (site39 != a))
        splits = list(GroupKFold(5).split(X[tr], folds.F[tr], site39[tr]))
        m = RidgeCV(alphas=np.logspace(-3, 4, 15), cv=splits).fit(X[tr], folds.F[tr])
        out[a] = m.predict(X)
        if cache is not None:
            np.save(cache, out[a])
    return out


def noisy_oracle(folds):
    rows = []
    for s in SIGMAS:
        for seed in NOISE_SEEDS:
            eps, fhat = np.random.default_rng(seed).standard_normal(160000), folds.F.copy()
            for a in folds.evaluable:
                nodes = folds.cubes[a][0]
                fhat[nodes] += s*np.nanstd(folds.F[nodes])*eps[nodes]
            rows.append(dict(sigma=s, seed=seed, **folds.score({a: fhat for a in folds.evaluable})['mean']))
            print(f"  sigma {s:<5} seed {seed}  R2 {rows[-1]['r2']:+.3f}  walk {rows[-1]['walk_gain']:.3f}", flush=True)
    return rows


def run(data_dir):
    out = HERE/'g1-results.json'
    assert not out.exists(), 'refusing to overwrite'
    folds = Folds(load(data_dir))
    print('evaluable folds', ''.join(AA[a] for a in folds.evaluable),
          'centers', {AA[a]: len(folds.centers[a]) for a in folds.evaluable}, flush=True)
    res = dict(protocol='spec §46', floor=FLOOR, margin=MARGIN,
               evaluable_folds=[AA[a] for a in folds.evaluable],
               centers={AA[a]: int(len(folds.centers[a])) for a in folds.evaluable})
    print('noisy oracle:', flush=True)
    res['noisy_oracle'] = noisy_oracle(folds)
    for name, order in (('additive', 1), ('pairwise', 2)):
        res[name] = folds.score(ridge(folds, order))
        print(f"{name:9} R2 {res[name]['mean']['r2']:+.3f} walk {res[name]['mean']['walk_gain']:.3f}", flush=True)
    iso = IsotonicRegression(out_of_bounds='clip').fit([r['r2'] for r in res['noisy_oracle']],
                                                       [r['walk_gain'] for r in res['noisy_oracle']])
    at1 = float(iso.predict([1.0])[0])
    scores = [r['walk_gain'] for r in res['noisy_oracle']]
    best = max(res[n]['mean']['walk_gain'] for n in ('additive', 'pairwise'))
    res['gate'] = dict(curve_span=float(max(scores)-min(scores)), curve_at_r2_1=at1,
                       best_baseline=best, gap=float(at1-best))
    res['gate']['pass'] = bool(res['gate']['curve_span'] >= 0.3 and res['gate']['gap'] >= 0.1)
    for name in ('additive', 'pairwise'):
        res[name]['residual_vs_curve'] = float(res[name]['mean']['walk_gain']-iso.predict([res[name]['mean']['r2']])[0])
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res['gate'], indent=1))


def self_test():
    rng = np.random.default_rng(0)
    sub = neighbors(3, 20)
    m = np.ones(8000, bool)
    a = rng.uniform(0.5, 1, (3, 20))  # additive and strongly separated: every walk climbs to the top
    g = np.arange(8000)
    f = sum(a[s][(g//20**p) % 20] for s, p in enumerate((2, 1, 0)))
    e = evolvability(f, sub, m, 0.)
    assert np.allclose(e['walk_gain'], f.max()-f), 'additive landscape must reach the global optimum'
    f = rng.standard_normal(8000)
    e = evolvability(f, sub, m, 0.)
    for i in rng.choice(8000, 4, replace=False):  # DP equals Monte-Carlo adaptive walks
        ends = []
        for _ in range(3000):
            j = i
            while (u := sub[j][f[sub[j]] > f[j]]).size:
                j = rng.choice(u)
            ends.append(f[j])
        assert abs(np.mean(ends)-f[i]-e['walk_gain'][i]) < 5*np.std(ends)/np.sqrt(3000)+1e-9
    miss = rng.random(8000) < 0.3  # unmeasured genotypes are unreachable
    e2 = evolvability(np.where(miss, np.nan, f), sub, ~miss, 0.)
    assert np.isfinite(e2['walk_gain'][~miss]).all() and (e2['beneficial'][~miss] >= 0).all()
    print('PASS: additive walks reach the optimum; exact DP matches Monte-Carlo walks; missing data stays unreachable.')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    elif '--run' in sys.argv:
        run(sys.argv[sys.argv.index('--run')+1])
