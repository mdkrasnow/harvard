"""Audit a measured combinatorial landscape against the §43 evolvability metric (spec §45).

A dataset is usable for the evolvability question only if enough genotypes have a *fully measured*
one-step neighborhood and sit above the assay floor with an improvement available. This reports those
counts for the candidate main datasets, so the choice between them is made on geometry, not on size.

    python audit.py --fetch DIR          # download the public source tables into DIR
    python audit.py --gb1 DIR            # -> audit-gb1.json
"""
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AA = 'ACDEFGHIKLMNPQRSTVWY'
SOURCES = {'Mutfit': 'https://raw.githubusercontent.com/wchnicholas/ProteinGFourMutants/master/result/Mutfit'}
FLOOR, MARGIN = 0.01, 0.05  # a center must exceed 1% of wild-type; improvement means > 5% of wild-type


def fetch(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (out/name).exists():
            urllib.request.urlopen(url, timeout=300)  # noqa: S310 - pinned https sources above
            with urllib.request.urlopen(url, timeout=300) as r, open(out/name, 'wb') as f:  # noqa: S310
                f.write(r.read())
        print(name, (out/name).stat().st_size, 'bytes', flush=True)


def neighbors(n_sites, n_letters):
    """(n_letters**n_sites, n_sites*(n_letters-1)) one-substitution neighbor ids, lexicographic site order."""
    n = n_letters**n_sites
    g = np.arange(n)
    powers = n_letters**np.arange(n_sites-1, -1, -1)
    digits = np.stack([(g//p) % n_letters for p in powers], 1)
    out = np.full((n, n_sites*n_letters), -1, np.int64)
    for s, p in enumerate(powers):
        for a in range(n_letters):
            out[:, s*n_letters+a] = np.where(digits[:, s] != a, g+(a-digits[:, s])*p, -1)
    out = np.sort(out, 1)[:, n_sites:]  # the n_sites self-entries sort to the front as -1
    assert out.shape[1] == n_sites*(n_letters-1) and (out >= 0).all()
    return out


def audit(F, nbr, wt_fitness, name):
    """Coverage, neighborhood completeness, floor effects and usable centers for the evolvability metric."""
    meas = ~np.isnan(F)
    per_center = meas[nbr].sum(1)
    full = nbr.shape[1]
    complete = meas & (per_center == full)
    f, nf = F[complete], F[nbr[complete]]
    up = nf > (f[:, None]+MARGIN*wt_fitness)
    above_floor = f >= FLOOR*wt_fitness
    res = dict(dataset=name, genotypes=int(F.size), measured=int(meas.sum()),
               measured_fraction=float(meas.mean()), neighbors_per_genotype=int(full),
               complete_neighborhoods=int(complete.sum()),
               complete_fraction_of_measured=float(complete.sum()/meas.sum()),
               partial={int(t): int((meas & (per_center >= t)).sum()) for t in (full-6, full-16, full-26)},
               wt_fitness=float(wt_fitness), median_fitness_of_complete=float(np.median(f)),
               fraction_at_zero=float(np.mean(f == 0)), fraction_below_floor=float(np.mean(~above_floor)),
               mean_beneficial_fraction=float(up.mean()),
               centers_with_an_improving_neighbor=int(up.any(1).sum()),
               usable_centers=int((above_floor & up.any(1)).sum()))
    res['verdict'] = ('usable' if res['usable_centers'] >= 2000 else
                      'marginal' if res['usable_centers'] >= 500 else 'not usable')
    return res


def gb1(data_dir):
    """Wu et al. (2016): 4 sites (39, 40, 41, 54), 20 letters, I20fit relative to wild-type VDGV = 1."""
    idx = {c: i for i, c in enumerate(AA)}
    d = pd.read_csv(Path(data_dir)/'Mutfit', sep='\t')
    d = d[d['mut'].str.fullmatch(f'[{AA}]{{4}}')].copy()
    d['f'] = pd.to_numeric(d['I20fit'], errors='coerce')
    d = d[d['f'].notna()]
    code = np.array([[idx[c] for c in m] for m in d['mut']]) @ (20**np.arange(3, -1, -1))
    F = np.full(160000, np.nan)
    F[code] = d['f'].to_numpy()
    assert np.isfinite(F).sum() == 149361, 'GB1 usable count differs from the published 149,361'
    wt = F[sum(idx[c]*20**p for c, p in zip('VDGV', (3, 2, 1, 0)))]
    assert abs(wt-1) < 1e-9, wt
    return audit(F, neighbors(4, 20), wt, 'GB1 (Wu et al. 2016, I20fit)')


def self_test():
    nbr = neighbors(2, 3)
    assert nbr.shape == (9, 4)
    for g in range(9):
        assert sorted(nbr[g]) == sorted(h for h in range(9) if sum(a != b for a, b in zip(divmod(g, 3), divmod(h, 3))) == 1)
    for g in range(9):  # symmetric
        assert all(g in nbr[h] for h in nbr[g])
    F = np.arange(9.)  # a strictly increasing landscape: every center but the top has an improving neighbor
    r = audit(F, nbr, 1.0, 'synthetic')
    assert r['measured'] == 9 and r['complete_neighborhoods'] == 9 and r['centers_with_an_improving_neighbor'] == 8
    F2 = F.copy()
    F2[4] = np.nan
    r2 = audit(F2, nbr, 1.0, 'synthetic-hole')
    assert r2['measured'] == 8 and r2['complete_neighborhoods'] == 4, r2  # the 4 neighbors of the hole lose completeness
    print('PASS: neighbor graph is correct and symmetric; completeness and improvement counts behave.')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    elif '--fetch' in sys.argv:
        fetch(sys.argv[sys.argv.index('--fetch')+1])
    elif '--gb1' in sys.argv:
        res = gb1(sys.argv[sys.argv.index('--gb1')+1])
        (HERE/'audit-gb1.json').write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
