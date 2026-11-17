"""Problems 1--3. Run: OPENBLAS_NUM_THREADS=1 python3 pset3_analysis.py.
Dependencies: numpy, scipy, matplotlib. All random seeds and tolerances are fixed.
"""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
OUT = ROOT/'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 10, 'figure.constrained_layout.use': True})
RESULTS = {}


def save(name):
    plt.savefig(OUT/(name+'.pdf'))
    plt.close()


def priors():
    x = np.linspace(-2, 4, 1000)
    normal = lambda x, m, s: np.exp(-.5*((x-m)/s)**2)/(s*np.sqrt(2*np.pi))
    a, b = normal(x, 0, 1), normal(x, 2, .5)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    for ys, label in [(a, 'prior N(0,1)'), (b, 'likelihood N(2,0.25)'),
                      (a*b, 'raw product'), (normal(x, 1.6, np.sqrt(.2)), 'normalized product')]:
        ax[0].plot(x, ys, label=label)
    ax[0].set(xlabel='velocity (arbitrary units)', ylabel='density / product')
    ax[0].legend(fontsize=8)
    s = np.r_[0, np.geomspace(.001, 2, 250)]
    for v in [.02, .2, 2]:
        ax[1].plot(s, v*.1**2/(.1**2+s*s), label=f'v={v} m/s')
    ax[1].set(xlabel='observation uncertainty (m/s)', ylabel='MAP velocity (m/s)')
    ax[1].legend()
    save('p1_priors')


def recover(A, b):
    # Signed x = u-v with u,v >= 0 converts basis pursuit into a linear program.
    n, N = A.shape
    fit = linprog(np.ones(2*N), A_eq=np.c_[A, -A], b_eq=b,
                  bounds=(0, None), method='highs')
    if not fit.success:
        raise RuntimeError(fit.message)
    x1 = fit.x[:N]-fit.x[N:]
    x2 = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.max(np.abs(A@x1-b)) < 1e-7
    return x1, x2


def coins():
    rng = np.random.default_rng(28603)
    N, trials = 100, 200
    truth = np.zeros(N)
    truth[[12, 36, 70]] = [.3, .44, .33]  # Coin numbers in the question start at 1.
    A = rng.integers(0, 2, (25, N)).astype(float)
    b = A@truth
    np.savetxt(ROOT/'p2_forward_matrix.csv', A, delimiter=',', fmt='%d')
    np.savetxt(ROOT/'p2_forward_b.csv', b, delimiter=',', fmt='%.8g')
    RESULTS['p2_forward_b'] = b.tolist()
    counts = np.zeros((5, 21, 2), dtype=int)
    fixed = np.zeros((21, 2), dtype=int)
    ns = np.arange(5, 26)
    for j, n in enumerate(ns):
        for _ in range(trials):
            A = rng.integers(0, 2, (n, N)).astype(float)
            x1, x2 = recover(A, A@truth)
            fixed[j] += [np.max(np.abs(x1-truth)) < 1e-6,
                         np.max(np.abs(x2-truth)) < 1e-6]
            for k in range(1, 6):
                x = np.zeros(N)
                x[rng.choice(N, k, replace=False)] = .3
                x1, x2 = recover(A, A@x)
                counts[k-1, j] += [np.max(np.abs(x1-x)) < 1e-6,
                                   np.max(np.abs(x2-x)) < 1e-6]
        print(f'coins n={n} done', flush=True)
    rates, fr = counts/trials, fixed/trials
    np.savetxt(ROOT/'p2_fixed_success.csv', np.c_[ns, fr], delimiter=',',
               header='n,L1,L2', comments='')
    rows = [[k, n, *rates[k-1, j]] for k in range(1, 6) for j, n in enumerate(ns)]
    np.savetxt(ROOT/'p2_scaling_success.csv', rows, delimiter=',',
               header='k,n,L1,L2', comments='')
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    ax[0].errorbar(ns, fr[:, 0], yerr=np.sqrt(fr[:, 0]*(1-fr[:, 0])/trials),
                   marker='.', label='L1, fixed 3 coins')
    ax[0].plot(ns, fr[:, 1], '--', label='minimum L2 norm')
    for k in range(1, 6):
        ax[1].plot(ns, rates[k-1, :, 0], '.-', label=f'k={k}')
    for a in ax:
        a.set(xlabel='number of weighings n', ylabel='exact recovery fraction', ylim=(-.03, 1.03))
        a.legend(fontsize=8)
    save('p2_recovery')
    half = []
    for r in rates[:, :, 0]:
        j = np.flatnonzero(r >= .5)[0]
        half.append(float(ns[j] if j == 0 else np.interp(.5, r[j-1:j+1], ns[j-1:j+1])))
    k = np.arange(1, 6)
    scale = k*np.log(N/k)
    C = float(scale@half/(scale@scale))
    plt.figure(figsize=(5.5, 3.7))
    plt.plot(k/N, half, 'o', label='empirical 50% crossing')
    plt.plot(k/N, C*scale, '-', label=f'{C:.3f} k ln(N/k)')
    plt.xlabel('counterfeit fraction k/N')
    plt.ylabel('weighings n at 50% recovery')
    plt.legend()
    save('p2_scaling')
    RESULTS['p2'] = {'trials': trials, 'n50': half, 'C': C,
                     'fixed_rates_at_5_15_25': fr[[0, 10, 20]].tolist()}


def generate(N, rng):
    a = rng.uniform(-1, 1, 11)
    x = rng.uniform(-5, 5, N)
    f = np.polynomial.polynomial.polyval(x, a)
    sigma = np.ptp(f)/10
    assert sigma > 0
    return x, f+rng.normal(0, sigma, N), sigma


def polyfit_errors(x, y, sigma, maxdegree=20):
    # Rescaling x changes coefficients, not the polynomial model space.
    return np.array([np.sum((y-np.polyval(np.polyfit(x/5, y, k), x/5))**2)/sigma**2
                     for k in range(min(maxdegree, len(x)-1)+1)])


def qr_errors(x, y, sigma, maxdegree=20):
    # Nested Chebyshev columns span the same spaces as monomials.
    # A single QR replaces separate least-squares fits at every degree.
    V = np.polynomial.chebyshev.chebvander(x/5, min(maxdegree, len(x)-1))
    Q, _ = np.linalg.qr(V, mode='reduced')
    errors = (y@y-np.cumsum((Q.T@y)**2))/sigma**2
    return np.maximum(errors, 0)


def bic():
    rng = np.random.default_rng(19803)
    x, y, sigma = generate(20, rng)
    chi = polyfit_errors(x, y, sigma, 12)
    assert np.all(np.diff(chi) < 1e-5)
    assert np.allclose(chi, qr_errors(x, y, sigma, 12), atol=1e-6, rtol=1e-6)
    deg = np.arange(len(chi))
    score = chi/2+(deg+1)*np.log(20)/2
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(deg, chi, 'o-')
    ax[0].set(xlabel='degree K', ylabel='minimum chi squared')
    ax[1].plot(deg, score, 'o-')
    ax[1].set(xlabel='degree K', ylabel='BIC (common constants removed)')
    save('p3_single')
    ns = np.unique(np.r_[np.rint(3*np.logspace(0, 4, 40)).astype(int), 20])
    rows = []
    for N in ns:
        choices = []
        for _ in range(500):
            x, y, sigma = generate(int(N), rng)
            errors = qr_errors(x, y, sigma)
            degrees = np.arange(len(errors))
            choices.append(int(np.argmin(errors/2+(degrees+1)*np.log(N)/2)))
        mean, variance = float(np.mean(choices)), float(np.var(choices))
        rows.append([int(N), mean, variance])
        if N == 20:
            RESULTS['p3_N20'] = {'mean': mean, 'variance': variance,
                                 'histogram': np.bincount(choices, minlength=21).tolist()}
        print(f'BIC N={N}: mean={mean:.3f}, var={variance:.3f}', flush=True)
    rows = np.array(rows)
    np.savetxt(ROOT/'p3_bic_results.csv', rows, delimiter=',',
               header='N,mean_K,variance_K', comments='')
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, spread, label in [(ax[0], rows[:, 2], 'variance (requested)'),
                             (ax[1], np.sqrt(rows[:, 2]), 'standard deviation')]:
        a.errorbar(rows[:, 0], rows[:, 1], yerr=spread, fmt='.-', capsize=2, label=label)
        a.axhline(10, color='black', ls='--', label='true degree 10')
        a.set(xscale='log', xlabel='sample size N', ylabel='selected degree K')
        a.legend(fontsize=8)
    save('p3_bic')
    RESULTS['p3_last'] = rows[-1].tolist()


if __name__ == '__main__':
    priors()
    coins()
    bic()
    (ROOT/'simulation_results.json').write_text(json.dumps(RESULTS, indent=2)+'\n')
