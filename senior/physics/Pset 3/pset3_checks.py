"""Small independent checks; run after both numerical scripts."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from pset3_analysis import recover, polyfit_errors, qr_errors

ROOT = Path(__file__).resolve().parent


def check():
    # Known signed sparse recovery in a simple underdetermined sensing system.
    A = np.array([[1., 0, .2], [0, 1, .2]])
    truth = np.array([.3, -.44, 0])
    sparse, dense = recover(A, A@truth)
    assert np.allclose(sparse, truth, atol=1e-8)
    assert np.allclose(A@dense, A@truth)
    assert np.linalg.norm(dense) <= np.linalg.norm(truth)

    # Exact forward problem and finite-sample probability bounds.
    A = np.loadtxt(ROOT/'p2_forward_matrix.csv', delimiter=',')
    b = np.loadtxt(ROOT/'p2_forward_b.csv', delimiter=',')
    truth = np.zeros(100)
    truth[[12, 36, 70]] = [.3, .44, .33]
    assert A.shape == (25, 100) and np.isin(A, [0, 1]).all()
    assert np.allclose(A@truth, b)
    sparse, _ = recover(A, b)
    assert np.allclose(sparse, truth, atol=1e-6)
    rates = np.loadtxt(ROOT/'p2_scaling_success.csv', delimiter=',', skiprows=1)
    assert ((rates[:, 2:] >= 0) & (rates[:, 2:] <= 1)).all()

    # Different polynomial bases must give the same minimized objective.
    rng = np.random.default_rng(42)
    x = rng.uniform(-5, 5, 60)
    y = .4*x**3-2*x+rng.normal(size=60)
    errors = polyfit_errors(x, y, 1, 20)
    assert np.allclose(errors, qr_errors(x, y, 1, 20), atol=1e-6)
    assert np.all(np.diff(errors) <= 1e-6)

    # Gaussian Fisher information: integrate the squared score independently.
    fprime, sigma, sigmaprime = 1.7, .8, -.3
    integrand = lambda z: ((fprime/sigma*z+sigmaprime/sigma*(z*z-1))**2
                          * np.exp(-z*z/2)/np.sqrt(2*np.pi))
    numerical = quad(integrand, -np.inf, np.inf)[0]
    assert np.isclose(numerical, fprime**2/sigma**2+2*(sigmaprime/sigma)**2)

    # Check the AdaBoost coefficient against scalar optimization.
    epsilon = .23
    loss = lambda a: (1-epsilon)*np.exp(-a/2)+epsilon*np.exp(a/2)
    optimum = minimize_scalar(loss).x
    assert np.isclose(optimum, np.log((1-epsilon)/epsilon), atol=1e-6)

    # Finite Gram matrices: sum, diagonal weighting and elementwise product.
    X = rng.normal(size=(10, 4))
    G1, G2 = X@X.T, np.exp(-((X[:, None]-X[None, :])**2).sum(axis=2))
    d = rng.normal(size=10)
    for G in [G1+G2, d[:, None]*G1*d[None, :], G1*G2]:
        assert np.linalg.eigvalsh(G).min() > -1e-10

    result = json.loads((ROOT/'simulation_results.json').read_text())
    hist = np.array(result['p3_N20']['histogram'])
    assert hist.sum() == 500
    assert np.isclose(hist@np.arange(len(hist))/500, result['p3_N20']['mean'])
    print('All numerical checks passed.')


if __name__ == '__main__':
    check()
