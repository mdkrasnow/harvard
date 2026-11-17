"""Independent target-identification checks; no assay-label access or training.

Run: python3 'senior/thesis/documentation/Informed Thesis Plan/target_checks.py'
Clean X ~ N(0, diag(variance)), noise ~ N(0,I), gamma ~ Uniform(0,1).
The field sign and c(gamma) follow the pinned native direct EqM implementation.
"""

import json
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def marginal_field(point, variance=(0.25, 4.0)):
    """Exact Gaussian conditional-mean field and its analytic Jacobian."""
    x, variance = np.asarray(point, dtype=float), np.asarray(variance, dtype=float)
    assert x.shape == variance.shape == (2,) and (variance > 0).all()

    def integrand(gamma):
        v = gamma**2 * variance + (1 - gamma)**2
        density = np.exp(-0.5 * np.sum(x*x/v)) / (2*np.pi*np.sqrt(v.prod()))
        multiplier = 4 * min(1.0, 5 - 5*gamma)
        coefficient = multiplier * (gamma*variance - (1-gamma)) / v
        score = -x/v
        return np.r_[density, density*coefficient, density*score,
                     (density*coefficient[:, None]*score[None, :]).ravel()]

    moments = sum(quad_vec(integrand, lo, hi, epsabs=1e-12, epsrel=1e-12)[0]
                  for lo, hi in [(0.0, 0.8), (0.8, 1.0)])
    density, b, dd, db = moments[0], moments[1:3], moments[3:5], moments[5:].reshape(2, 2)
    field = x*b/density
    jacobian = np.diag(b/density) + x[:, None]*(db/density - b[:, None]*dd[None, :]/density**2)
    return field, jacobian


def finite_library_field(points, clean, quadrature_order):
    """Bayes field for a uniform finite clean library, marginalizing hidden gamma.

    Stream log-scaled likelihoods: do not materialize points x gamma x library.
    The second moment distinguishes irreducible target noise from field error.
    """
    d = clean.shape[1]
    x2, z2 = (points*points).sum(1), (clean*clean).sum(1)
    dot = points @ clean.T
    distance_to_clean = np.maximum(x2[:, None]+z2[None, :]-2*dot, 0)
    shift = np.full(len(points), -np.inf)
    denominator, second = np.zeros(len(points)), np.zeros(len(points))
    coefficients = np.zeros((len(points), len(clean)))
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    for lo, hi in [(0.0, 0.8), (0.8, 1.0)]:
        for node, weight in zip(nodes, weights):
            g = (lo+hi)/2 + (hi-lo)*node/2
            distance = np.maximum(x2[:, None]+g*g*z2[None, :]-2*g*dot, 0)
            log_weight = -d*np.log1p(-g)-distance/(2*(1-g)**2)+np.log(weight*(hi-lo)/2)
            peak = np.maximum(shift, log_weight.max(1))
            rescale, w = np.exp(shift-peak), np.exp(log_weight-peak[:, None])
            b = 4*min(1.0, 5-5*g)/(1-g)
            denominator = denominator*rescale+w.sum(1)
            coefficients = coefficients*rescale[:, None]+b*w
            second = second*rescale+b*b*(w*distance_to_clean).sum(1)
            shift = peak
    field = (coefficients@clean-points*coefficients.sum(1)[:, None])/denominator[:, None]
    moment = second/denominator/d
    variance = moment-(field*field).mean(1)
    assert variance.min() > -1e-7
    return field, moment, np.maximum(variance, 0)


def empirical_check():
    """Training-only target audit and stored-field inference; no new label access."""
    folder = Path(__file__).resolve().parents[2]/'Datasets and Data Loading/poelwijk'
    archive = folder/'results.npz'
    before = hashlib.sha256(archive.read_bytes()).hexdigest()
    with np.load(folder/'embeddings.npz', allow_pickle=False) as cache:
        embeddings = cache['embeddings']
    with np.load(archive, allow_pickle=False) as saved:
        ids = saved['primary/train_ids']
        assert (saved['split'][ids] == 1).all()
        clean = ((embeddings[ids]-saved['primary/x_mean'])/saved['primary/x_std']).astype(float)
    rng = np.random.default_rng(20261024)
    indices = rng.integers(len(clean), size=24)
    gamma = np.repeat([0.1, 0.3, 0.5, 0.7, 0.85, 0.95], 4)[:, None]
    points = gamma*clean[indices]+(1-gamma)*rng.standard_normal((24, 320))
    _, vectors = np.linalg.eigh(clean.T@clean/len(clean))
    pc1, pc2 = vectors[:, -1].copy(), vectors[:, -2].copy()
    for vector in [pc1, pc2]:
        vector *= np.sign(vector[np.argmax(np.abs(vector))])
    normal = np.random.default_rng(20261025).standard_normal(320)
    normal -= (normal@pc1)*pc1
    normal /= np.linalg.norm(normal)
    queries = []
    for direction in [pc2, normal]:
        for h in [0.01, 0.001, 0.0001]:
            queries.extend([points[12]+h*pc1, points[12]-h*pc1,
                            points[12]+h*direction, points[12]-h*direction])
    all_points = np.r_[points, queries]
    f256, _, _ = finite_library_field(all_points, clean, 256)
    f512, moment, variance = finite_library_field(all_points, clean, 512)
    relative_change = np.linalg.norm(f512-f256)/np.linalg.norm(f512)
    assert relative_change < 1e-6
    curls, offset = {}, 24
    for name, direction in [('PC1-PC2', pc2), ('PC1-random-orthogonal', normal)]:
        values = []
        for h in [0.01, 0.001, 0.0001]:
            f = f512[offset:offset+4]
            offset += 4
            values.append(float(((f[0]-f[1])@direction-(f[2]-f[3])@pc1)/(2*h)))
        assert abs(values[-1]-values[-2]) < 1e-5 and abs(values[-1]) > 0.1
        curls[name] = values
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(folder.parent.parent/'models'))
    import torch
    from scalar_eqm import ProteinScalarEqM
    torch.set_num_threads(4)
    excess_errors = {}
    with np.load(archive, allow_pickle=False) as saved:
        for objective in ['supervised', 'combined', 'eqm_only']:
            key = f'primary/{objective}/seed0'
            model = ProteinScalarEqM().cpu()
            model.load_state_dict({name[len(key+'/state/'):]: torch.from_numpy(saved[name].copy())
                                   for name in saved.files if name.startswith(key+'/state/')})
            model.eval()
            predicted = model(torch.tensor(points, dtype=torch.float32), train=False).detach().numpy()
            excess_errors[objective] = float(np.mean((predicted-f512[:24])**2)/np.mean(f512[:24]**2))
            assert all(p.grad is None for p in model.parameters())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == before
    return dict(training_probes=24, probe_seed=20261024, local_gamma=0.7,
                h=[0.01, 0.001, 0.0001], local_curls=curls,
                quadrature_relative_change=float(relative_change),
                conditional_noise_fraction=float(variance[:24].mean()/moment[:24].mean()),
                selected_seed0_excess_field_error_over_zero=excess_errors,
                original_pilot_sha256=before)


def projection_check(size):
    """Finite-domain weighted edge-gradient projection, not a neural fit."""
    x, y = np.linspace(-2.5, 2.5, size), np.linspace(-4, 4, size)
    dx, dy = x[1]-x[0], y[1]-y[0]
    xx, yy = np.meshgrid(x, y)
    points = np.c_[xx.ravel(), yy.ravel()]
    index = np.arange(size*size).reshape(size, size)
    left = np.r_[index[:, :-1].ravel(), index[:-1, :].ravel()]
    right = np.r_[index[:, 1:].ravel(), index[1:, :].ravel()]
    axis = np.r_[np.zeros(size*(size-1), dtype=int), np.ones(size*(size-1), dtype=int)]
    spacing = np.where(axis == 0, dx, dy)
    middle = (points[left]+points[right])/2
    density, numerator = np.zeros(len(middle)), np.zeros_like(middle)
    nodes, weights = np.polynomial.legendre.leggauss(96)
    variance = np.array([0.25, 4.0])
    for lo, hi in [(0.0, 0.8), (0.8, 1.0)]:
        for node, weight in zip(nodes, weights):
            g, w = (lo+hi)/2+(hi-lo)*node/2, weight*(hi-lo)/2
            v = g*g*variance+(1-g)**2
            p = np.exp(-0.5*np.sum(middle*middle/v, axis=1))/(2*np.pi*np.sqrt(v.prod()))
            density += w*p
            numerator += w*p[:, None]*4*min(1.0, 5-5*g)*(g*variance-(1-g))/v*middle
    field = numerator/density[:, None]
    mass = density*dx*dy
    boundary = (((axis == 0) & np.isclose(np.abs(middle[:, 1]), 4))
                | ((axis == 1) & np.isclose(np.abs(middle[:, 0]), 2.5)))
    mass[boundary] *= 0.5
    root, row = np.sqrt(mass), np.arange(len(left))
    a = coo_matrix((np.r_[-root/spacing, root/spacing],
                    (np.r_[row, row], np.r_[left, right])),
                   shape=(len(left), len(points))).tocsr()
    b = -root*field[row, axis]
    a = a[:, np.arange(len(points)) != len(points)//2]
    energy = spsolve(a.T@a, a.T@b)
    residual = a@energy-b
    assert np.linalg.norm(a.T@residual)/np.linalg.norm(a.T@b) < 1e-8
    return float((residual@residual)/(b@b))


if __name__ == '__main__':
    # Preflight the proposed conservative fixture using its exact field, not a fit.
    def potential(points):
        x, y = points[:, 0], points[:, 1]
        return 0.25*(x*x-1)**2+0.5*(y-0.5*x)**2+0.1*x

    roots = np.sort(np.roots([1.0, 0.0, -1.0, 0.1]))
    assert np.isreal(roots).all()
    minima = np.c_[roots[[0, 2]], 0.5*roots[[0, 2]]]
    for root in roots[[0, 2]]:
        assert np.linalg.eigvalsh([[3*root*root-0.75, -0.5], [-0.5, 1]]).min() > 0
    assert np.linalg.det([[3*roots[1]**2-0.75, -0.5], [-0.5, 1]]) < 0
    state = np.random.default_rng(20261023).uniform(-2, 2, (1024, 2))
    previous = potential(state)
    for _ in range(1000):
        x, y = state[:, 0], state[:, 1]
        gradient = np.c_[x*(x*x-1)-0.5*(y-0.5*x)+0.1, y-0.5*x]
        state = state-0.01*gradient
        current = potential(state)
        assert np.all(current <= previous+1e-12) and np.isfinite(state).all()
        previous = current
    distance = np.linalg.norm(state[:, None, :]-minima[None, :, :], axis=2).min(1)
    assert np.mean(distance < 0.1) >= 0.99
    print('PASS: conservative fixture has two minima/one saddle; exact descent is finite, decreases W, and reaches minima for >=99% of common starts.')

    point = np.array([0.7, 1.1])
    field, jacobian = marginal_field(point)
    analytic_curl = jacobian[1, 0] - jacobian[0, 1]
    finite_curls = []
    for step in [1e-2, 1e-3, 1e-4, 1e-5]:
        ex, ey = np.array([step, 0]), np.array([0, step])
        derivative_x = (marginal_field(point+ex)[0] - marginal_field(point-ex)[0])/(2*step)
        derivative_y = (marginal_field(point+ey)[0] - marginal_field(point-ey)[0])/(2*step)
        finite_curls.append(float(derivative_x[1]-derivative_y[0]))
    np.testing.assert_allclose(finite_curls[-1], analytic_curl, rtol=1e-8)
    assert abs(analytic_curl) > 2.5

    # Counterclockwise circulation and independent Stokes check on the same rectangle.
    circulation = (quad(lambda x: marginal_field([x, 0.9])[0][0], 0.5, 0.9)[0]
                   + quad(lambda y: marginal_field([0.9, y])[0][1], 0.9, 1.3)[0]
                   - quad(lambda x: marginal_field([x, 1.3])[0][0], 0.5, 0.9)[0]
                   - quad(lambda y: marginal_field([0.5, y])[0][1], 0.9, 1.3)[0])
    nodes, weights = np.polynomial.legendre.leggauss(10)
    area_integral = 0.0
    for i, x in enumerate(nodes):
        for j, y in enumerate(nodes):
            _, jac = marginal_field([0.7+0.2*x, 1.1+0.2*y])
            area_integral += 0.04*weights[i]*weights[j]*(jac[1, 0]-jac[0, 1])
    np.testing.assert_allclose(circulation, area_integral, rtol=1e-8)
    assert abs(circulation) > 0.4

    # Isotropy gives a radial, conservative control and the weighted-label counterexample.
    _, isotropic_jac = marginal_field(point, (1.0, 1.0))
    np.testing.assert_allclose(isotropic_jac, isotropic_jac.T, atol=1e-12)
    for x in [0.5, 1.0, 2.0]:
        positive = marginal_field([x, 0], (1.0, 1.0))[0]
        negative = marginal_field([-x, 0], (1.0, 1.0))[0]
        np.testing.assert_allclose(positive, -negative, rtol=1e-12, atol=1e-12)
        assert positive[0] < 0
    energy_difference = -quad(lambda x: marginal_field([x, 0], (1.0, 1.0))[0][0], -1, 1)[0]
    np.testing.assert_allclose(energy_difference, 0, atol=1e-12)
    print(json.dumps(dict(field=field.tolist(), jacobian=jacobian.tolist(),
                          analytic_curl=float(analytic_curl), finite_difference_curls=finite_curls,
                          counterclockwise_circulation=circulation, area_integral=area_integral,
                          isotropic_energy_difference=energy_difference), indent=2))
    print('PASS: analytic/finite-difference/Stokes checks agree; isotropic control and energy-ranking counterexample pass.')
    projections = {size: projection_check(size) for size in [33, 65, 129]}
    assert 0 < projections[129] < 1 and abs(projections[129]-projections[65]) < 0.001
    print('Finite-domain weighted projection residuals:', json.dumps(projections))
    # Label-aware conditional alternative: exact regression-equivalent null control.
    c = lambda g: 4*min(1.0, 5-5*g)
    mean_c = quad(c, 0, 0.8)[0]+quad(c, 0.8, 1)[0]
    kappa = 2*mean_c
    np.testing.assert_allclose(kappa, 7.2, rtol=1e-12)
    constant = 64/1215
    for label in [-2.0, 0.0, 1.5]:
        for prediction in [-0.3, 0.0, 2.0]:
            loss = sum(quad(lambda g: (prediction-(g+c(g)/kappa)*label)**2
                            + (c(g)/kappa-(1-g))**2, lo, hi)[0]
                       for lo, hi in [(0.0, 0.8), (0.8, 1.0)])
            derivative = sum(quad(lambda g: 2*(prediction-(g+c(g)/kappa)*label), lo, hi)[0]
                             for lo, hi in [(0.0, 0.8), (0.8, 1.0)])
            np.testing.assert_allclose(loss, (prediction-label)**2+constant*(label*label+1), atol=1e-12)
            np.testing.assert_allclose(derivative, 2*(prediction-label), atol=1e-12)
    gain = np.array([c(g)/(1-g) for g in np.linspace(0, 0.9999, 1000)])
    assert gain.min() >= 4-1e-10 and gain.max() <= 20+1e-10
    assert np.max(np.abs(1-0.05*gain)) <= 0.8+1e-10
    rng = np.random.default_rng(314159)
    gamma, noise = rng.uniform(size=100000), rng.standard_normal(100000)
    label, prediction = -1.3, 0.7
    corrupted = gamma*label+(1-gamma)*noise
    target = 4*np.minimum(1, 5-5*gamma)*(label-noise)
    sampled_loss = ((kappa*(prediction-corrupted)-target)/kappa)**2
    expected = (prediction-label)**2+constant*(label*label+1)
    assert abs(sampled_loss.mean()-expected) < 5*sampled_loss.std()/np.sqrt(len(gamma))
    predicted_relative = 0.5*kappa*((corrupted-prediction)**2-prediction**2)
    target_relative = 0.5*kappa*((corrupted-label)**2-label**2)
    relative_potential_loss = ((predicted_relative-target_relative)/kappa)**2
    expected = (label*label+1)*(prediction-label)**2/3
    assert abs(relative_potential_loss.mean()-expected) < 5*relative_potential_loss.std()/np.sqrt(len(gamma))
    print('PASS: conditional quadratic EqM loss/gradient equals MSE plus a parameter-independent constant; oracle root iteration contracts by <=0.8.')
    print(json.dumps(empirical_check(), indent=2))
    print('PASS: empirical training-only target has nonzero local curl; quadrature converged; original archive unchanged.')
