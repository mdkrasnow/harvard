"""Problem 4: degree selection and L1/L2 fits on the supplied polynomial.csv.
Use python3 pset3_regression.py (NumPy, Matplotlib and scikit-learn required).
"""
from pathlib import Path
import json
import numpy as np
from numpy.polynomial import Legendre, Polynomial
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def run(path=ROOT/'polynomial.csv', output=ROOT):
    data = np.genfromtxt(path, delimiter=',', names=True)
    x, y = data['x'], data['y']
    assert len(x) > 20 and np.isfinite(x).all() and np.isfinite(y).all()
    # Hold out a test set once. Neither degree nor penalty sees its targets.
    train, test = train_test_split(np.arange(len(x)), test_size=.2, random_state=28604)
    lo, hi = float(x[train].min()), float(x[train].max())
    z = 2*(x-lo)/(hi-lo)-1
    # Legendre basis reduces monomial collinearity; it still represents polynomials.
    # L1 sparsity is basis-dependent, so degree is selected separately by CV.
    X = np.polynomial.legendre.legvander(z, 12)[:, 1:]
    cv = KFold(5, shuffle=True, random_state=19804)
    summaries = {}
    curves = []
    models = {}
    for method in ['L1', 'L2']:
        records = []
        for degree in range(1, 13):
            estimator = (Lasso(max_iter=100000, tol=1e-8) if method == 'L1' else Ridge())
            pipe = Pipeline([('scale', StandardScaler()), ('fit', estimator)])
            grid = GridSearchCV(pipe, {'fit__alpha': np.logspace(-4, 3, 29)},
                                scoring='neg_mean_squared_error', cv=cv)
            grid.fit(X[train, :degree], y[train])
            i = grid.best_index_
            records.append((degree, -grid.best_score_,
                            grid.cv_results_['std_test_score'][i]/np.sqrt(5),
                            grid.best_params_['fit__alpha'], grid.best_estimator_))
        best = min(records, key=lambda r: r[1])
        # One-standard-error rule: prefer the lowest degree with comparable CV error.
        selected = next(r for r in records if r[1] <= best[1]+best[2])
        degree, mse, se, alpha, model = selected
        models[method] = (degree, model)
        scaler, fit = model['scale'], model['fit']
        leg = np.r_[fit.intercept_-(fit.coef_/scaler.scale_)@scaler.mean_,
                    fit.coef_/scaler.scale_]
        # Convert back to coefficients of 1,x,x^2,... in the ORIGINAL x units.
        coef = Legendre(leg, domain=[lo, hi]).convert(kind=Polynomial).coef
        prediction = model.predict(X[:, :degree])
        assert np.allclose(np.polynomial.polynomial.polyval(x, coef), prediction,
                           atol=1e-6, rtol=1e-8)
        summaries[method] = {'degree': degree, 'alpha': float(alpha),
                             'cv_mse': float(mse), 'cv_se': float(se),
                             'minimum_cv_degree': best[0],
                             'train_mse': mean_squared_error(y[train], prediction[train]),
                             'test_mse': mean_squared_error(y[test], prediction[test]),
                             'coefficients': coef.tolist()}
        curves.append([r[:4] for r in records])
    output = Path(output)
    (output/'figures').mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    order = np.argsort(x)
    ax[0].scatter(x[train], y[train], s=5, alpha=.3, label='training')
    ax[0].scatter(x[test], y[test], s=7, alpha=.4, label='held-out test')
    for method, color, records in zip(['L1', 'L2'], ['C2', 'C3'], curves):
        degree, model = models[method]
        ax[0].plot(x[order], model.predict(X[order, :degree]), color=color,
                   label=f'{method}, degree {degree}')
        a = np.array(records)
        ax[1].errorbar(a[:, 0], a[:, 1], yerr=a[:, 2], fmt='.-', label=method)
    ax[0].set(xlabel='x', ylabel='y')
    ax[1].set(xlabel='maximum polynomial degree', ylabel='5-fold validation MSE', yscale='log')
    for a in ax:
        a.legend(fontsize=8)
    fig.savefig(output/'figures/p4_regression.pdf')
    plt.close(fig)
    # An unpenalized refit is a useful comparison, not a new selection on test data.
    degree = summaries['L1']['degree']
    coef = np.polynomial.polynomial.polyfit(x[train], y[train], degree)
    summaries['OLS_comparison'] = {'degree': degree, 'coefficients': coef.tolist(),
        'test_mse': mean_squared_error(y[test], np.polynomial.polynomial.polyval(x[test], coef))}
    summaries['data'] = {'N': len(x), 'train': len(train), 'test': len(test),
                         'x_min': float(x.min()), 'x_max': float(x.max())}
    (output/'regression_results.json').write_text(json.dumps(summaries, indent=2)+'\n')
    np.savetxt(output/'p4_cv_results.csv', np.vstack([
        np.c_[np.full(12, i+1), np.asarray(c)] for i, c in enumerate(curves)]),
        delimiter=',', header='penalty_1_L1_2_L2,degree,cv_mse,cv_se,alpha', comments='')
    print(json.dumps(summaries, indent=2))
    return summaries


if __name__ == '__main__':
    run()
