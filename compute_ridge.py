"""Recompute the Gaussian ridge experiment for English Figure 5."""
import os

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dshap.bounds import judo, krz
from dshap.config import (BATCH_SIZE, EXTREMA_DRAWS, EXTREMA_SEED, M, REFERENCE_DRAWS, REFERENCE_SEED,
                          RESULTS_DIR, RIDGE_MAX_GAMMA, RIDGE_METRIC_QS, RIDGE_REMAINDER_QS, SEEDS)
from dshap.data import load_addition_data, load_valuation_data

BASE_GAMMAS = np.unique(np.r_[0., 1e-8, 1e-6, .005, np.geomspace(1e-4, 100., 13)])
PANEL_GAMMAS = BASE_GAMMAS[BASE_GAMMAS <= RIDGE_MAX_GAMMA]
METRIC_GAMMAS = np.union1d(PANEL_GAMMAS, [2.5, 3., 5.])
METHODS = {'judo': judo, 'krz': krz}


def size_rng(offset, seed, j):
    return np.random.default_rng(np.random.SeedSequence([offset, seed, j]))


def spectral_terms(designs, X, residual, beta, gammas):
    """Main term and full noise-integrated risk gain in the Gram eigenbasis."""
    count, j, d = designs.shape
    _, singular, vectors = np.linalg.svd(designs, full_matrices=j < d)
    eigenvalues = np.zeros((count, d))
    eigenvalues[:, :min(j, d)] = singular**2

    projection = vectors @ X.T
    weights = projection.swapaxes(1, 2)**2
    inverse = 1 / (eigenvalues[:, :, None] + gammas)
    covariance = eigenvalues[:, :, None] * inverse**2
    u, v, cov_u, mixed = np.split(weights @ np.concatenate(
        (inverse, inverse**2, covariance, inverse * covariance), axis=2), 4, axis=2)
    cross = (projection * (vectors @ beta)[:, :, None]).swapaxes(1, 2)
    bias, bias_mixed = np.split(cross @ np.concatenate(
        (gammas * inverse, gammas * inverse**2), axis=2), 2, axis=2)
    denominator = 1 + u
    mu = residual[None, :, None] + bias
    main = v * (2 + u - residual[None, :, None]**2) / denominator**2
    full = 2 * (mixed + mu * bias_mixed) / denominator - v * (cov_u + mu**2) / denominator**2
    if gammas[0] == 0:
        full[:, :, 0] = main[:, :, 0]
    return main, full


def reverse_sum(values):
    """Sum per-size quantities from each size through m-1, with Shapley weight 1/m."""
    return np.cumsum(values[::-1], axis=0)[::-1] / M


def ridge_seed(seed):
    data = load_valuation_data('gaussian30', seed)
    addition = load_addition_data('gaussian30', seed)
    gammas = METRIC_GAMMAS
    sizes = np.arange(1, M)
    shape = (len(sizes), len(data.X), len(gammas))
    main_mean, full_mean = (np.full(shape, np.nan) for _ in range(2))
    L, U = (np.full((len(sizes), len(gammas)), np.nan) for _ in range(2))
    for i, j in enumerate(sizes):
        # A finite Gaussian mean at gamma=0 requires j >= d+2.
        valid = slice(int(j < data.p + 2), None)
        grid = gammas[valid]
        rng = size_rng(REFERENCE_SEED, seed, j)
        total_main, total_full = (np.zeros((len(data.X), len(grid))) for _ in range(2))
        for start in range(0, REFERENCE_DRAWS, BATCH_SIZE):
            count = min(BATCH_SIZE, REFERENCE_DRAWS - start)
            designs = data.draw_coalitions(rng, count, j)
            main, full = spectral_terms(designs, data.X, data.residual, addition.beta, grid)
            total_main += main.sum(axis=0)
            total_full += full.sum(axis=0)
        main_mean[i, :, valid] = total_main / REFERENCE_DRAWS
        full_mean[i, :, valid] = total_full / REFERENCE_DRAWS

        draws = data.draw_coalitions(size_rng(EXTREMA_SEED, seed, j), EXTREMA_DRAWS, j)
        singular = np.linalg.svd(draws, compute_uv=False)
        largest = (singular[:, 0]**2).max()
        smallest = 0. if j < data.p else (singular[:, -1]**2).min()
        L[i, valid], U[i, valid] = 1 / (largest + grid), 1 / (smallest + grid)

    reference = reverse_sum(full_mean)
    remainder = reference - reverse_sum(main_mean)
    h_rows, metric_rows = [], []
    for q in RIDGE_REMAINDER_QS:
        for gi in np.flatnonzero(np.isin(gammas, PANEL_GAMMAS)):
            if gammas[gi] > 0 or q >= data.p + 3:
                h_rows.append((q, gammas[gi], remainder[q - 2, :, gi].mean()))

    for method, formula in METHODS.items():
        bounds = formula(data.r[None, :, None], data.e2[None, :, None], L[:, None, :], U[:, None, :])
        lower, upper = (reverse_sum(side) for side in bounds)
        for q in RIDGE_METRIC_QS:
            for gi, gamma in enumerate(gammas):
                if gamma == 0 and q < data.p + 3:
                    continue
                lo, hi, target = (values[q - 2, :, gi] for values in (lower, upper, reference))
                rho = spearmanr(lo, target).statistic
                coverage = ((lo <= target) & (target <= hi)).mean()
                metric_rows.append((method, q, gamma, rho, coverage))
    return h_rows, metric_rows


def test_mse():
    """Mean held-out MSE for ridge fitted on all 200 candidates of each seed."""
    dense = np.geomspace(1e-8, 100., 241)
    dense = dense[~np.isclose(dense[:, None], BASE_GAMMAS[None, :], rtol=1e-12, atol=0).any(axis=1)]
    gammas = np.sort(np.r_[BASE_GAMMAS, dense])
    losses = []
    for seed in SEEDS:
        data = load_addition_data('gaussian30', seed)
        U, singular, Vt = np.linalg.svd(data.candidate_X, full_matrices=False)
        coefficients = Vt.T @ ((singular[:, None] / (singular[:, None]**2 + gammas))
                               * (U.T @ data.candidate_y)[:, None])
        losses.append(np.mean((data.test_X @ coefficients - data.test_y[:, None])**2, axis=0))
    return pd.DataFrame({'gamma': gammas, 'test_mse_mean': np.mean(losses, axis=0)})


def main(output=RESULTS_DIR / 'ridge'):
    h_rows, metric_rows = [], []
    for seed in SEEDS:
        h, metrics = ridge_seed(seed)
        h_rows.extend(h)
        metric_rows.extend(metrics)
        print(f'ridge seed {seed} complete', flush=True)

    remainder = pd.DataFrame(h_rows, columns=['q', 'gamma', 'h_mean'])
    metrics = pd.DataFrame(metric_rows, columns=['method', 'q', 'gamma', 'rho_lower', 'coverage'])
    if not (np.isfinite(remainder.h_mean).all() and np.isfinite(metrics.rho_lower).all()):
        raise FloatingPointError('Non-finite ridge results on the figure grid')
    output.mkdir(parents=True, exist_ok=True)
    remainder.groupby(['q', 'gamma'], as_index=False).mean().to_csv(output / 'remainder.csv', index=False)
    metrics.groupby(['method', 'q', 'gamma'], as_index=False).mean().to_csv(output / 'metrics.csv', index=False)
    test_mse().to_csv(output / 'test_mse.csv', index=False)
    print(f'{output} written')


if __name__ == '__main__':
    main()
