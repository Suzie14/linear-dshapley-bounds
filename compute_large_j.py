"""Spearman correlation of the per-size reference and bounds with e*^2 and ||x~*||^2, Gaussian 30d.

The sizes go from q - 1 up to j = 10000, far beyond m - 1. For N(0, I_p) rows the Gram matrix of a
coalition of size j is Wishart(j, I_p), so it is drawn directly.
Writes results/large_j.csv (about 30 seconds).
"""
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wishart

from dshap.bounds import bound_terms
from dshap.config import (BATCH_SIZE, EXTREMA_DRAWS, LARGE_J_EXTREMA_SEED, LARGE_J_REFERENCE_SEED, M,
                          METHODS, REFERENCE_DRAWS, RESULTS_DIR, SEEDS)
from dshap.data import load_valuation_data
from dshap.reference import proposition1_term
from dshap.spectrum import smallest_q, theoretical_envelope

J_MAX = 10_000


def coalition_sizes(q, m):
    """60 sizes on a geometric grid from q - 1 to J_MAX, rounded, plus m - 1."""
    sizes = np.unique(np.round(np.geomspace(q - 1, J_MAX, 60)).astype(int))
    return np.union1d(sizes, [m - 1])


def wishart_grams(rng, j, p, count=BATCH_SIZE):
    return wishart.rvs(df=j, scale=np.eye(p), size=count, random_state=rng)


def per_size_reference(data, sizes, rng):
    """nu_j, the Proposition 1 term averaged over coalitions of size j: shape (sizes, candidates)."""
    nu = []
    for j in sizes:
        terms = [proposition1_term(np.linalg.inv(wishart_grams(rng, j, data.p)), data.X, data.e2)
                 for _ in range(REFERENCE_DRAWS // BATCH_SIZE)]
        nu.append(np.concatenate(terms).mean(axis=0))
    return np.array(nu)


def wishart_envelope(sizes, p, rng):
    """Empirical envelope: extreme eigenvalues of the inverse of EXTREMA_DRAWS Wishart matrices per size."""
    L, U = [], []
    for j in sizes:
        ev = np.linalg.eigvalsh(wishart_grams(rng, j, p, EXTREMA_DRAWS))
        L.append(1 / ev[:, -1].max())
        U.append(1 / ev[:, 0].min())
    return np.array(L), np.array(U)


def spearman(scores, target):
    """Spearman correlation of each row of `scores` with `target`."""
    ranks = rankdata(scores, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    other = rankdata(target) - rankdata(target).mean()
    return ranks @ other / np.sqrt(np.sum(ranks**2, axis=1) * np.sum(other**2))


def correlations(data, sizes, nu, L, U):
    """Correlation, at each size, of nu_j and the per-size bounds with e2 and r."""
    scores = {'reference': nu}
    for method in METHODS:
        lower, upper = bound_terms(method, data.r, data.e2, L, U)
        scores[f'{method}_lower'], scores[f'{method}_upper'] = lower.T, upper.T
    return pd.concat([pd.DataFrame({'j': sizes, 'target': target, 'score': name, 'rho': spearman(s, t)})
                      for target, t in (('e2', data.e2), ('r', data.r))
                      for name, s in scores.items()])


def main():
    frames = []
    for seed in SEEDS:
        start = time.perf_counter()
        data = load_valuation_data('gaussian30', seed)
        sizes = coalition_sizes(smallest_q(data.p, M), M)
        nu = per_size_reference(data, sizes, np.random.default_rng(LARGE_J_REFERENCE_SEED + seed))
        envelopes = {
            'theoretical': theoretical_envelope(sizes, data.p, M),
            'empirical': wishart_envelope(sizes, data.p, np.random.default_rng(LARGE_J_EXTREMA_SEED + seed)),
        }
        for spectrum, (L, U) in envelopes.items():
            frames.append(correlations(data, sizes, nu, L, U).assign(spectrum=spectrum, seed=seed))
        print(f'gaussian30 seed {seed}: {time.perf_counter() - start:.1f} s', flush=True)
    table = pd.concat(frames)[['spectrum', 'seed', 'j', 'target', 'score', 'rho']]
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / 'large_j.csv', index=False)
    print(f'{len(table)} rows written to {RESULTS_DIR / "large_j.csv"}')


if __name__ == '__main__':
    main()
