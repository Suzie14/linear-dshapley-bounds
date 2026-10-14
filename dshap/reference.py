"""Monte Carlo reference nu: the Proposition 1 term of Kwon et al. averaged over random coalitions."""
import numpy as np

from .config import BATCH_SIZE, REFERENCE_DRAWS

SINGULAR = 1e-12  # coalitions with lambda_min <= SINGULAR * lambda_max are redrawn


def proposition1_term(inverse, X, e2):
    """v (2 + u - e2) / (1 + u)^2 for every coalition and candidate, with u = x^T A x, v = ||A x||^2."""
    a = inverse @ X.T
    u = np.einsum('rpn,np->rn', a, X)
    v = np.sum(a * a, axis=1)
    return v * (2 + u - e2) / (1 + u)**2


def kwon_reference(data, sizes, m, rng, draws=REFERENCE_DRAWS, batch_size=BATCH_SIZE):
    """nu = (1/m) sum_j E[term] over coalitions of size j, and its Monte Carlo standard error."""
    n = len(data.X)
    mean, variance = np.zeros(n), np.zeros(n)
    for j in sizes:
        total, squares, done = np.zeros(n), np.zeros(n), 0
        while done < draws:
            Z = data.draw_coalitions(rng, min(batch_size, draws - done), j)
            ev, vec = np.linalg.eigh(Z.swapaxes(1, 2) @ Z)
            keep = ev[:, 0] > SINGULAR * ev[:, -1]
            ev, vec = ev[keep], vec[keep]
            term = proposition1_term((vec / ev[:, None, :]) @ vec.swapaxes(1, 2), data.X, data.e2)
            total += term.sum(axis=0)
            squares += np.sum(term * term, axis=0)
            done += len(ev)
        term_mean = total / draws
        mean += term_mean / m
        variance += np.maximum((squares - draws * term_mean**2) / (draws - 1), 0) / (draws * m**2)
    return mean, np.sqrt(variance)
