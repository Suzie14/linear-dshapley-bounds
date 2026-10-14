"""Envelopes [L_j, U_j] meant to contain the eigenvalues of the inverse Gram matrix of a size-j coalition.

Neither is a guarantee here: the theoretical envelope takes Vershynin's constants C = c = 1, and the
empirical one is an extremum over a finite sample of coalitions.
"""
import numpy as np

from .config import EXTREMA_DRAWS


def deviation(sizes, p, m):
    """Vershynin's deviation delta_j with C = c = 1, at nominal failure probability 2 / (j sqrt(m))."""
    j = np.asarray(sizes, dtype=float)
    eps = 2 / (j * np.sqrt(m))
    return (np.sqrt(p) + np.sqrt(np.log(2 / eps))) / np.sqrt(j)


def smallest_q(p, m):
    """Smallest q such that delta_j < 1 for every size j = q - 1, ..., m - 1."""
    j = np.arange(1, m)
    too_small = j[deviation(j, p, m) >= 1]
    if m - 1 in too_small:
        raise ValueError(f'delta_j >= 1 at j = m - 1 for p = {p}, m = {m}')
    first = too_small.max() + 1 if too_small.size else 1  # first size, q - 1
    return int(first) + 1


def theoretical_envelope(sizes, p, m):
    """L_j = 1 / (j (1 + delta_j)^2) and U_j = 1 / (j (1 - delta_j)^2)."""
    j = np.asarray(sizes, dtype=float)
    delta = deviation(j, p, m)
    assert np.all(delta < 1)
    return 1 / (j * (1 + delta)**2), 1 / (j * (1 - delta)**2)


def empirical_envelope(data, sizes, rng, draws=EXTREMA_DRAWS):
    """Extreme eigenvalues of the inverse Gram matrix over `draws` random coalitions of each size."""
    L, U = [], []
    for j in sizes:
        Z = data.draw_coalitions(rng, draws, j)
        ev = np.linalg.eigvalsh(Z.swapaxes(1, 2) @ Z)
        assert ev.min() > 0
        L.append(1 / ev[:, -1].max())
        U.append(1 / ev[:, 0].min())
    return np.array(L), np.array(U)
