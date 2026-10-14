"""KRZ, C-KRZ and JUDO bounds on the Proposition 1 term of Kwon et al.

For a candidate with r = ||x~*||^2 and e2 = e*^2, and a coalition whose inverse Gram matrix A has its
eigenvalues in [L, U], the term is v (2 + u - e2) / (1 + u)^2 with u = x~*^T A x~* in [rL, rU] and
v = ||A x~*||^2 in [rL^2, rU^2]. Each function returns (lower, upper) for one size; arrays broadcast.
C-KRZ and JUDO are valid bounds, and JUDO lies inside C-KRZ. KRZ is not valid in general.
"""
import numpy as np


def krz(r, e2, L, U):
    """Bounds published by Kwon, Rivas and Zou (2021).

    The residual part e2 v / (1 + u)^2 is evaluated at the same end of the spectrum as the first part,
    which is not its extremum, so the bounds can fail when e2 is large.
    """
    lower = r * L**2 * ((2 + r * L) / (1 + r * U)**2 - e2 / (1 + r * L)**2)
    upper = r * U**2 * ((2 + r * U) / (1 + r * L)**2 - e2 / (1 + r * U)**2)
    return lower, upper


def ckrz(r, e2, L, U):
    """KRZ with the residual part bounded at its own extrema, which makes it a valid bound."""
    lower = r * L**2 * (2 + r * L) / (1 + r * U)**2 - e2 * r * U**2 / (1 + r * L)**2
    upper = r * U**2 * (2 + r * U) / (1 + r * L)**2 - e2 * r * L**2 / (1 + r * U)**2
    return lower, upper


def judo(r, e2, L, U):
    """Bounds over the joint range of (u, v).

    Given the spectrum, u^2 / r <= v <= (L + U) u - rLU for u in [rL, rU], and the term is linear
    in v. The upper bound is reached at a corner (rL, rL^2) or (rU, rU^2); the lower bound may also be
    reached on the chord v = (L + U) u - rLU, at its stationary point.
    """
    u_lo, u_hi = r * L, r * U
    a, b, c = L + U, r * L * U, 2 - e2
    g_lo = r * L**2 * (u_lo + c) / (1 + u_lo)**2
    g_hi = r * U**2 * (u_hi + c) / (1 + u_hi)**2
    # On the chord, d/du [(a u - b)(u + c) / (1 + u)^2] has the sign of slope * u + intercept.
    slope, intercept = a * e2 + b, a * c + b * (2 * c - 1)
    u = np.divide(-intercept, slope, out=np.zeros_like(intercept), where=slope > 0)
    u = np.clip(u, u_lo, u_hi)
    chord = np.maximum(a * u - b, 0) * (u + c) / (1 + u)**2
    return np.minimum(np.minimum(g_lo, g_hi), chord), np.maximum(g_lo, g_hi)


FORMULAS = {'krz': krz, 'ckrz': ckrz, 'judo': judo}


def bound_terms(method, r, e2, L, U):
    """Per-size lower and upper bounds, each of shape (candidates, sizes)."""
    L, U = np.asarray(L)[None, :], np.asarray(U)[None, :]
    return FORMULAS[method](r[:, None], e2[:, None], L, U)


def bounds(method, r, e2, L, U, m):
    """Bounds on nu: per-size bounds summed over the sizes with weight 1/m."""
    lower, upper = bound_terms(method, r, e2, L, U)
    return lower.sum(axis=1) / m, upper.sum(axis=1) / m
