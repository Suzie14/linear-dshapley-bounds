"""Sanity checks of smallest_q and of the validity of the C-KRZ and JUDO bounds."""
import numpy as np
import pytest

from dshap.bounds import bound_terms
from dshap.reference import proposition1_term
from dshap.spectrum import smallest_q


def below(a, b):
    """a <= b up to rounding errors."""
    return np.all(a <= b + 1e-10 * (np.abs(a) + np.abs(b)))


@pytest.mark.parametrize('p, q', [(30, 67), (9, 31), (16, 44), (3, 18)])
def test_smallest_q(p, q):
    assert smallest_q(p, 200) == q


def test_judo_is_inside_ckrz():
    rng = np.random.default_rng(0)
    r, e2 = 10**rng.uniform(-2, 3, 300), 10**rng.uniform(-3, 2, 300)
    e2[:10] = 0
    L = 10**rng.uniform(-4, 1, 300)
    U = L * 10**rng.uniform(0, 5, 300)
    U[:10] = L[:10]
    ckrz_lower, ckrz_upper = bound_terms('ckrz', r, e2, L, U)
    judo_lower, judo_upper = bound_terms('judo', r, e2, L, U)
    assert below(ckrz_lower, judo_lower)
    assert below(judo_lower, judo_upper)
    assert below(judo_upper, ckrz_upper)


@pytest.mark.parametrize('method', ['ckrz', 'judo'])
def test_bounds_bracket_the_term(method):
    """For A with eigenvalues in [L, U], the bounds of one size bracket v (2 + u - e2) / (1 + u)^2."""
    rng = np.random.default_rng(1)
    p, L, U = 4, 0.05, 3.0
    Q = np.linalg.qr(rng.normal(size=(5000, p, p)))[0]
    ev = rng.uniform(L, U, size=(5000, p))
    A = (Q * ev[:, None, :]) @ Q.swapaxes(1, 2)
    X = rng.normal(size=(100, p)) * 10**rng.uniform(-1, 1.5, size=(100, 1))
    e2 = 10**rng.uniform(-2, 2, 100)
    term = proposition1_term(A, X, e2)
    lower, upper = bound_terms(method, np.sum(X * X, axis=1), e2, [L], [U])
    assert below(lower[:, 0], term.min(axis=0))
    assert below(term.max(axis=0), upper[:, 0])
