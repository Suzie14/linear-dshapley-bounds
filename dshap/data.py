"""Whitened valuation data and data for the point-addition experiment.

The valued model is linear without a constant column. For the classification data sets it is the IRLS
linearization of a logistic model, whose constant column is removed by centering with the IRLS weights.
"""
from dataclasses import dataclass
from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import pandas as pd
from mislabeled.datasets.moons import make_moons
from scipy.special import expit
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA_DIR, DIMENSION, IMAGE_CASES, N_CANDIDATES, REGRESSION

GAUSSIAN_SNR = 10
N_TEST = 1000  # held-out rows of Abalone and Skin; the synthetic data sets use 4000 fresh points


@dataclass
class ValuationData:
    """Candidates of one data set and seed, in whitened coordinates."""
    X: np.ndarray            # (200, p) whitened candidate rows x~*
    residual: np.ndarray     # (200,) standardized residuals e*
    pool: np.ndarray | None  # (N, p) rows coalitions are drawn from; None: fresh N(0, I_p) rows

    @property
    def p(self):
        return self.X.shape[1]

    @property
    def e2(self):
        return self.residual**2

    @property
    def r(self):
        return np.sum(self.X * self.X, axis=1)

    def draw_coalitions(self, rng, count, size):
        """(count, size, p) coalition designs, rows drawn i.i.d. (with replacement from the pool)."""
        if self.pool is None:
            return rng.normal(size=(count, size, self.p))
        return self.pool[rng.integers(len(self.pool), size=(count, size))]


@dataclass
class AdditionData:
    """Data of the point-addition experiment, in unwhitened features.

    The regression designs are centered and have no constant; the classification designs end with a
    constant column.
    """
    task: str                         # 'regression' or 'classification'
    candidate_X: np.ndarray           # (200, d) the valued points, same order as ValuationData.X
    candidate_y: np.ndarray
    test_X: np.ndarray
    test_y: np.ndarray
    base_X: np.ndarray | None = None  # pool the base sets are drawn from; None: simulated (gaussian30)
    base_y: np.ndarray | None = None
    beta: np.ndarray | None = None    # gaussian30: true coefficients used to simulate base sets

    def draw_base(self, rng, size):
        """A base training set of `size` rows."""
        if self.base_X is None:
            X = rng.normal(size=(size, len(self.beta)))
            return X, X @ self.beta + rng.normal(size=size)
        idx = rng.integers(len(self.base_X), size=size)
        return self.base_X[idx], self.base_y[idx]


def load_valuation_data(name, seed):
    """Whitened candidate rows, their standardized residuals and the coalition pool."""
    if name == 'gaussian30':
        X, eps, _ = _gaussian(seed)
        return ValuationData(X, eps, pool=None)
    if name == 'moons_rbf16':
        beta, (P, y), (P_star, y_star), _ = _moons(seed)
        whiten = _irls_whitening(P, beta)
        X, e = whiten(P_star, y_star)
        pool, _ = whiten(P, y)
        ids = _candidate_ids(len(X), seed)
        return ValuationData(X[ids], e[ids], pool)
    if name in IMAGE_CASES:
        Z, e = _image_valuation(name)
        ids = _candidate_ids(len(Z), seed)
        return ValuationData(Z[ids], e[ids], pool=Z)
    _, _, Z, e = _abalone() if name == 'abalone' else _skin()
    ids = _candidate_ids(len(Z), seed)
    return ValuationData(Z[ids], e[ids], pool=Z)


def load_addition_data(name, seed):
    """Candidates, test set and base pool of the point-addition experiment."""
    task = 'regression' if name in REGRESSION else 'classification'
    if name == 'gaussian30':
        X, eps, beta = _gaussian(seed)
        rng = np.random.default_rng(50_000 + seed)
        test_X = rng.normal(size=(4000, len(beta)))
        test_y = test_X @ beta + rng.normal(size=4000)
        return AdditionData(task, X, X @ beta + eps, test_X, test_y, beta=beta)
    if name == 'moons_rbf16':
        _, (P, y), (P_star, y_star), (P_test, y_test) = _moons(seed)
        ids = _candidate_ids(len(P_star), seed)
        return AdditionData(task, P_star[ids], y_star[ids], P_test, y_test, base_X=P, base_y=y)
    if name in IMAGE_CASES:
        (P, y), (P_test, y_test) = _image_designs(name)
        ids = _candidate_ids(len(P), seed)
        base = np.setdiff1d(np.arange(len(P)), ids)
        return AdditionData(task, P[ids], y[ids], P_test, y_test, base_X=P[base], base_y=y[base])
    P, y, _, _ = _abalone() if name == 'abalone' else _skin()
    ids, test, base = _split(len(P), seed)
    return AdditionData(task, P[ids], y[ids], P[test], y[test], base_X=P[base], base_y=y[base])


def _candidate_ids(n, seed):
    return np.random.default_rng(510_000 + seed).choice(n, N_CANDIDATES, replace=False)


def _split(n, seed):
    """Candidate, test and base row ids of a finite population (disjoint)."""
    ids = _candidate_ids(n, seed)
    rest = np.setdiff1d(np.arange(n), ids)
    test = np.random.default_rng(520_000 + seed).choice(rest, N_TEST, replace=False)
    return ids, test, np.setdiff1d(rest, test)


def _whitening(D):
    """H such that D H has identity second moment, from the eigendecomposition of D^T D / n."""
    ev, V = np.linalg.eigh(D.T @ D / len(D))
    assert ev[0] > 1e-12 * ev[-1]
    return V / np.sqrt(ev)


def _gaussian(seed):
    """x ~ N(0, I_30), eps ~ N(0, 1) and beta = sqrt(snr / 30) 1, so that y = x^T beta + eps."""
    p = DIMENSION['gaussian30']
    X = np.random.default_rng(1000 + seed).normal(size=(N_CANDIDATES, p))
    eps = np.random.default_rng(2000 + seed).normal(size=N_CANDIDATES)
    return X, eps, np.full(p, np.sqrt(GAUSSIAN_SNR / p))


@lru_cache
def _abalone():
    """Standardized design D, centered rings t, whitened rows Z = D H and standardized OLS residuals."""
    with ZipFile(DATA_DIR / 'abalone.zip') as zf, zf.open('abalone.data') as f:
        frame = pd.read_csv(f, header=None)
    # Seven measurements, then male and female indicators (infants are the baseline).
    x = np.column_stack((frame.iloc[:, 1:8].to_numpy(float), frame[0] == 'M', frame[0] == 'F'))
    y = frame[8].to_numpy(float)
    D, t = (x - x.mean(axis=0)) / x.std(axis=0), y - y.mean()
    Z = D @ _whitening(D)
    residual = t - Z @ np.linalg.lstsq(Z, t, rcond=None)[0]
    return D, t, Z, residual / np.sqrt(residual @ residual / len(t))


@lru_cache
def _skin():
    """Standardized (B, G, R, 1) design, labels (1 = skin), whitened IRLS rows and their residuals."""
    with ZipFile(DATA_DIR / 'skin.zip') as zf, zf.open('Skin_NonSkin.txt') as f:
        table = pd.read_csv(f, sep=r'\s+', header=None).to_numpy(float)
    x, y = table[:, :3], (table[:, 3] == 1).astype(int)
    P = np.column_stack(((x - x.mean(axis=0)) / x.std(axis=0), np.ones(len(x))))
    whiten = _irls_whitening(P, _logistic(P, y))
    Z, e = whiten(P, y)
    return P, y, Z, e


@lru_cache
def _image_designs(name):
    """Standardize the ResNet18 principal components on the training split and append a constant."""
    with np.load(DATA_DIR / f'{name}_resnet18_pca32.npz') as features:
        X, X_test = features['X_train'].astype(float), features['X_test'].astype(float)
        y, y_test = (features['y_train'] < 5).astype(int), (features['y_test'] < 5).astype(int)
    mean, std = X.mean(axis=0), X.std(axis=0)
    P, P_test = (np.column_stack(((rows - mean) / std, np.ones(len(rows)))) for rows in (X, X_test))
    return (P, y), (P_test, y_test)


@lru_cache
def _image_valuation(name):
    """The training split supplies the logistic fit, candidates and coalition pool."""
    (P, y), _ = _image_designs(name)
    return _irls_whitening(P, _logistic(P, y))(P, y)


@lru_cache
def _moons(seed):
    """Two moons on RBF features: the logistic fit beta, and (design, labels) of the three samples.

    All labels are the geometric ones of make_moons. beta is fitted to the 5000-point pool, apart from the
    10000-point candidate reservoir and the 4000 test points.
    """
    x, geometric = make_moons(15_000, spread=0.25, random_state=1010 + seed)
    x_test, y_test = make_moons(4000, spread=0.25, random_state=91_010 + seed)
    rbf = make_pipeline(StandardScaler(), RBFSampler(gamma=1.5, n_components=16, random_state=777))
    rbf.fit(x[:5000])
    P, P_star, P_test = (np.column_stack((rbf.transform(rows), np.ones(len(rows))))
                         for rows in (x[:5000], x[5000:], x_test))
    y, y_star = geometric[:5000], geometric[5000:]
    return _logistic(P, y), (P, y), (P_star, y_star), (P_test, y_test)


def _logistic(P, y):
    """L2-penalized logistic fit (C = 2); the constant is the last column of P and is penalized too."""
    return LogisticRegression(C=2.0, fit_intercept=False, max_iter=3000).fit(P, y).coef_.ravel()


def _irls(P, beta):
    """Linear predictor eta = P beta, probability pi and IRLS weight w = pi (1 - pi) of each row."""
    eta = P @ beta
    pi = expit(eta)
    return eta, pi, pi * (1 - pi)


def _irls_whitening(P, beta):
    """Whitening of the IRLS linearization of the logistic model at beta, fitted on the rows P.

    With z = eta + (y - pi) / w, the IRLS model is sqrt(w) z = sqrt(w) P beta + noise of unit variance.
    Centering the features at sum(w x) / sum(w) and z at sum(w eta) / sum(w) removes the constant
    column of P (the last one). The returned function maps rows (P, y) to whitened IRLS rows and
    standardized residuals.
    """
    eta, _, w = _irls(P, beta)
    x_bar, z_bar = w @ P[:, :-1] / w.sum(), w @ eta / w.sum()
    H = _whitening(np.sqrt(w)[:, None] * (P[:, :-1] - x_bar))
    slope = np.linalg.solve(H, beta[:-1])

    def whiten(P, y):
        eta, pi, w = _irls(P, beta)
        z = eta + (y - pi) / w
        Z = (np.sqrt(w)[:, None] * (P[:, :-1] - x_bar)) @ H
        return Z, np.sqrt(w) * (z - z_bar) - Z @ slope

    return whiten
