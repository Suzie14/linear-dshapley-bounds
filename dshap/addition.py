"""Point addition: refit a model on a random base set plus the first k candidates of a ranking."""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def refit_score(data, X, y):
    """Test -MSE of least squares (regression), or test accuracy of a logistic regression."""
    if data.task == 'regression':
        beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        assert rank == X.shape[1]
        return -np.mean((data.test_y - data.test_X @ beta)**2)
    if np.all(y == y[0]):
        predicted = np.full(len(data.test_y), y[0])
    else:
        with warnings.catch_warnings():
            # scikit-learn 1.8 warns that C is ignored, although C = inf is how it asks for no penalty.
            warnings.filterwarnings('ignore', 'Setting penalty=None', UserWarning)
            model = LogisticRegression(C=np.inf, fit_intercept=False, max_iter=3000).fit(X, y)
        assert model.n_iter_.max() < 3000
        predicted = model.predict_proba(data.test_X)[:, 1] > 0.5
    return np.mean(predicted == data.test_y)


def addition_curves(data, rankings, rng, base_size=100, repeats=8, max_added=100, step=10):
    """Test score after adding the k best, the k worst or k random candidates to a base set.

    `rankings` maps a name to one score per candidate (largest = best). Each repeat draws a new base
    set, then a random order of the candidates.
    """
    orders = {name: np.argsort(-score, kind='stable') for name, score in rankings.items()}
    rows = []
    for repeat in range(repeats):
        base_X, base_y = data.draw_base(rng, base_size)
        curves = [(name, direction, order if direction == 'best' else order[::-1])
                  for name, order in orders.items() for direction in ('best', 'worst')]
        curves.append(('random', 'random', rng.permutation(len(data.candidate_y))))
        done = {}  # rankings often share their first candidates
        for name, direction, order in curves:
            for k in range(0, max_added + 1, step):
                added = np.sort(order[:k])
                key = tuple(added)
                if key not in done:
                    X = np.vstack((base_X, data.candidate_X[added]))
                    y = np.r_[base_y, data.candidate_y[added]]
                    done[key] = refit_score(data, X, y)
                rows.append({'repeat': repeat, 'ranking': name, 'direction': direction, 'k': k,
                             'test_score': done[key]})
    return pd.DataFrame(rows)
