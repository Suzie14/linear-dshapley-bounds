"""Reference nu and the KRZ, C-KRZ and JUDO bounds of every candidate, for both spectra, with their
computation times.

BLAS is restricted to one thread and data loading is not timed. The times are load-sensitive, so run on
an otherwise idle machine. Writes results/scores.csv and results/timings.csv for D1–D6.
"""
import os

# Must be set before numpy is imported.
for variable in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import platform
import time

import numpy as np
import pandas as pd

from dshap.bounds import bounds
from dshap.config import DIMENSION, ENGLISH_CASES, EXTREMA_SEED, M, METHODS, REFERENCE_SEED, RESULTS_DIR, SEEDS
from dshap.data import load_valuation_data
from dshap.reference import kwon_reference
from dshap.spectrum import empirical_envelope, smallest_q, theoretical_envelope


def timed(f, calls=1, repeats=1, warmup=0):
    """Result of f, and the median over `repeats` of the mean time of `calls` consecutive calls."""
    for _ in range(warmup):
        f()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(calls):
            result = f()
        times.append((time.perf_counter() - start) / calls)
    return result, float(np.median(times))


def scores(case, seed, sizes):
    """One row per spectrum and candidate, and the seconds taken by each step."""
    data = load_valuation_data(case, seed)
    assert data.p == DIMENSION[case]
    r, e2, p = data.r, data.e2, data.p  # evaluated once, outside the timed calls
    kwon_reference(data, sizes[:1], M, np.random.default_rng(0), draws=2)  # warm-up
    (nu, se), seconds = timed(lambda: kwon_reference(data, sizes, M, np.random.default_rng(REFERENCE_SEED + seed)))
    seconds = {'reference': seconds}
    envelopes = {}
    envelopes['theoretical'], seconds['theoretical_envelope'] = timed(
        lambda: theoretical_envelope(sizes, p, M), calls=100, repeats=5)
    envelopes['empirical'], seconds['empirical_envelope'] = timed(
        lambda: empirical_envelope(data, sizes, np.random.default_rng(EXTREMA_SEED + seed)), repeats=3)
    frames = []
    for spectrum, (L, U) in envelopes.items():
        frame = pd.DataFrame({'case': case, 'seed': seed, 'spectrum': spectrum,
                              'candidate': np.arange(len(nu)), 'e2': e2, 'r': r,
                              'reference': nu, 'reference_se': se})
        for method in METHODS:
            (lower, upper), seconds[f'{spectrum}_{method}'] = timed(
                lambda: bounds(method, r, e2, L, U, M), calls=100, repeats=5, warmup=5)
            frame[f'{method}_lower'], frame[f'{method}_upper'] = lower, upper
        frames.append(frame)
    return pd.concat(frames), seconds


def main():
    blas = np.show_config(mode='dicts')['Build Dependencies']['blas']['name']
    print(f'{platform.platform()}, {platform.processor()}, Python {platform.python_version()}, '
          f'numpy {np.__version__} ({blas})')
    frames, timings = [], []
    for case in ENGLISH_CASES:
        q = smallest_q(DIMENSION[case], M)
        for seed in SEEDS:
            frame, seconds = scores(case, seed, np.arange(q - 1, M))
            frames.append(frame)
            timings += [{'case': case, 'seed': seed, 'step': step, 'seconds': s} for step, s in seconds.items()]
            print(f'{case} seed {seed}: q={q}, reference {seconds["reference"]:.2f} s, '
                  f'empirical envelope {seconds["empirical_envelope"]:.3f} s', flush=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    for name, table in (('scores', pd.concat(frames, ignore_index=True)), ('timings', pd.DataFrame(timings))):
        table.to_csv(RESULTS_DIR / f'{name}.csv', index=False)
        print(f'{len(table)} rows written to {RESULTS_DIR / name}.csv')


if __name__ == '__main__':
    main()
