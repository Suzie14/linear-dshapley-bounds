"""Point addition: test score of a model refitted on a base set plus the best, worst or random candidates.

Candidates are ranked by the reference nu and by the KRZ and JUDO lower bounds of the empirical spectrum.
Reads results/scores.csv and writes results/point_addition.csv for D1–D6.
"""
import time

import numpy as np
import pandas as pd

from dshap.addition import addition_curves
from dshap.config import ADDITION_SEED, ENGLISH_CASES, RESULTS_DIR, SEEDS
from dshap.data import load_addition_data

RANKINGS = ('reference', 'krz_lower', 'judo_lower')  # columns of scores.csv


def main():
    scores = pd.read_csv(RESULTS_DIR / 'scores.csv', float_precision='round_trip')
    scores = scores[scores.spectrum == 'empirical']
    frames = []
    for case in ENGLISH_CASES:
        for seed in SEEDS:
            start = time.perf_counter()
            data = load_addition_data(case, seed)
            s = scores[(scores.case == case) & (scores.seed == seed)]
            assert np.array_equal(s.candidate, np.arange(len(data.candidate_y)))
            rankings = {name: s[name].to_numpy() for name in RANKINGS}
            frame = addition_curves(data, rankings, np.random.default_rng(ADDITION_SEED + seed))
            frame.insert(0, 'seed', seed)
            frame.insert(0, 'case', case)
            frames.append(frame)
            print(f'{case} seed {seed}: {time.perf_counter() - start:.1f} s', flush=True)
    table = pd.concat(frames, ignore_index=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / 'point_addition.csv', index=False)
    print(f'{len(table)} rows written to {RESULTS_DIR / "point_addition.csv"}')


if __name__ == '__main__':
    main()
