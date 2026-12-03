"""Statistical and alignment checks for the seed-block bootstrap."""
import numpy as np
import pandas as pd
import unittest

from make_figures import (SERIES, bootstrap_median_summary, case_widths,
                          cluster_median_distribution)


def toy_scores():
    rows = []
    for seed, block in enumerate(([0., 100., 101.], [1., 2., 3.])):
        for candidate, width in enumerate(block):
            for spectrum in ('theoretical', 'empirical'):
                row = dict(case='gaussian30', seed=seed, candidate=candidate, spectrum=spectrum)
                for method, factor in (('krz', 1), ('ckrz', 2), ('judo', 3)):
                    row[f'{method}_lower'] = 0.
                    row[f'{method}_upper'] = factor * width + 1
                rows.append(row)
    return pd.DataFrame(rows)


class TestBoundWidthsBootstrap(unittest.TestCase):
    def test_complete_two_seed_bootstrap_keeps_blocks_and_pools_candidates(self):
        # All four equally likely two-seed draws. The mixed draw's pooled median
        # is 2.5, whereas the median of seed medians would be 51.
        widths = np.array([[0., 100., 101.], [1., 2., 3.]])[..., None]
        draws = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        actual = cluster_median_distribution(widths, draws, batch_size=3)[:, 0]
        np.testing.assert_array_equal(actual, [100., 2.5, 2.5, 2.])


    def test_paired_draws_preserve_affine_relationships(self):
        widths = case_widths(toy_scores(), 'gaussian30')
        draws = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        actual = cluster_median_distribution(widths, draws, batch_size=2)
        for index, (method, _) in enumerate(SERIES):
            factor = {'krz': 1, 'ckrz': 2, 'judo': 3}[method]
            np.testing.assert_allclose(actual[:, index], factor * np.array([100., 2.5, 2.5, 2.]) + 1)


    def test_summary_is_reproducible_and_invariant_to_input_row_order(self):
        scores = toy_scores()
        first = bootstrap_median_summary(scores, n_resamples=200, seed=7)
        second = bootstrap_median_summary(scores.sample(frac=1, random_state=11), n_resamples=200, seed=7)
        pd.testing.assert_frame_equal(first, second)
        # At 95%, the two-seed percentile interval spans the unmixed block medians.
        krz = first[(first.method == 'krz') & (first.spectrum == 'empirical')].iloc[0]
        np.testing.assert_allclose([krz['median'], krz.ci_low, krz.ci_high], [3.5, 3., 101.])


    def test_missing_candidate_is_rejected_instead_of_silently_breaking_pairing(self):
        scores = toy_scores()
        scores = scores[~((scores.seed == 1) & (scores.candidate == 2)
                          & (scores.spectrum == 'empirical'))]
        with self.assertRaisesRegex(ValueError, 'missing|matching'):
            case_widths(scores, 'gaussian30')


    def test_negative_widths_are_retained(self):
        widths = np.array([[-10., -2., 3.], [1., 2., 8.]])[..., None]
        actual = cluster_median_distribution(widths, np.array([[0, 0], [0, 1], [1, 1]]))
        np.testing.assert_array_equal(actual[:, 0], [-2., 1.5, 2.])


if __name__ == '__main__':
    unittest.main()
