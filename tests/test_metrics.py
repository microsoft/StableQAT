import math
import unittest

import numpy as np

from lm_eval.api import metrics


class AggregationTests(unittest.TestCase):
    def test_empty_observations(self):
        for fn in (metrics.mean, metrics.pop_stddev, metrics.perplexity):
            with self.subTest(metric=fn.__name__):
                self.assertTrue(math.isnan(fn([])))

    def test_sample_statistics_require_two_observations(self):
        for fn in (metrics.sample_stddev, metrics.mean_stderr):
            for values in ([], [4]):
                with self.subTest(metric=fn.__name__, values=values):
                    self.assertTrue(math.isnan(fn(values)))

    def test_defined_statistics(self):
        self.assertEqual(metrics.mean([4]), 4)
        self.assertEqual(metrics.pop_stddev([4]), 0)
        values = np.array([1.0, 3.0])
        self.assertEqual(metrics.mean(values), 2)
        self.assertAlmostEqual(metrics.sample_stddev(values), math.sqrt(2))
        self.assertAlmostEqual(metrics.mean_stderr(values), 1)

    def test_undefined_weighted_metrics(self):
        for fn in (
            metrics.weighted_mean,
            metrics.bits_per_byte,
            metrics.weighted_perplexity,
        ):
            for items in ([], [(-1, 0)], [(1, 1), (2, -1)]):
                with self.subTest(metric=fn.__name__, items=items):
                    self.assertTrue(math.isnan(fn(iter(items))))

    def test_weighted_metrics_use_total_weight(self):
        items = [(-1, 0), (-5, 3)]
        self.assertEqual(metrics.weighted_mean(iter(items)), -2)
        self.assertAlmostEqual(metrics.bits_per_byte(items), 2 / math.log(2))
        self.assertAlmostEqual(metrics.weighted_perplexity(items), math.exp(2))
