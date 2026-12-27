# SPDX-License-Identifier: GPL-3.0-only
import unittest

from gw_core.contracts import FrequencyAxis, SampleAxis

class ContractTests(unittest.TestCase):
    def test_duration(self):
        self.assertEqual(SampleAxis(8.0, 32).duration_seconds, 4.0)

    def test_reject_invalid_sampling(self):
        for rate in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                SampleAxis(rate, 32)

    def test_frequency_order(self):
        self.assertEqual(FrequencyAxis((0.0, 0.1, 0.2)).frequencies_hz[2], 0.2)
        with self.assertRaises(ValueError):
            FrequencyAxis((0.0, 0.2, 0.1))
