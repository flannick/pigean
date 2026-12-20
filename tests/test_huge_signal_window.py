import unittest

import numpy as np

from pigean.state import PigeanState


class HugeSignalWindowTest(unittest.TestCase):
    def window(self, positions, p):
        p = np.asarray(p)
        return PigeanState()._build_huge_signal_region_mask(
            var_pos=np.asarray(positions),
            var_p=p,
            var_logp=-np.log10(p),
            var_freq=None,
            lead_index=np.argmin(p),
            signal_window_size=250_000,
            signal_min_sep=100_000,
            max_signal_p=1e-5,
            max_clump_ld=0.5,
            signal_max_logp_ratio=None,
        )

    def test_mirrored_extension_uses_near_edge_and_includes_last_hit(self):
        # Two nearby significant SNPs beyond the right edge, then a gap.
        pos = np.array([750000, 1000000, 1250000, 1250500, 1310000, 1460000])
        p = np.array([1e-8, 1e-50, 1e-20, 1e-12, 1e-9, 1e-8])
        expected = [True, True, True, True, True, False]
        np.testing.assert_array_equal(self.window(pos, p), expected)
        reflected = 2_000_000 - pos[::-1]
        np.testing.assert_array_equal(self.window(reflected, p[::-1]), expected[::-1])

    def test_extension_can_reach_both_ends_of_input(self):
        pos = [700000, 750000, 1000000, 1250000, 1300000]
        p = [1e-8, 1e-10, 1e-20, 1e-10, 1e-8]
        np.testing.assert_array_equal(self.window(pos, p), [True] * 5)

    def test_gap_at_minimum_separation_stops_expansion(self):
        pos = [650000, 750000, 1000000, 1250000, 1350000]
        p = [1e-8, 1e-10, 1e-20, 1e-10, 1e-8]
        np.testing.assert_array_equal(self.window(pos, p), [False, True, True, True, False])

    def test_first_gap_uses_qualifying_support_inside_fixed_window(self):
        # The weak edge stays in the core but cannot bridge a 100 kb gap.
        for distance, accepted in [(99999, True), (100000, False), (110000, False)]:
            pos = np.array([1000000, 1150000, 1180000, 1250000, 1180000 + distance])
            p = [1e-60, 1e-19, 1e-16, 1e-5, 1e-9]
            expected = [True, True, True, True, accepted]
            with self.subTest(distance=distance):
                np.testing.assert_array_equal(self.window(pos, p), expected)
                mirrored = 2000000 - pos[::-1]
                np.testing.assert_array_equal(self.window(mirrored, p[::-1]), expected[::-1])

    def test_first_gap_does_not_bypass_rebound_check_at_weak_edge(self):
        pos = [1000000, 1150000, 1200000, 1250000, 1260000]
        p = [1e-60, 1e-7, 1e-40, 0.1, 1e-20]
        np.testing.assert_array_equal(self.window(pos, p), [True, True, True, True, False])

    def test_core_without_qualifying_support_stays_intact(self):
        pos = [740000, 750000, 1000000, 1250000, 1260000]
        p = [0.1, 0.1, 1e-5, 0.1, 0.1]
        np.testing.assert_array_equal(self.window(pos, p), [False, True, True, True, False])

    def test_weak_variants_do_not_bridge_a_gap(self):
        # On each side a weak variant lies between the last accepted SNP
        # and a stronger association beyond the separation threshold.
        pos = [590000, 650000, 700000, 750000, 1000000, 1250000, 1300000, 1350000, 1410000]
        p = [1e-9, .01, 1e-8, 1e-10, 1e-20, 1e-10, 1e-8, .01, 1e-9]
        expected = [False, False, True, True, True, True, True, False, False]
        np.testing.assert_array_equal(self.window(pos, p), expected)

    def test_renewed_rise_in_association_stops_expansion(self):
        pos = [740000, 820000, 900000, 1000000, 1100000, 1180000, 1260000]
        p = [1e-55, 1e-8, 1e-8, 1e-100, 1e-8, 1e-8, 1e-55]
        expected = [False, True, True, True, True, True, False]
        np.testing.assert_array_equal(self.window(pos, p), expected)
