from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csc_matrix

from pigean.experimental_loco import DEFAULT_CAP, chromosome, fold_scope, sampling_arguments
from pigean.gibbs_defaults import _apply_export_qc_schedule


class ExperimentalLocoTest(unittest.TestCase):
    def test_normalizes_sex_chromosomes(self):
        self.assertEqual([chromosome(x) for x in ("chr6", "chrX", 23, 24)], ["6", "X", "X", "Y"])

    def test_scope_withholds_both_linked_candidate_routes(self):
        state = SimpleNamespace(
            genes=["local", "native_link", "regression_link", "unrelated"],
            gene_to_chrom={"local": "X", "native_link": "2", "regression_link": "3", "unrelated": "4"},
            huge_signals=[(23, 100, 1e-8, False), ("2", 100, 1e-6, False)],
            huge_signal_bfs=csc_matrix([[0, 0], [1, 0], [0, 0], [0, 1]]),
            huge_signal_bfs_for_regression=csc_matrix([[0, 0], [0, 0], [1, 0], [0, 0]]),
        )
        original = state.huge_signal_bfs.copy()
        cols, held = fold_scope(state, "X")
        self.assertEqual(cols, [0])
        np.testing.assert_array_equal(held, [True, True, True, False])
        self.assertEqual((original != state.huge_signal_bfs).nnz, 0)

    def test_cap_is_explicit_overlay_that_leaves_native_default(self):
        args = sampling_arguments(DEFAULT_CAP, ["--min-gwas-inverse-variance-ratio", "0.5"])
        self.assertEqual(args[:2], ["--min-gwas-inverse-variance-ratio", "0.5"])
        self.assertIn("--no-update-huge-scores", args)
        self.assertEqual(args[-4:], ["--gibbs-schedule", "export-qc", "--max-num-post-burn-in", "40000"])
        native = SimpleNamespace()
        experimental = SimpleNamespace(max_num_post_burn_in=DEFAULT_CAP)
        _apply_export_qc_schedule(native, set(), self.fail)
        _apply_export_qc_schedule(experimental, {"max_num_post_burn_in"}, self.fail)
        self.assertEqual(native.max_num_post_burn_in, 6000)
        self.assertEqual(experimental.max_num_post_burn_in, 40000)
        self.assertEqual(experimental.min_num_post_burn_in, 1000)

    def test_rejects_output_and_schedule_overrides(self):
        for flag in ("--gene-stats-out=x", "--warnings-file=x", "--gibbs-schedule=legacy"):
            with self.assertRaises(ValueError):
                sampling_arguments(DEFAULT_CAP, [flag])
