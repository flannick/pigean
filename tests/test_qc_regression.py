"""Invariance and compatibility checks for gene-set QC moment regression."""
from types import SimpleNamespace

import numpy as np
import pytest

from pegs_shared.regression import correct_beta_tildes


def fit(x, z, fixed=False):
    params = {}
    state = SimpleNamespace(
        huge_sparse_mode=fixed, gene_covariate_names=["a", "intercept", "b"],
        gene_covariate_intercept_index=1,
        total_qc_metric_betas_defaults=[.12, .15],
        total_qc_metric2_betas_defaults=[.02, .05],
        total_qc_metric_intercept_defaults=1.,
        total_qc_metric2_intercept_defaults=1.2,
        _record_params=lambda values, **kw: params.update(values),
    )

    def select_all(metrics, outcomes, *args, **kwargs):
        assert not fixed
        shape = len(outcomes), metrics.shape[1]
        return np.ones(shape), None, None, np.zeros(shape), None

    result = correct_beta_tildes(
        state, z, np.ones_like(z), None, x, None,
        compute_beta_tildes_fn=select_all, add_missing=False, add_ignored=False,
    )
    return state, result[2], params


@pytest.mark.parametrize("chains", [1, 3])
def test_qc_moments_preserve_full_design_masked_response(chains):
    rng = np.random.default_rng(751)
    x = rng.normal(size=(200, 2))
    z = rng.normal(size=(chains, len(x)))
    z[0, 3] = -50
    x[10, 0] = 100
    state, _, _ = fit(x, z)
    design = np.column_stack((x, np.ones(len(x))))
    # Both excluded rows still contribute to the native design cross-product.
    z = np.abs(z)
    z[:, [3, 10]] = 0
    for y, prefix in [(z, "total_qc_metric"), (z**2, "total_qc_metric2")]:
        ref = np.linalg.solve(design.T @ design, design.T @ y.T).mean(axis=1)
        np.testing.assert_allclose(getattr(state, prefix + "_betas"), ref[:-1], atol=1e-12)
        np.testing.assert_allclose(getattr(state, prefix + "_intercept"), ref[-1], atol=1e-12)


def test_redundant_huge_adjustment_matches_reduced_design_in_any_order():
    rng = np.random.default_rng(485)
    x = rng.normal(size=(250, 2))
    z = rng.normal(size=250)
    expanded = np.column_stack((x, x[:, 0] - 2 * x[:, 1]))
    _, expected, _ = fit(x, z)
    for order in (np.arange(len(z)), rng.permutation(len(z))):
        state, actual, params = fit(expanded[order], z[order])
        np.testing.assert_allclose(actual, expected[order], atol=1e-12, rtol=1e-12)
        assert len(params) == 6
        assert params["gene_set_qc_huge_adjustment_mean_beta"] == state.total_qc_metric_betas[2]
        assert params["gene_set_qc_a_second_moment_beta"] == state.total_qc_metric2_betas[0]


def test_sparse_mode_keeps_precomputed_slopes():
    x = np.arange(40).reshape(20, 2) / 40
    state, _, params = fit(x, np.linspace(.1, 1., len(x)), fixed=True)
    assert params["gene_set_qc_b_mean_beta"] == .15
    assert state.total_qc_metric2_betas == [.02, .05]
