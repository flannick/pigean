import csv
import gzip
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pegs_shared.output_tables import _gene_set_mcse_fields
from pigean.state import PigeanState


@pytest.fixture
def state():
    state = PigeanState()
    state._set_X(sparse.eye(3, format="csc"), ["a", "b", "c"], ["neg", "zero", "pos"],
                 skip_V=True, skip_N=True)
    state.scale_factors = np.array([0.125, 0.5, 0.25])
    state.betas = np.array([-0.5, 0, 0.25])
    state.betas_mcse = np.array([0.125, 0.01, 0.1])
    state.betas_r_hat = np.array([1.01, 1.02, 1.03])
    state.betas_uncorrected = np.array([0.25, 0.2, 0.5])
    state.betas_uncorrected_mcse = np.array([0.125, np.nan, 0.05])
    state.betas_uncorrected_r_hat = np.ones(3)
    return state


def read_rows(state, tmp_path, **options):
    path = tmp_path / "gene_sets.tsv.gz"
    state.write_gene_set_statistics(str(path), **options)
    with gzip.open(path, "rt") as fh:
        header, *rows = csv.reader(fh, delimiter="\t")
    assert len(set(header)) == len(header)
    assert all(len(row) == len(header) for row in rows)
    return [dict(zip(header, row)) for row in rows]


@pytest.mark.parametrize("detail", ["main", "full"])
def test_export_preserves_membership_and_flags_coefficients_separately(state, tmp_path, detail):
    state.gene_sets_missing = ["missing"]
    state.X_orig_missing_gene_sets = sparse.csc_matrix([[1], [0], [1]])
    state.scale_factors_missing = np.array([0.3])
    state.gene_sets_ignored = ["ignored"]
    state.col_sums_ignored = [2]
    state.scale_factors_ignored = [0.4]
    rows = read_rows(state, tmp_path, output_detail=detail)
    assert [r["Gene_Set"] for r in rows] == ["pos", "zero", "neg", "missing", "ignored"]
    pos, zero, neg, *filtered = rows
    assert pos["filter_reason"] == neg["filter_reason"] == "kept"
    assert pos["beta"] == "1" and neg["beta"] == "-4"
    assert pos["beta_uncorrected"] == "2"
    assert [pos["beta_rel_mcse"], neg["beta_rel_mcse"]] == ["0.4", "0.25"]
    assert [pos["beta_rel_mcse_flag"], neg["beta_rel_mcse_flag"]] == ["1", "0"]
    assert [pos["beta_uncorrected_rel_mcse"], neg["beta_uncorrected_rel_mcse"]] == ["0.1", "0.5"]
    assert [pos["beta_uncorrected_rel_mcse_flag"], neg["beta_uncorrected_rel_mcse_flag"]] == ["0", "1"]
    for row in [zero, *filtered]:
        assert all(row[key] == "NA" for key in row if "rel_mcse" in key)
    if detail == "full":
        assert pos["beta_mcse"] == "0.4" and neg["beta_mcse"] == "1"
        assert pos["beta_uncorrected_mcse"] == "0.2"
        assert zero["beta_mcse"] == "0.02" and zero["beta_uncorrected_mcse"] == "NA"
        assert pos["beta_internal"] == "0.25" and pos["beta_r_hat"] == "1.03"
    else:
        assert "beta_mcse" not in pos and "beta_internal" not in pos


def test_warning_uses_unrounded_ratio_and_no_denominator_floor():
    assert _gene_set_mcse_fields(-1, np.nextafter(0.25, 1), 0.3)[2] == "1"
    assert _gene_set_mcse_fields(1, np.nextafter(0.25, 0), 0.3)[2] == "0"
    assert _gene_set_mcse_fields(1e-8, 5e-9, 0.5)[1:] == ("0.5", "1")
    assert _gene_set_mcse_fields(1, 0, 1)[2] == "0"
    assert _gene_set_mcse_fields(0, 0, 1)[1:] == ("NA", "NA")
    for bad_mcse in (None, -1, np.nan, np.inf):
        assert _gene_set_mcse_fields(1, bad_mcse, 1) == ("NA",) * 3


def test_optional_diagnostics(state, tmp_path):
    row = read_rows(state, tmp_path, basic=True)[0]
    assert "beta_rel_mcse" in row and "beta_uncorrected_rel_mcse" not in row
    state.betas_mcse = state.betas_uncorrected_mcse = None
    state.betas_r_hat = state.betas_uncorrected_r_hat = None
    assert not any("mcse" in k for k in read_rows(state, tmp_path)[0])
