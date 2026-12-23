"""Distance correlation should resolve old gene symbols without renaming inputs."""
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pigean.state import PigeanState
from pigean.y_inputs_core import read_gene_map


def run(tmp_path, rows, mapping=None):
    s = PigeanState(background_prior=.05, batch_size=10)
    s.genes = ["OTHER", "NEW", "NEAR"]
    s.gene_to_ind = {g: i for i, g in enumerate(s.genes)}
    s.Y = np.array([1., 2., 3.])
    s.Y_for_regression = s.Y + 1
    s.huge_signal_bfs = sparse.csc_matrix(s.Y[:, None])
    s.huge_signal_bfs_for_regression = sparse.csc_matrix((s.Y + 1)[:, None])
    if mapping is not None:
        f = tmp_path / "genes.map"
        f.write_text(mapping)
        read_gene_map(s, f, bail_fn=None)
    f = tmp_path / "genes.loc"
    f.write_text("".join(f"0 {c} {i} {i+1} + {g}\n" for g, c, i in rows))
    matrix = s._read_correlations(gene_loc_file=f, compute_correlation_distance_function=False)
    assert dict(zip(s.genes, s.Y)) == {"OTHER": 1, "NEW": 2, "NEAR": 3}
    np.testing.assert_array_equal(s.Y_for_regression, s.Y + 1)
    np.testing.assert_array_equal(s.huge_signal_bfs.toarray().ravel(), s.Y)
    np.testing.assert_array_equal(s.huge_signal_bfs_for_regression.toarray().ravel(), s.Y + 1)
    return s, matrix


def test_alias_matches_renamed_input(tmp_path):
    literal = [("NEW", 6, 102), ("NEAR", 6, 105), ("OTHER", 7, 105)]
    old = [("OLD", 6, 102)] + literal[1:]
    ref, original = run(tmp_path, literal)
    assert original[1, 0] > .5
    for seq in [old, old[::-1], old + [old[0]], literal + [("OLD", 1, 9)], [("OLD", 1, 9)] + literal]:
        s, result = run(tmp_path, seq, "OLD NEW\nOLD NEW\n")
        assert s.genes == ref.genes and s.gene_locations == ref.gene_locations
        np.testing.assert_array_equal(result, original)


def test_no_fallback_for_unresolved_or_ambiguous_alias(tmp_path):
    rows = [("OLD", 6, 102), ("NEAR", 6, 105), ("OTHER", 7, 105)]
    for extra, mapping in [
        ([], None), ([], "OLD UNKNOWN\n"), ([], "OLD OTHER\nOLD NEW\n"),
        ([("OLD", 7, 102)], "OLD NEW\n"), ([("ALT", 6, 113)], "OLD NEW\nALT NEW\n"),
        ([("ALT", 6, 105)], "ALT NEW\n"),
    ]:
        s, _ = run(tmp_path, rows + extra, mapping)
        assert "NEW" not in s.gene_locations
    s, _ = run(tmp_path, rows[:2] + [("ALT", 6, 102)], "OLD NEW\nALT OTHER\n")
    assert set(s.gene_locations) == {"NEAR"}
