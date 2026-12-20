from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


class HugeRealGwasRegressionTest(unittest.TestCase):
    GENE_VALUE_COLS = [
        "huge_score_gwas",
        "huge_score_gwas_uncorrected",
        "log_bf",
    ]
    PARAM_VALUE_KEYS = [
        "gwas_allelic_var_k",
        "gwas_prior_odds",
        "window_fun_slope",
        "window_fun_intercept",
    ]

    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[1]
        cls.gwas_file = cls.repo_root / "tests" / "data" / "t2d_smoke" / "T2D.p_lt_1e-6.chrom_pos.sumstats.tsv.gz"
        cls.gene_loc_file = cls.repo_root / "tests" / "data" / "model_small" / "NCBI37.3.plink.gene.loc"
        if not cls.gwas_file.exists():
            raise unittest.SkipTest(f"Missing GWAS fixture: {cls.gwas_file}")
        if not cls.gene_loc_file.exists():
            raise unittest.SkipTest(f"Missing HuGE gene-loc fixture: {cls.gene_loc_file}")

        cls._tmpdir_ctx = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls._tmpdir_ctx.name)
        cls.runtime_ratio_limit = float(os.environ.get("PIGEAN_RUNTIME_RATIO_LIMIT", "1.1"))

        cls.new_prefix = cls.tmpdir / "new_real_gwas"
        cls.legacy_prefix = cls.tmpdir / "legacy_real_gwas"
        cls.legacy_runtime_sec = cls._run_huge(entrypoint="legacy/priors.py", out_prefix=cls.legacy_prefix)
        cls.new_runtime_sec = cls._run_huge(entrypoint="module:pigean", out_prefix=cls.new_prefix)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_tmpdir_ctx"):
            cls._tmpdir_ctx.cleanup()

    @classmethod
    def _common_gwas_args(cls) -> list[str]:
        return [
            "--gwas-in",
            str(cls.gwas_file),
            "--gwas-chrom-col",
            "CHROM",
            "--gwas-pos-col",
            "POS",
            "--gwas-p-col",
            "P",
            "--gwas-n-col",
            "N",
            "--gene-loc-file-huge",
            str(cls.gene_loc_file),
            "--no-correct-huge",
        ]

    @classmethod
    def _run_huge(cls, entrypoint: str, out_prefix: Path) -> float:
        cmd = cls._build_entrypoint_cmd(entrypoint) + [
            "huge",
            "--deterministic",
            "--hide-opts",
            *cls._common_gwas_args(),
            "--gene-stats-out",
            str(out_prefix.with_suffix(".gene_stats.out")),
            "--params-out",
            str(out_prefix.with_suffix(".params.out")),
        ]
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = "0"
        src_root = str(cls.repo_root / "src")
        env["PYTHONPATH"] = src_root if not env.get("PYTHONPATH") else src_root + os.pathsep + env["PYTHONPATH"]
        start = time.perf_counter()
        proc = subprocess.run(cmd, cwd=cls.repo_root, env=env, capture_output=True, text=True, check=False)
        elapsed = time.perf_counter() - start
        if proc.returncode != 0:
            raise RuntimeError(
                f"Command failed ({entrypoint}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return elapsed

    @staticmethod
    def _build_entrypoint_cmd(entrypoint: str) -> list[str]:
        if entrypoint.startswith("module:"):
            return [sys.executable, "-m", entrypoint.split(":", 1)[1]]
        return [sys.executable, entrypoint]

    @staticmethod
    def _load_gene_stats(path: Path, value_cols: list[str]) -> dict[str, tuple[float, ...]]:
        out: dict[str, tuple[float, ...]] = {}
        with path.open() as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                key = row["Gene"]
                if key in out:
                    raise AssertionError(f"Duplicate key {key} in {path}")
                out[key] = tuple(float(row[col]) for col in value_cols)
        return out

    @staticmethod
    def _load_params(path: Path) -> dict[str, float]:
        out: dict[str, float] = {}
        with path.open() as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                try:
                    out[row["Parameter"]] = float(row["Value"])
                except ValueError:
                    continue
        return out

    def _assert_metric_maps_equal(
        self,
        got: dict[str, tuple[float, ...]],
        expected: dict[str, tuple[float, ...]],
        atol: float = 0.0,
    ) -> None:
        self.assertEqual(set(got.keys()), set(expected.keys()))
        max_abs_diff = 0.0
        for key in got:
            a = got[key]
            b = expected[key]
            self.assertEqual(len(a), len(b))
            for i in range(len(a)):
                d = abs(a[i] - b[i])
                if d > max_abs_diff:
                    max_abs_diff = d
        self.assertLessEqual(max_abs_diff, atol, msg=f"max_abs_diff={max_abs_diff}")

    def _assert_param_subset_equal(self, a: dict[str, float], b: dict[str, float], keys: list[str], atol: float = 0.0) -> None:
        for key in keys:
            self.assertIn(key, a, msg=f"Missing parameter in first file: {key}")
            self.assertIn(key, b, msg=f"Missing parameter in second file: {key}")
            self.assertLessEqual(abs(a[key] - b[key]), atol, msg=f"{key} differs: {a[key]} vs {b[key]}")

    def test_real_gwas_huge_matches_symmetric_reference(self) -> None:
        # Keep the archived program and the legacy timing baseline intact.
        # Apply only the intentional boundary differences in a temporary
        # copy so the legacy downstream calculations remain unchanged.
        source = (self.repo_root / "legacy/priors.py").read_text()
        # Anchor the change on the rightward scan, regardless of indentation.
        start = "region_ind = region_inds[-1] + 1"
        self.assertEqual(source.count(start), 1)
        left, right = source.split(start)
        anchor = "last_significant_snp = region_inds[0]"
        self.assertEqual(right.count(anchor), 1)
        source = left + start + right.replace(anchor, "last_significant_snp = region_inds[-1]")
        for before, after in (
            ("while region_ind > 0 and np.abs(var_pos", "while region_ind >= 0 and np.abs(var_pos"),
            ("region_vars[region_inds[-1]:region_ind] = True",
             "region_vars[region_inds[-1]:region_ind+1] = True"),
        ):
            self.assertEqual(source.count(before), 1, before)
            source = source.replace(before, after)
        # Independent first-gap reference: trim an entire extension after the
        # legacy scan if no qualifying pair connects it to the fixed core.
        marker = "#if we have MAF, approximate LD by MAF"
        self.assertEqual(source.count(marker), 1)
        indent = source[:source.index(marker)].rsplit("\n", 1)[-1]
        trim = """core_hits = region_inds[var_p[region_inds] < max_signal_p]
for side in (-1, 1):
    edge = region_inds[0] if side < 0 else region_inds[-1]
    outside = (var_pos - var_pos[edge]) * side > 0
    hits = np.flatnonzero(outside & region_vars & (var_p < max_signal_p))
    if hits.size and (not core_hits.size or
            min(side * var_pos[hits]) - max(side * var_pos[core_hits]) >= signal_min_sep):
        region_vars[outside] = False
"""
        source = source.replace(marker, trim.replace("\n", "\n" + indent) + marker)
        reference = self.tmpdir / "symmetric_reference.py"
        reference.write_text(source)
        reference_prefix = self.tmpdir / "symmetric_real_gwas"
        self._run_huge(entrypoint=str(reference), out_prefix=reference_prefix)
        new_gene = self._load_gene_stats(self.new_prefix.with_suffix(".gene_stats.out"), self.GENE_VALUE_COLS)
        expected = self._load_gene_stats(reference_prefix.with_suffix(".gene_stats.out"), self.GENE_VALUE_COLS)
        original = self._load_gene_stats(self.legacy_prefix.with_suffix(".gene_stats.out"), self.GENE_VALUE_COLS)
        self.assertGreaterEqual(len(new_gene), 10000, "Unexpectedly small real-GWAS output; check fixture wiring")
        self.assertEqual(original.keys(), expected.keys())
        self.assertTrue(any(original[k] != expected[k] for k in original))
        self._assert_metric_maps_equal(new_gene, expected, atol=0.0)

        new_params = self._load_params(self.new_prefix.with_suffix(".params.out"))
        expected_params = self._load_params(reference_prefix.with_suffix(".params.out"))
        self._assert_param_subset_equal(new_params, expected_params, self.PARAM_VALUE_KEYS, atol=0.0)

    def test_runtime_not_slower_than_legacy(self) -> None:
        max_allowed = self.legacy_runtime_sec * self.runtime_ratio_limit
        self.assertLessEqual(
            self.new_runtime_sec,
            max_allowed,
            msg=(
                f"Real-GWAS HuGE runtime slower than legacy: new={self.new_runtime_sec:.4f}s "
                f"legacy={self.legacy_runtime_sec:.4f}s limit={self.runtime_ratio_limit:.3f}x"
            ),
        )


if __name__ == "__main__":
    unittest.main()
