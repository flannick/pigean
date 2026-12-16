import os
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pigean.gibbs_export_qc import ExportQCStop, _panel_q90


ROOT = Path(__file__).resolve().parents[1]


def cli_config(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    return subprocess.run([sys.executable, "-m", "pigean", *args, "--print-effective-config"],
                          cwd=ROOT, env=env, capture_output=True, text=True)


def effective(*args):
    process = cli_config(*args)
    assert process.returncode == 0, process.stderr + process.stdout
    return json.loads(process.stdout)["options"]


@pytest.mark.parametrize("schedule_args", [[], ["--gibbs-schedule", "export-qc"]])
def test_export_qc_cli_budget_and_default_scope(schedule_args):
    o = effective("gibbs", "--gwas-in", "input", *schedule_args)
    assert o["gibbs_schedule_resolved"] == "export-qc"
    assert (o["min_num_burn_in"], o["max_num_burn_in"]) == (251, 251)
    assert (o["min_num_post_burn_in"], o["max_num_post_burn_in"]) == (1000, 6000)
    assert o["max_num_iter"] == o["total_num_iter_gibbs"] == 6251
    assert o["gibbs_reruns"] == 1 and o["max_num_restarts"] == 0 and o["disable_stall_detection"]
    assert o["output_detail"] == "full"
    assert o["min_n_ratio"] == o["min_gwas_inverse_variance_ratio"] == .5
    assert (o["regional_retain_p_value"], o["regional_retain_window_bp"]) == (5e-8, 250000)
    assert o["force_retain_p_value"] is None and o["force_retain_posterior"] is None


def test_export_qc_custom_cap_does_not_change_filters():
    o = effective("gibbs", "--gwas-in", "input", "--gibbs-schedule", "export-qc",
                  "--max-num-post-burn-in", "1225", "--min-gwas-inverse-variance-ratio", "0")
    assert o["max_num_post_burn_in"] == 1225
    assert o["max_num_iter"] == o["total_num_iter_gibbs"] == 1476
    assert o["min_gwas_inverse_variance_ratio"] == 0 and o["min_n_ratio"] == .5


@pytest.mark.parametrize("scope", ["all", "current"])
def test_export_qc_accepts_out_of_universe_scope_but_auto_keeps_retained(scope):
    o = effective("gibbs", "--gwas-in", "input", "--gibbs-schedule", "export-qc", "--gene-stats-output-scope", scope)
    assert (o["gibbs_schedule_resolved"], o["gene_stats_output_scope"]) == ("export-qc", scope)
    assert o["max_num_post_burn_in"] == 6000 and o["output_detail"] == "full"
    o = effective("gibbs", "--gwas-in", "input", "--gene-stats-output-scope", scope)
    assert o["gibbs_schedule_resolved"] == "retained"


@pytest.mark.parametrize("flags, message", [
    ([], "single-trait"),
    (["--gwas-in", "input", "--min-num-post-burn-in", "500"], "conflicts"),
    (["--gwas-in", "input", "--max-num-post-burn-in", "999"], "at least 1000"),
    (["--gwas-in", "input", "--gibbs-reruns", "2"], "conflicts"),
    (["--gwas-in", "input", "--num-chains", "1"], "at least two chains"),
    (["--gwas-in", "input", "--output-detail", "main"], "unfiltered full exports"),
])
def test_incompatible_options_are_rejected(flags, message):
    process = cli_config("gibbs", *flags, "--gibbs-schedule", "export-qc")
    assert process.returncode != 0
    assert message in process.stdout + process.stderr


def test_two_qualifying_checks_and_reset():
    controller = ExportQCStop(15000, 500)
    passed = ((1.25, 200), (1.25, 20))
    assert controller.decide(1000, 6000, *passed)["pass_streak"] == 1
    assert controller.decide(1250, 6000, passed[0], (1.20, 19))["pass_streak"] == 0
    assert controller.decide(1500, 6000, *passed)["status"] is None
    assert controller.decide(1750, 6000, *passed)["status"] == "passed_early"


def test_cap_classifies_both_outcomes_without_calling_them_early():
    result = ExportQCStop(15000, 500).decide(1000, 1000, (1.25, 200), (1.25, 20))
    assert result["status"] == "cap_passed" and not result["confirmed"]
    result = ExportQCStop(15000, 500).decide(1000, 1000, (1.26, 200), (1.22, 20))
    assert result["status"] == "cap_flagged" and not result["passed"]


def test_panel_selection_uses_export_scale_but_precedes_rounding():
    scores = np.array([1.001, 1.002, 0., -.1])
    rhats = np.array([1.247, 1.236, 1., 1.])
    assert _panel_q90(scores, rhats, 1, positive=True) == (1.24, 1)
    assert _panel_q90(scores, rhats, 4, positive=True)[1] == 2


def test_checkpoints_honor_floor_and_measure_an_off_grid_cap(monkeypatch):
    monkeypatch.setattr("pigean.gibbs_export_qc._export_panels",
                        lambda *args: ((1.21, 200), (1.15, 20)))
    recorded = {}
    state = SimpleNamespace(_record_param=lambda key, val, **kw: recorded.update({key: val}))
    log = []
    controller = ExportQCStop(15000, 500)
    for draws in (999, 1000, 1099, 1100):
        assert not controller.evaluate(state, {}, None, draws=draws, cap=1100,
                                          log=lambda line, level: log.append(line), info_level=0)
    assert len(log) == 2
    assert recorded["gibbs_export_qc_status"] == "cap_passed"
    assert recorded["gibbs_export_qc_retained"] == 1100
    assert recorded["gibbs_export_qc_pass_streak"] == 2
    assert not recorded["gibbs_export_qc_confirmed"]

@pytest.mark.parametrize("n_genes,n_sets,eligible_sets,missing_gene,expected_pass", [
    (12, 8, 8, False, True),
    (12, 8, 7, False, False),
    (12, 8, 8, True, False),
    (12, 500, 8, False, False),
    (0, 8, 8, False, False),
    (12, 0, 0, False, False),
])
def test_model_sized_panels(n_genes, n_sets, eligible_sets, missing_gene, expected_pass):
    controller = ExportQCStop(n_genes, n_sets)
    gene_scores = np.ones(n_genes)
    gene_rhats = np.ones(n_genes)
    if missing_gene:
        gene_rhats[0] = np.nan
    set_scores = np.zeros(n_sets)
    set_scores[:eligible_sets] = 1
    genes = _panel_q90(gene_scores, gene_rhats, controller.gene_target)
    sets = _panel_q90(set_scores, np.ones(n_sets), controller.set_target, positive=True)
    controller.decide(1000, 2000, genes, sets)
    result = controller.decide(1250, 2000, genes, sets)
    assert result["gene_target"] == n_genes
    assert result["set_target"] == min(n_sets, 20)
    assert result["confirmed"] == expected_pass
    assert (result["status"] == "passed_early") == expected_pass


def test_all_scope_appends_held_out_genes_without_changing_export_qc(tmp_path):
    data = ROOT / "tests/data"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    runs = {}
    for scope in ("universe", "all"):
        out = tmp_path / scope
        out.mkdir()
        args = ["gibbs", "--deterministic", "--seed", "12", "--hide-opts", "--hide-progress",
                "--X-in", str(data / "t2d_smoke/gene_set_list_mouse_t2d_toy.txt"),
                "--gene-map-in", str(data / "model_small/portal_gencode.gene.map"),
                "--gene-loc-file", str(data / "model_small/NCBI37.3.plink.gene.loc"),
                "--gene-loc-file-huge", str(data / "model_small/NCBI37.3.plink.gene.loc"),
                "--gwas-in", str(data / "t2d_smoke/T2D.p_lt_1e-6.chrom_pos.sumstats.tsv.gz"),
                "--gwas-chrom-col", "CHROM", "--gwas-pos-col", "POS", "--gwas-p-col", "P", "--gwas-n-col", "N",
                "--num-chains", "2", "--num-chains-betas", "2", "--hold-out-chrom", "11",
                "--gibbs-schedule", "export-qc", "--max-num-post-burn-in", "1300",
                "--gene-stats-output-scope", scope, "--gene-stats-out", str(out / "genes.tsv"),
                "--gene-set-stats-out", str(out / "annotations.tsv"), "--params-out", str(out / "params.tsv")]
        runs[scope] = (out, subprocess.Popen([sys.executable, "-m", "pigean", *args], cwd=ROOT, env=env,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
    for out, process in runs.values():
        log = process.communicate(timeout=600)[0].decode()
        assert process.returncode == 0, log[-5000:]

    def read(scope, name):
        return (runs[scope][0] / name).read_text().splitlines()

    universe, all_genes = read("universe", "genes.tsv"), read("all", "genes.tsv")
    assert all_genes[:len(universe)] == universe
    assert read("all", "annotations.tsv") == read("universe", "annotations.tsv")
    qc = {scope: [line for line in read(scope, "params.tsv") if line.startswith("gibbs_export_qc_")]
          for scope in runs}
    assert qc["all"] == qc["universe"]
    assert "gibbs_export_qc_retained\t1\t1250" in qc["all"]
    header = all_genes[0].split("\t")
    extra = [dict(zip(header, line.split("\t"), strict=True)) for line in all_genes[len(universe):]]
    held_out = [row for row in extra if row["Chrom"] == "11"]
    assert held_out and not any(line.split("\t")[header.index("Chrom")] == "11" for line in universe[1:])
    assert all(row["prior"] != "NA" and row["log_bf"] == row["combined_r_hat"] == "NA" for row in extra)
