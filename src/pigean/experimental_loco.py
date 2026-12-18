"""Opt-in leave-one-chromosome-out annotation fitting for single-trait GWAS."""

import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import random
import runpy
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from unittest.mock import patch

import numpy as np


DEFAULT_CAP = 40_000
CHROMOSOMES = [*map(str, range(1, 23)), "X", "Y"]
OUTPUTS = ("gene-stats", "gene-set-stats", "params")
QC_FIELDS = ("status", "retained", "gene_q90", "set_q90", "gene_measured",
             "gene_target", "set_measured", "set_target", "passed", "confirmed")


def chromosome(value):
    value = str(value).upper().removeprefix("CHR")
    return {"23": "X", "24": "Y"}.get(value, value)


def duplicate_genes(genes, values, locations):
    scores = dict(zip(genes, values, strict=True))
    winners, dropped = {}, set()
    with open(locations) as handle:
        for line in handle:
            _, chrom, start, end, _, gene = line.split()
            if gene not in scores:
                continue
            coord = chrom, int(start), int(end)
            old = winners.get(coord)
            if old is not None and scores[old] >= scores[gene]:
                dropped.add(gene)
            else:
                if old is not None:
                    dropped.add(old)
                dropped.discard(gene)
                winners[coord] = gene
    return dropped


def fold_scope(state, chrom):
    cols = [i for i, signal in enumerate(state.huge_signals) if chromosome(signal[0]) == chrom]
    locations = np.asarray([chromosome(state.gene_to_chrom[g]) for g in state.genes])
    held = locations == chrom
    # Remove cross-chromosome candidate symbols before screening annotations or fitting.
    for mat in (state.huge_signal_bfs, state.huge_signal_bfs_for_regression):
        links = mat[:, cols].tocsc()
        held[links.indices[links.data != 0]] = True
    return cols, held


def project(state, prior):
    direct, uncorrected, absent, _ = state._distill_huge_signal_bfs(
        state.huge_signal_bfs, state.huge_signal_posteriors, state.huge_signal_sum_gene_cond_probabilities,
        state.huge_signal_mean_gene_pos, state.huge_signal_max_closest_gene_prob, state.huge_cap_region_posterior,
        state.huge_scale_region_posterior, state.huge_phantom_region_posterior, state.huge_allow_evidence_of_absence,
        state.gene_covariates, state.gene_covariates_mask, state.gene_covariates_mat_inv,
        state.gene_covariate_names, state.gene_covariate_intercept_index, state.genes,
        rel_prior_log_bf=prior)
    if absent or not np.isfinite(direct).all():
        raise ValueError("Incomplete GWAS score projection")
    return direct, uncorrected


def tsv(path, fields, rows):
    with path.open("x", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def snapshot(out):
    with (out / "frozen_gwas.pickle").open("rb") as stream:
        return pickle.load(stream)  # Only the snapshot produced by this invocation.


def check_state(state, options, y_not_loaded):
    if (y_not_loaded or state.X_orig is not None or options.update_huge_scores
            or options.gene_cor_file or options.gwas_freq_col):
        raise ValueError("Expected frozen single-trait GWAS, before annotation loading, with no external LD")


def worker(out, role, args):
    from . import main_support, pipeline

    if role == "prepare":
        def prepare(services, state, options, mode_state, sigma2_cond, y_not_loaded):
            check_state(state, options, y_not_loaded)
            known = {chromosome(state.gene_to_chrom[g]) for g in state.genes}
            if len(set(state.genes)) != len(state.genes) or known != set(CHROMOSOMES):
                raise ValueError(f"Expected unique genes on chromosomes 1-22, X, Y; got {sorted(known)}")
            if {chromosome(s[0]) for s in state.huge_signals} - known:
                raise ValueError("Peak chromosome is outside the reference gene chromosomes")
            with (out / "frozen_gwas.pickle").open("xb") as stream:
                pickle.dump((state, np.random.get_state(), random.getstate(), options.gene_loc_file), stream)
            tsv(out / "gwas_peaks.tsv", ("chrom", "position", "p_value", "supplied"), state.huge_signals)
            raise SystemExit(0)

        pipeline.run_main_non_huge_pipeline = prepare
    else:
        original = pipeline.run_main_non_huge_pipeline
        load_x = main_support.run_main_adaptive_read_x
        check = {}
        dest = out / f"chr{role}"

        def restore(state, options, mode_state):
            saved, np_rng, rng, _ = snapshot(out)
            state.__dict__.clear()
            state.__dict__.update(saved.__dict__)
            np.random.set_state(np_rng)
            random.setstate(rng)
            return False

        def assert_training(state, before=False):
            expected = check["genes"] if before else check["genes"] - check["duplicates"]
            if set(state.genes) != expected or len(state.genes) != len(expected):
                raise ValueError("Unexpected training membership after chromosome holdout")
            np.testing.assert_allclose(state.Y, [check["direct"][g] for g in state.genes], atol=1e-8, rtol=0)

        def audited_x(state, *args, **kwargs):
            assert_training(state, before=True)
            result = load_x(state, *args, **kwargs)
            assert_training(state)
            return result

        def audited_stage(fn):
            def run(services, state, *args, **kwargs):
                assert_training(state)
                return fn(services, state, *args, **kwargs)
            return run

        def fit(services, state, options, mode_state, sigma2_cond, y_not_loaded):
            check_state(state, options, y_not_loaded)
            genes = np.asarray(state.genes)
            values = state.Y.copy()
            cols, held = fold_scope(state, role)
            if not held.any():
                raise ValueError(f"No genes to withhold for chromosome {role}")
            check.update(genes=set(genes[~held]), direct=dict(zip(genes, values, strict=True)),
                         duplicates=duplicate_genes(genes[~held], values[~held], options.gene_loc_file))
            state._subset_genes(~held)
            if set(state.genes_missing or ()) != set(genes[held]):
                raise ValueError("Native missing-gene partition does not match holdout")
            if any(mat[:, cols].nnz for mat in (state.huge_signal_bfs, state.huge_signal_bfs_for_regression)):
                raise ValueError("A held-out peak still has a training gene candidate")
            original(services, state, options, mode_state, sigma2_cond, y_not_loaded)
            assert_training(state)
            training = dict(zip(state.genes, state.priors, strict=True))
            missing = dict(zip(state.genes_missing or [], state.priors_missing, strict=True))
            if training.keys() & missing.keys() or not set(genes[held]) <= missing.keys():
                raise ValueError("Held-out genes were not projected exactly once")
            predictions = training | missing
            prior = np.array([predictions[g] for g in genes])
            if not np.isfinite(prior).all():
                raise ValueError("Nonfinite annotation prior")
            np.save(dest / "annotation_prior.npy", prior, allow_pickle=False)
            state.write_gene_statistics(options.gene_stats_out, output_detail="full", gene_stats_output_scope="universe")
            state.write_gene_set_statistics(options.gene_set_stats_out, output_detail="full")
            state.write_params(options.params_out)
            raise SystemExit(0)

        main_support.load_main_y_inputs = restore
        main_support.run_main_adaptive_read_x = audited_x
        for name in ("beta_tilde", "beta", "priors", "gibbs"):
            attr = f"run_main_{name}_stage"
            setattr(pipeline, attr, audited_stage(getattr(pipeline, attr)))
        pipeline.run_main_non_huge_pipeline = fit

    sys.argv = [sys.argv[0], "gibbs", *args]
    runpy.run_module("pigean", run_name="__main__", alter_sys=True)


def fold_qc(path):
    with path.open(newline="") as handle:
        params = {row[0]: row[2] for row in csv.reader(handle, delimiter="\t")
                  if len(row) == 3 and row[1] == "1"}
    return {key: params[f"gibbs_export_qc_{key}"] for key in QC_FIELDS}


def stitched_projection(state, predictions):
    from pegs_shared.gibbs_features import ACTIVE
    from . import huge_prior

    genes = list(state.genes)
    chromosomes = np.asarray([chromosome(state.gene_to_chrom[g]) for g in genes])
    prior = np.array([predictions[c][i] for i, c in enumerate(chromosomes)])
    native = huge_prior.signal_prior_weights
    peak_chrom = np.asarray([chromosome(s[0]) for s in state.huge_signals])
    calls = 0

    def by_chromosome(pattern, p):
        nonlocal calls
        calls += 1
        stitched = native(pattern, p).tocsc()
        if pattern.shape[0] != len(peak_chrom):
            raise ValueError("Projection peak order or dimensions changed")
        for c, scores in predictions.items():
            columns = np.flatnonzero(peak_chrom == c)
            if not columns.size:
                continue
            log_odds = np.append(scores, 0) if state.huge_phantom_region_posterior else scores
            log_odds = log_odds + state.background_log_bf
            odds = np.exp(log_odds)
            prob = odds / (1 + odds)
            prob[prob == 1], prob[prob == 0] = 1 - 1e-4, 1e-4
            if not np.isfinite(prob).all():
                raise ValueError("Nonfinite candidate probabilities")
            selected = native(pattern[columns], prob).tocsc()
            for j, pos in enumerate(columns):
                dst = slice(*stitched.indptr[pos:pos+2])
                src = slice(*selected.indptr[j:j+2])
                np.testing.assert_array_equal(stitched.indices[dst], selected.indices[src])
                if selected.data[src].size:
                    np.testing.assert_allclose(selected.data[src].sum(), 1)
                stitched.data[dst] = selected.data[src]
        return stitched

    if not np.isfinite(prior).all():
        raise ValueError("Nonfinite stitched prior")
    token = ACTIVE.set(ACTIVE.get() | {"huge-prior-softmax"})
    try:
        np.testing.assert_allclose(project(state, np.zeros(len(genes)))[0], state.Y, atol=2e-9)
        with patch.object(huge_prior, "signal_prior_weights", by_chromosome):
            direct, uncorrected = project(state, prior)
        if calls != 1:
            raise ValueError(f"Expected one stitched GWAS projection, got {calls}")
    finally:
        ACTIVE.reset(token)
    return chromosomes, prior, direct, uncorrected


def sampling_arguments(cap, args):
    reserved = {"--gibbs-schedule", "--max-num-post-burn-in", "--no-update-huge-scores",
                "--hold-out-chrom", "--warnings-file", "--pigean-rerun-bundle-in", "--pigean-rerun-bundle-out"}
    flags = [arg.split("=", 1)[0] for arg in args if arg.startswith("--")]
    conflict = [flag for flag in flags if flag in reserved or flag.endswith("-out")]
    if conflict:
        raise ValueError(f"Experimental runner manages output and scheduling flags: {', '.join(conflict)}")
    return [*args, "--no-update-huge-scores", "--gibbs-schedule", "export-qc",
            "--max-num-post-burn-in", str(cap)]


def main():
    if len(sys.argv) > 3 and sys.argv[1] == "_worker":
        worker(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--retained-cap", type=int, default=DEFAULT_CAP)
    parser.add_argument("--check", action="store_true", help="Print effective configuration without fitting")
    parser.add_argument("--smoke-chromosome", choices=CHROMOSOMES, help="Fit one fold; do not stitch scores")
    if "--" not in sys.argv:
        if "--help" in sys.argv or "-h" in sys.argv:
            parser.print_help()
            return
        parser.error("Pass PIGEAN input flags after --")
    separator = sys.argv.index("--")
    opt = parser.parse_args(sys.argv[1:separator])
    if opt.jobs < 1 or opt.retained_cap < 1000:
        parser.error("Use at least one worker and a retained cap of at least 1000")
    try:
        args = sampling_arguments(opt.retained_cap, sys.argv[separator+1:])
    except ValueError as exc:
        parser.error(str(exc))
    command = [sys.executable, "-m", "pigean", "gibbs", *args, "--print-effective-config"]
    config = json.loads(subprocess.check_output(command, text=True))
    options = config["options"]
    if (not options.get("gwas_in") or not options.get("gene_loc_file") or options.get("gene_cor_file")
            or options.get("gwas_freq_col") or options.get("hold_out_chrom") or options["update_huge_scores"]
            or options.get("huge_statistics_in") or options.get("add_all_genes")):
        parser.error("Use full GWAS input and gene locations, no GWAS-frequency/LD or preprocessed caches")
    if opt.check:
        print(json.dumps(config, indent=2))
        return
    out = opt.out.resolve()
    out.mkdir(parents=True)  # Fail if it exists; never mix folds from different invocations.
    (out / "effective_config.json").write_text(json.dumps(config, indent=2) + "\n")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")

    def start(role):
        dest = out / ("prepare" if role == "prepare" else f"chr{role}")
        dest.mkdir()
        output_args = [value for kind in OUTPUTS for value in (f"--{kind}-out", str(dest / f"{kind}.tsv"))]
        cmd = [sys.executable, "-m", "pigean.experimental_loco", "_worker", str(out), role, *args, *output_args]
        (dest / "command.txt").write_text(shlex.join(cmd) + "\n")
        with (dest / "run.log").open("x") as log:
            print(f"Starting {role}", flush=True)
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"Finished {role}", flush=True)

    start("prepare")
    chroms = [opt.smoke_chromosome] if opt.smoke_chromosome else CHROMOSOMES
    with ThreadPoolExecutor(max_workers=opt.jobs) as pool:
        list(pool.map(start, chroms))
    diagnostics = {chrom: fold_qc(out / f"chr{chrom}/params.tsv") for chrom in chroms}
    tsv(out / "fold_qc.tsv", ("chromosome", *QC_FIELDS),
        ((chrom, *row.values()) for chrom, row in diagnostics.items()))
    if opt.smoke_chromosome:
        return
    state, _, _, location_file = snapshot(out)
    priors = {c: np.load(out / f"chr{c}/annotation_prior.npy", allow_pickle=False) for c in chroms}
    locations, prior, direct, uncorrected = stitched_projection(state, priors)
    excluded = duplicate_genes(state.genes, state.Y, location_file)
    tsv(out / "holdout_gene_scores.tsv",
        ("gene", "chromosome", "excluded_duplicate", "initial_direct", "annotation_prior",
         "reweighted_direct", "reweighted_direct_uncorrected", "combined", "reference_fold_qc"),
        ((g, c, g in excluded, y, p, d, u, p + d, diagnostics[c]["status"])
         for g, c, y, p, d, u in zip(state.genes, locations, state.Y, prior, direct, uncorrected, strict=True)))
    flagged = [c for c, qc in diagnostics.items() if qc["confirmed"] != "True"]
    (out / "review_status.json").write_text(json.dumps(
        {"experimental": True, "unconfirmed_folds": flagged, "stitched_gene_set_ranking": False}, indent=2) + "\n")
    if flagged:
        print(f"Review scores before use: unconfirmed folds {', '.join(flagged)}", file=sys.stderr)


if __name__ == "__main__":
    main()
