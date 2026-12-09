"""Early stopping aligned to the gene and gene-set diagnostics in full exports."""

import json

import numpy as np


START = 1000
INTERVAL = 250
PATIENCE = 2
MAX_RHAT = 1.25
GENE_PANEL = 200
SET_PANEL = 20


def _panel_q90(scores, rhats, size, *, positive=False):
    eligible = np.isfinite(scores)
    if positive:
        eligible &= scores > 0
    indices = np.flatnonzero(eligible)
    indices = indices[np.argsort(-scores[indices], kind="stable")[:size]]
    # The export writer sorts unrounded scores, then writes R-hat with %.3g.
    values = np.asarray([float("%.3g" % rhat) for rhat in rhats[indices]])
    finite = values[np.isfinite(values)]
    return (float(np.quantile(finite, .9)) if len(finite) else None), len(finite)


def _export_panels(state, sums, moments, gene_target, set_target):
    def scores_and_rhat(key, squared, count):
        totals, counts = sums[key], sums[count]
        if totals.shape[0] < 2 or np.any(counts <= 1):
            return np.full(totals.shape[1], np.nan), np.full(totals.shape[1], np.nan)
        means = moments._mean_from_chain_means(moments._means_from_sums(totals, counts))
        rhat = moments._calculate_rhat_from_sums(totals, sums[squared], counts)[2]
        return means, rhat

    combined, gene_rhat = scores_and_rhat("sum_log_po_raws_m", "sum_log_po_raws2_m", "num_sum_Y_m")
    beta, beta_rhat = scores_and_rhat("sum_betas_m", "sum_betas2_m", "num_sum_beta_m")
    return (_panel_q90(combined - state.background_log_bf, gene_rhat, gene_target),
            _panel_q90(beta / state.scale_factors, beta_rhat, set_target, positive=True))


class ExportQCStop:
    def __init__(self, num_genes, num_gene_sets):
        self.gene_target = min(GENE_PANEL, num_genes)
        self.set_target = min(SET_PANEL, num_gene_sets)
        self.streak = 0
        self.first_passing_draw = None
        self.outcome = None

    def decide(self, draws, cap, gene, gene_set):
        values = (gene, gene_set)
        passed = all(0 < n == target and q is not None and q <= MAX_RHAT
                     for (q, n), target in zip(values, (self.gene_target, self.set_target), strict=True))
        self.streak = self.streak + 1 if passed else 0
        if self.streak == 1:
            self.first_passing_draw = draws
        elif not passed:
            self.first_passing_draw = None
        # An off-grid cap can be as little as one draw after the first pass.
        confirmed = self.streak >= PATIENCE and draws - self.first_passing_draw >= (PATIENCE - 1) * INTERVAL
        if draws == cap:
            self.outcome = "cap_passed" if passed else "cap_flagged"
        elif confirmed:
            self.outcome = "passed_early"
        return dict(retained=draws, gene_q90=gene[0], gene_measured=gene[1], gene_target=self.gene_target,
                    set_q90=gene_set[0], set_measured=gene_set[1], set_target=self.set_target, passed=passed,
                    pass_streak=self.streak, confirmed=confirmed, status=self.outcome)

    def evaluate(self, state, sums, moments, *, draws, cap, log, info_level):
        if draws < START or (draws != cap and (draws - START) % INTERVAL):
            return False
        gene, gene_set = _export_panels(state, sums, moments, self.gene_target, self.set_target)
        result = self.decide(draws, cap, gene, gene_set)
        log("Export QC checkpoint: " + json.dumps(result, allow_nan=False), info_level)
        if self.outcome is not None:
            for key, value in result.items():
                state._record_param(f"gibbs_export_qc_{key}", value, overwrite=True)
        return self.outcome == "passed_early"
