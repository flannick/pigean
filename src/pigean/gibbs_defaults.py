"""Select a CLI sampling schedule without changing the native controller."""

from .gibbs_export_qc import START

# Native inclusive burn boundary: updates 1--250 discarded, 251--1250 retained.
RETAINED_SCHEDULE = {
    "min_num_burn_in": 251,
    "max_num_burn_in": 251,
    "min_num_post_burn_in": 1000,
    "max_num_post_burn_in": 1000,
    "max_num_iter": 1251,
    "total_num_iter_gibbs": 1251,
    "gibbs_reruns": 1,
    "max_num_restarts": 0,
    "disable_stall_detection": True,
}

# Explicit controller customization opts out of automatic schedule selection.
# Precision thresholds can still be set independently; the retained schedule's
# minimum sample count prevents them from shortening its qualified budget.
CONTROLLER_OVERRIDES = set(RETAINED_SCHEDULE) | {
    "burn_in_stall_window", "stall_window", "stall_recent_window",
    "stall_min_burn_in", "stall_min_post_burn_in",
}


def _apply_export_qc_schedule(options, mode, explicit, bail):
    if mode != "gibbs" or options.gwas_in is None or options.multi_y_in is not None:
        bail("Option --gibbs-schedule export-qc requires a single-trait --gwas-in Gibbs run")
    if "output_detail" not in explicit:
        options.output_detail = "full"
    if (options.gibbs_summary_mode != "raw_common_mask" or options.gene_stats_output_scope != "universe"
            or options.output_detail != "full" or options.max_no_write_gene_combined is not None
            or options.max_no_write_gene_set_beta is not None
            or options.max_no_write_gene_set_beta_uncorrected is not None
            or options.pigean_rerun_bundle_in is not None or options.pigean_rerun_bundle_out is not None):
        bail("Option --gibbs-schedule export-qc requires unfiltered full exports, universe gene scope, "
             "raw_common_mask summaries, and no rerun bundle")
    if options.num_chains < 2 or options.experimental_hyper_mutation:
        bail("Option --gibbs-schedule export-qc requires at least two chains and no experimental hyper mutation")
    cap = options.max_num_post_burn_in if "max_num_post_burn_in" in explicit else 6000
    if cap is None or cap < START:
        bail(f"Option --gibbs-schedule export-qc requires a retained cap of at least {START}")
    overrides = {**RETAINED_SCHEDULE, "min_num_post_burn_in": START, "max_num_post_burn_in": cap,
                 "max_num_iter": cap + 251, "total_num_iter_gibbs": cap + 251}
    conflicts = [name for name in sorted(explicit & CONTROLLER_OVERRIDES)
                 if name not in overrides or getattr(options, name) != overrides[name]]
    if conflicts:
        bail("Option --gibbs-schedule export-qc conflicts with explicit controller settings: "
             + ", ".join("--" + name.replace("_", "-") for name in conflicts))
    for name, value in overrides.items():
        setattr(options, name, value)
    options.gibbs_schedule_resolved = "export-qc"


def apply_sampling_schedule(options, mode, explicit, bail):
    requested = options.gibbs_schedule
    if requested == "export-qc":
        _apply_export_qc_schedule(options, mode, explicit, bail)
        return
    genetic_gibbs = mode == "gibbs" and (
        options.gwas_in is not None or options.huge_statistics_in is not None
    )
    use_retained = requested == "retained" or (
        requested == "auto" and genetic_gibbs and not explicit & CONTROLLER_OVERRIDES
    )
    if requested == "retained" and mode != "gibbs":
        bail("Option --gibbs-schedule retained requires gibbs mode")
    if use_retained:
        conflicts = [name for name in sorted(explicit & CONTROLLER_OVERRIDES)
                     if name not in RETAINED_SCHEDULE or
                     getattr(options, name) != RETAINED_SCHEDULE[name]]
        if conflicts:
            bail("Option --gibbs-schedule retained conflicts with explicit controller settings: "
                 + ", ".join("--" + name.replace("_", "-") for name in conflicts)
                 + "; use --gibbs-schedule legacy for a custom budget")
        for name, value in RETAINED_SCHEDULE.items():
            setattr(options, name, value)
    options.gibbs_schedule_resolved = "retained" if use_retained else "legacy"
