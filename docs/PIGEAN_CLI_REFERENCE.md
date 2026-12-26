# PIGEAN CLI Reference

This is the canonical human-written manual for the stable, routinely used `python -m pigean` command surface.

Use this document for practical command shapes and option semantics.
Use `docs/CLI_OPTIONS.md` for the exhaustive machine-generated parser inventory.
Use `docs/GIBBS_STOPPING.md` for the outer-Gibbs iteration budget, precision stopping, and optional stall/restart controller.
Use `README.md` for the full repository documentation map.
Use `docs/ADVANCED_SET_B.md` for retained advanced workflows such as HuGE cache I/O, precomputed stats ingestion, deprecated expert output PheWAS, PheWAS-as-Y beta sampling, and native multi-Y trait batching.
The gene-level PheWAS output stage (`--run-phewas`) is deprecated expert compatibility functionality. It regresses each phenotype's gene-level support surface against the current run's PIGEAN gene-level results, producing summaries such as `log_bf_vs_log_bf` and `combined_vs_combined`. It is not the same as native `--multi-y-in`, which treats each trait as a separate response and estimates gene-set beta outputs for the supplied gene-set matrix. Prefer native `--multi-y-in` for trait-wise PIGEAN beta workflows and EAGGL trait-linkage outputs for factor-to-trait summaries. If this legacy stage is used, the default is the matched comparison set; use `--phewas-comparison-set diagnostic` only when you explicitly want the cross-family diagnostics.
Optional downstream analyses use explicit `--run-*` booleans with separate `--*-in` / `--*-out` flags. Older hybrid flags remain compatibility aliases but are not the canonical documented surface.

Scope rules for this document:
- only stable user-facing options are included here
- every documented flag should have direct regression coverage
- niche, debug-only, or transitional flags belong in `docs/CLI_OPTIONS.md`, not here

## Entry points and modes

Primary entrypoint:

```bash
PYTHONPATH=src python -m pigean <mode> [...options]
```

Common modes:
- `gibbs`: full workflow
- `beta_tildes`: marginal gene-set effects only
- `betas`: joint gene-set effects without outer Gibbs
- `priors`: priors from precomputed or direct-support inputs
- `huge`: HuGE-only gene evidence / cache generation

Typical user workflow:

1. choose a config and input evidence sources
2. run `gibbs`, `betas`, `beta_tildes`, `priors`, or `huge`
3. inspect `gene_stats`, `gene_set_stats`, and `params`
4. optionally pass the resulting bundle or outputs into downstream EAGGL workflows

## Common command shapes

### Single-trait GWAS with mouse and MSigDB

This example uses the bundled GRCh37 files and GWAS columns `CHROM`, `POS`, `P`, `N` and `SE`. Change the column names to match your data. Omit `--gwas-se-col` if observed standard errors are unavailable. The separate inverse-variance filter requires observed uncertainty.

```bash
mkdir -p results
ref=bundles/model_large-2026.02.22/data

PYTHONPATH=src python -m pigean gibbs \
  --X-in "$ref/gene_set_list_mouse_2024.txt" \
  --X-in "$ref/gene_set_list_msigdb_nohp.txt" \
  --gene-map-in "$ref/portal_gencode.gene.map" \
  --gene-loc-file "$ref/NCBI37.3.plink.gene.loc" \
  --gene-loc-file-huge "$ref/refGene_hg19_TSS.subset.loc" \
  --exons-loc-file-huge "$ref/NCBI37.3.plink.gene.exons.loc" \
  --gwas-in path/to/trait.sumstats.tsv.gz \
  --gwas-chrom-col CHROM --gwas-pos-col POS \
  --gwas-p-col P --gwas-n-col N --gwas-se-col SE \
  --seed 1 --deterministic --num-chains 10 \
  --max-num-gene-sets 5000 --output-detail full \
  --gene-stats-out results/trait.gene_stats.out.gz \
  --gene-set-stats-out results/trait.gene_set_stats.out.gz \
  --params-out results/trait.params.out.gz
```

This command uses the default gene-set screen and adaptive stopping. For a matched LD panel, see [optional LD reference](#optional-ld-reference-experimental). Supplying a panel selects shared competition by default. With no panel the run uses native HuGE.

**Reproducing earlier runs.** The Gibbs default for `--filter-gene-set-p` is 0.01. An explicit 0.005 selects a stricter screen. Allowing more annotations can increase runtime and change which sets compete for the same evidence. The threshold controls entry into the fit. It is separate from the learned prior inclusion probability and the convergence checks. For the previous fixed-length run, specify `--gibbs-schedule retained`. Adding a rerun bundle to this example changes eligibility for automatic export-QC stopping. Check the [schedule and compatibility rules](GIBBS_SAMPLING_DEFAULTS.md).

`--params-out` is the resolved run record. It includes learned/internal quantities such as `p`, `sigma2`, Gibbs diagnostics, and other stage-specific outputs, and it also includes the resolved CLI/config state under `option_*` rows so the effective run settings can be reconstructed after the fact.

For gene-set QC regression slopes, read `gene_set_qc_<name>_mean_beta` and `gene_set_qc_<name>_second_moment_beta`. Earlier exports could reuse gene-level names and mislabel the second moment. Update parsers that used those names for gene-set QC. When predictors are linearly dependent, interpret the fitted adjustment as a whole because the individual slopes are not uniquely determined.

### GWAS column resolution and variant QC

PIGEAN infers every recognized GWAS column that was not named explicitly, even when some column flags were supplied. Explicit mappings always win. For example, specifying `--gwas-p-col pValue` does not prevent PIGEAN from discovering available beta, SE, N, frequency, chromosome, or position columns. The resolved mappings and the sample-size QC source are written to `--params-out`.

When beta and an observed SE are available, PIGEAN reconstructs Z as `beta / SE`; p is used to reconstruct Z only when that observed pair is incomplete. Reported N is kept separately for sample-size and missingness QC and is not substituted for effect uncertainty. A negative SE is invalid as an uncertainty measure: PIGEAN emits an aggregate warning and uses its absolute magnitude. This preserves a usable uncertainty value while making potentially mislabelled signed-statistic columns visible to the user.

GWAS variant QC uses the following controls.

| Flag | Meaning |
|---|---|
| `--min-n-ratio` | Exclude variants whose reported N is below this fraction of the chromosome mean. The default is `0.5`. If no N column or scalar N is available, inverse SE squared is retained as a compatibility fallback. Set to `0` to disable this gate. |
| `--min-gwas-inverse-variance-ratio` | When an observed SE is available, exclude variants whose inverse variance, `1 / SE^2`, is below this fraction of the chromosome reference. The default is `0.5`; set it to `0` to disable this gate. Reconstructed SE values are not eligible for this separate gate. |
| `--regional-retain-p-value` | Default `5e-8`. A sample-size-eligible variant that fails observed-SE QC may be recovered if its selected GWAS P and that of a nearby strict-passing anchor are both at or below this threshold. Set to `0` for strict filtering. |
| `--regional-retain-window-bp` | Maximum distance from the anchor on the same chromosome, inclusive (default `250000` bases). Recovered variants cannot seed further windows. |
| `--force-retain-posterior` | Optional minimum calibrated variant association posterior (inclusive) for retaining a GWAS candidate that fails inverse-variance QC. |
| `--force-retain-p-value` | Optional maximum selected GWAS p-value (inclusive) for the same exemption. When both thresholds are supplied, meeting either one suffices. |
| `--gwas-inverse-variance-reference` | Choose the chromosome reference. The default, `winsorized_mean`, caps inverse variances at their chromosome 90th percentile before taking the mean, so a small high-information tail cannot make the large-SE cutoff overly aggressive. Use `mean` to restore the earlier arithmetic-mean rule. |
| `--gwas-inverse-variance-reference-quantile` | Set the upper cap quantile for `winsorized_mean`. The default is `0.9`. |

The two unconditional `--force-retain-*` flags are disabled by default and take values in (0, 1]. For example, append `--force-retain-posterior 0.75 --force-retain-p-value 5e-8` to a GWAS command. The regional exemption uses only the input GWAS and requires no allele frequencies. The initial calibration pass uses ordinary QC. Exemptions apply during final GWAS signal search to candidates that pass sample-size QC. Existing input screening and subsequent region and signal selection still apply. When using previously computed HuGE inputs, regenerate the cache from GWAS data to apply these flags.

Thus reported N measures participation/missingness, while inverse variance measures the effective information in the fitted effect. Keeping the gates separate avoids treating `1 / SE^2` as though it were literal sample size. The winsorized reference is a robust location estimate: it preserves the original relative large-SE rule while reducing its sensitivity to an extreme upper information tail. It is still a relative QC rule rather than a universal information threshold, because SE also depends on allele frequency, phenotype scaling, and model type. The rule is computed from input uncertainty only; downstream genes and factors do not select its threshold.

PIGEAN logs the resolved QC sources and settings plus the input count, sample-size-eligible count, observed-SE-eligible count, inverse-variance removals, genome-wide-significant (`p <= 5e-8`) retention, final retained count, and forced credible-set positions for each chromosome and overall. It warns when N is unavailable and inverse variance must proxy sample size, when inferred/unusable SE values cause the separate inverse-variance gate to be skipped, when inverse-variance QC removes at least 25% of eligible variants, or when it retains less than 90% of genome-wide-significant variants that passed sample-size QC. These are diagnostics to review column semantics and information distributions; they do not tune the filter from downstream results.

**How HuGE groups retained variants.** Regional recovery decides which variants enter the search. HuGE then groups those variants into signals. The initial window includes variants within `--signal-window-size` bases on either side of the lead (default 250 kb). On each side, the gap to the next qualifying variant is measured from the outermost qualifying variant inside the window (P < 1e-5). Weak variants inside the window stay in the group but cannot bridge the first gap. Each extension requires a gap strictly smaller than `--signal-min-sep` (default 100 kb). A renewed rise in association strength can also stop the extension. Both scans include the last accepted variant.

Earlier versions measured the first rightward gap from the left edge and could omit endpoints. Correcting this can combine previously separate leads and change gene scores even if the retained SNPs are identical. Proximity alone cannot establish whether two signals are independent. Rebuild cached HuGE scores from the GWAS to apply the corrected search.

#### Optional LD reference (experimental)

Standard HuGE runs unchanged without a panel. With raw GWAS input, attach one indexed file for the same assembly and an appropriate population. For example, add the following arguments to inspect matches while retaining the original scores.

```bash
--ld-reference eur.ld --ld-reference-build GRCh37 --ld-mode audit --ld-qc-out leads.tsv.gz
```

The optional `--ld-reference-build` check compares your declared assembly with panel metadata. There is no liftover or ancestry inference. Precomputed HuGE statistics lack the required variant data. A maintainer can build the indexed file once from a SNP-major PLINK archive by running `python scripts/build_ld_reference.py source.zip eur.ld --population EUR --build GRCh37` in the package environment.

- **Shared** is the experimental default when supplying `--ld-reference`. For independent native leads with P ≤ 5e-8 up to 2 Mb apart, compare the weaker absolute Z with the magnitude predicted by the stronger Z and reference LD. Require a genome-wide significant prediction and agreement within two estimated standard errors including reference uncertainty. Compare directly to retained leads only. A compatible weaker lead loses its entire separate signal probability. Its genes still compete for the stronger signal's fixed total Bayes factor, with secondary weights bounded by the strongest linked r². This can change direct evidence, gene priors and gene-set rankings.
- **Combined** (`--ld-mode combined`) also tries one secondary lead within each eligible native group. Require excess above the two-sided 5e-8 Z threshold after allowing for the primary and again for nearby retained significant leads, including possible directions of effect. Skip unresolved comparisons. Partition matched members by stronger absolute dosage correlation and leave ties or unavailable members with the primary. This heuristic can miss real signals or add spurious ones when GWAS coverage or LD differs. It does not establish conditional independence.
- **Audit** (`--ld-mode audit`) reports compatible matches and maximum available r² without adjusting scores. A separate sensitivity option `--ld-merge-r2` (for example, 0.8) instead joins native groups at the chosen r² threshold subject to the native frequency bound. Use this option without `--ld-mode`. It recomputes competition on their union.

The reference check follows ordinary variant QC and skips chromosomes with supplied credible sets. Match by chromosome and position, using rs identifiers (RSID or ID) and unordered REF/ALT, A1/A2 or EA/NEA when provided. No strand rescue is attempted. Only uniquely matched complete, variable autosomal SNPs with reference minor allele count ≥20 are eligible for shared or combined decisions. Audit can report the maximum r² for ambiguous matches. An invalid GWAS frequency or an absolute minor allele frequency discrepancy over 0.10 disables that match. Missing frequency skips that comparison. The underlying GWAS row remains available to native HuGE.

The log and `--params-out` give coverage, decisions and reference provenance. The optional `--ld-qc-out` table shows the original lead and group size, match status and frequencies. In shared and combined modes `best_prior_pos` identifies the retained anchor for a discounted lead. `discount_residual` records the standardized discrepancy. See `secondary_pos`, `secondary_residual` and `split_status` for secondary decisions. Only the hard merge sensitivity option fills `merged_into_pos`.

HuGE cache build:

```bash
PYTHONPATH=src python -m pigean huge \
  --gwas-in path/to/trait.sumstats.tsv.gz \
  --gwas-chrom-col CHROM \
  --gwas-pos-col POS \
  --gwas-p-col P \
  --gwas-n-col N \
  --gene-loc-file-huge bundles/model_large-2026.02.22/data/NCBI37.3.plink.gene.exons.loc \
  --huge-statistics-out results/trait.huge_statistics.tar.gz \
  --gene-stats-out results/trait.huge_gene_stats.out \
  --params-out results/trait.huge.params.out
```

Priors from precomputed gene stats:

```bash
PYTHONPATH=src python -m pigean priors \
  --X-in bundles/model_large-2026.02.22/data/gene_set_list_mouse_2024.txt \
  --gene-map-in bundles/model_large-2026.02.22/data/portal_gencode.gene.map \
  --gene-loc-file bundles/model_large-2026.02.22/data/NCBI37.3.plink.gene.loc \
  --gene-stats-in path/to/gene_stats.tsv \
  --gene-stats-id-col GENE \
  --gene-stats-log-bf-col log_bf \
  --gene-stats-combined-col combined \
  --gene-stats-prior-col prior \
  --gene-stats-out results/trait.gene_stats.out \
  --gene-set-stats-out results/trait.gene_set_stats.out \
  --params-out results/trait.params.out
```

## Documented option groups

### Runtime and reproducibility

| Flag | Meaning |
|---|---|
| `--config` | load a config profile before applying CLI overrides |
| `--deterministic` | force deterministic seeds and deterministic runtime behavior where supported |
| `--hide-opts` | suppress option echo in normal output |
| `--seed` | explicit RNG seed |
| `--debug-level` | increase debug logging |
| `--max-gb` | set memory budget used for batching heuristics |
| `--print-effective-config` | print the fully resolved config/options and exit |

### Outer-Gibbs stopping

For compatible single-trait raw GWAS, `gibbs` defaults to sampled-beta feedback and adaptive export-QC stopping after 250 discarded updates. It can stop at 1,250 retained draws per chain and flags unresolved runs at the 40,000-draw cap. Cached HuGE inputs use the previous fixed 1,000-draw schedule, which is also available with `--gibbs-schedule retained`. Other inputs retain the previous controller capped at 500 iterations with precision-based early stopping. Use `--use-mean-betas-in-gibbs --gibbs-schedule legacy` for previous feedback and budget behavior. The two controls are independent; explicit custom budgets keep their existing meaning. See [sampling defaults and qualification](GIBBS_SAMPLING_DEFAULTS.md), including the remaining NAFLD convergence limitation. Stall-triggered exits and restarts remain disabled unless requested with `--enable-stall-detection`.

The practical controls are summarized in `docs/GIBBS_STOPPING.md`. Use `--max-num-iter` to change the default one-epoch cap, the MCSE/R-hat flags to define acceptable precision, and `--strict-stopping` for the stricter bundled precision preset.

### Gene-set matrix inputs

| Flag | Meaning |
|---|---|
| `--X-in` | read one or more sparse gene-set files |
| `--X-list` | read a file listing sparse gene-set inputs |
| `--Xd-in` | read one or more dense gene-set files |
| `--Xd-list` | read a file listing dense gene-set inputs |
| `--gene-map-in` | map input gene identifiers onto the runtime gene space |
| `--gene-loc-file` | gene intervals for distance-based correlation and gene-set standard errors |
| `--gene-loc-file-huge` | gene/exon location file for HuGE |
| `--exons-loc-file-huge` | explicit exon-location file for HuGE if separate from `--gene-loc-file-huge` |

#### Resolving older gene symbols

PIGEAN uses the literal gene symbol in `--gene-loc-file` first. If a modeled gene has no exact match, PIGEAN can use an older symbol from that file through the existing `--gene-map-in` mapping. The alias must resolve to one modeled gene and the gene must have one unambiguous interval. An interval occupied by another modeled gene or claimed by multiple fallback candidates is skipped. The log reports the number of recovered locations when any are found.

This happens automatically with or without LD. The resolved positions enter the distance correlation used to correct gene-set standard errors. They can change which gene sets pass the screen and their fitted effects. HuGE still uses its own gene and exon files for variant assignment. No new reference files or flags are needed for the fallback.

### GWAS inputs

| Flag | Meaning |
|---|---|
| `--gwas-in` | GWAS summary-statistics input |
| `--gwas-chrom-col` | chromosome column |
| `--gwas-pos-col` | base-pair position column |
| `--gwas-p-col` | p-value column; supplies HuGE Z magnitude by default |
| `--gwas-beta-col` | effect-size column; supplies the direction of the p-derived Z-score |
| `--gwas-se-col` | standard-error column used for effect uncertainty, QC, and completing missing quantities |
| `--gwas-n-col` | sample-size column used for missingness/sample-size QC and for completing missing SE values |
| `--gwas-z-source` | select `auto`, `p`, or `beta-se` independently of column detection/mapping; default `auto` |

Notes:
- A HuGE Bayes factor needs one association-strength statistic. With the default `--gwas-z-source auto`, PIGEAN converts available p to an absolute Z-score and uses beta for direction; beta/SE supplies Z when p is unavailable. Specifying beta/SE columns does not override a detected p column.
- `--gwas-z-source p` requires a reported p column and skips rows without valid p, without falling back to beta/SE. Other columns can still supply direction, effect uncertainty and QC; the usual requirements for completing those quantities still apply.
- `--gwas-z-source beta-se` requires observed beta and SE columns (explicitly mapped or detected). It uses beta/absolute-SE for Z even if a p column is present, and recomputes two-sided normal p-values for candidate filtering, `--gwas-ignore-p-threshold`, signal selection and power calibration. Reported p is retained only for the mismatch diagnostic. Missing, nonfinite or zero-SE rows are skipped with a warning; N-derived or p-derived SE is not a fallback in this mode.
- The chosen mode and missing-required-evidence count are recorded as `gwas_z_source` and `gwas_z_source_missing_variants` in `--params-out`; the mode is also logged. Missing required columns are errors. Explicit modes require `--gwas-in` and cannot reinterpret `--huge-statistics-in` caches or supplied gene scores: regenerate a cache from GWAS using the desired mode.
- Additional association columns are used in the order beta, SE, then N: beta provides direction, observed SE provides effect uncertainty and optional inverse-variance QC, and reported N provides sample-size/missingness QC or a last-resort scale when SE is absent. N-derived `1/sqrt(N)` is not treated as observed effect uncertainty.
- When observed p, beta, and SE columns are all available, PIGEAN logs their Z-score concordance. It emits a warning when Pearson correlation is below 0.99, mean absolute Z disagreement exceeds 0.1, or more than 1% of variants differ by over 0.5 Z units. This is a diagnostic, not a reason to switch statistics automatically: non-Wald tests can disagree legitimately, while rounded, mis-scaled, or misaligned uncertainty columns can also cause disagreement.
- The comparison uses `abs(SE)` because a standard error is an uncertainty magnitude. Negative reported SE values should still be corrected upstream.
- The comparison is limited to retained HuGE candidate variants with observed p, beta, and SE values; SE values inferred from N are excluded.
- Column flags select which columns represent p, beta and SE; the source flag selects which statistic drives association strength. It does not disable uncertainty or sample-size QC, or change the supplied-credible-set mechanism.

For example, to force beta/SE despite an automatically detected p column, add:

```bash
--gwas-z-source beta-se --gwas-beta-col BETA --gwas-se-col SE
```

Use `--gwas-z-source p --gwas-p-col pValue` to require the specified p-values. Omit the source flag (or use `auto`) to retain p-first fallback behavior.

### Exome inputs

| Flag | Meaning |
|---|---|
| `--exomes-in` | exome burden-statistics input |
| `--exomes-gene-col` | gene column |
| `--exomes-p-col` | p-value column |
| `--exomes-beta-col` | effect-size column |
| `--exomes-se-col` | standard-error column |
| `--exomes-n-col` | sample-size column if `se` is not supplied |

Exome inputs must provide enough information to recover effect size scale: in practice use `p + beta + se`, or `p + beta + n`.

### Gene-list inputs

| Flag | Meaning |
|---|---|
| `--gene-list-in` | read gene-list inputs from a file |
| `--gene-list-id-col` | choose the gene ID column in `--gene-list-in` |
| `--gene-list-prob-col` | choose the probability column in `--gene-list-in` |
| `--gene-list-default-prob` | default probability to use when `--gene-list-prob-col` is absent |
| `--gene-list-no-header` | declare that `--gene-list-in` has no header row |
| `--gene-list` | comma-separated genes on the command line |
| `--gene-universe-in` | explicit gene universe file applied consistently across Y-input modes |
| `--gene-universe-id-col` | gene ID column in `--gene-universe-in` |
| `--gene-universe-no-header` | declare that `--gene-universe-in` has no header row |
| `--gene-universe-from-y` | use only genes present in the input Y source as the universe |
| `--gene-universe-from-x` | use all genes observed across `--X-in` / `--X-list` as the universe |

Important:
- `--gene-list` expects comma-separated gene symbols, not a file path
- GWAS / HuGE-derived inputs default to the HuGE gene list if no explicit universe is supplied, and this is recorded in the log
- other Y-input modes should provide one of `--gene-universe-in`, `--gene-universe-from-y`, or `--gene-universe-from-x`
- `--gene-list-all-*` and `--positive-controls-all-*` remain compatibility aliases for the canonical gene-universe surface

### Case/control burden-count inputs

| Flag | Meaning |
|---|---|
| `--case-counts-in` | case burden-count table |
| `--ctrl-counts-in` | control burden-count table |
| `--case-counts-max-freq-col` | optional max-frequency column for case filtering |
| `--ctrl-counts-max-freq-col` | optional max-frequency column for control filtering |

Count tables are expected to contain `gene`, `revel`, `count`, and `total`, plus optional max-frequency columns when those flags are used.

### Precomputed and cache workflows

| Flag | Meaning |
|---|---|
| `--gene-stats-in` | precomputed gene-level statistics input |
| `--gene-stats-id-col` | gene ID column |
| `--gene-stats-log-bf-col` | log-BF column |
| `--gene-stats-combined-col` | combined-score column |
| `--gene-stats-prior-col` | prior column |
| `--gene-stats-output-scope` | choose whether `gene_stats.out` writes the active universe only or the legacy expanded missing-gene view |
| `--huge-statistics-out` | write a HuGE cache tarball |
| `--huge-statistics-in` | read a HuGE cache tarball |
| `--cached-high-power-calibration` | choose `auto`, `force`, or `skip` for cached signal-strength calibration |
| `--cached-huge-score-correction` | choose `auto`, `force`, or `skip` for cached HuGE opportunity correction |
| `--pigean-rerun-bundle-out` | write a fixed-Y beta-stage rerun bundle for later annotation-exclusion sensitivity analyses |
| `--pigean-rerun-bundle-in` | load a fixed-Y beta-stage rerun bundle in `betas` mode |
| `--pigean-params-in` | replay beta-stage parameters from an existing PIGEAN `params.out` file in `betas` mode |
| `--gene-set-exclude-in` | remove listed annotations/gene sets before beta-tildes and joint betas are recomputed |
| `--gene-set-exclude-id-col` | ID column for `--gene-set-exclude-in`; default reads the first column |
| `--gene-set-exclude-no-header` | declare that `--gene-set-exclude-in` has no header row |

PIGEAN rerun bundles use schema `pigean_rerun_bundle/v1` and are distinct from EAGGL handoff bundles. A typical sensitivity workflow is:

```bash
PYTHONPATH=src python -m pigean betas \
  --pigean-rerun-bundle-in results/trait.pigean_rerun_bundle.tar.gz \
  --gene-set-exclude-in annotation_bridge_suggested_exclude.txt \
  --gene-set-stats-out results/trait.reduced.gene_set_stats.out.gz \
  --gene-stats-out results/trait.reduced.gene_stats.out.gz \
  --eaggl-bundle-out results/trait.reduced.eaggl_bundle.tar.gz \
  --params-out results/trait.reduced.params.out.gz
```

Rerun bundles replay the original active X matrix, active gene universe, fixed `combined` gene-score surface, learned hyperparameters, and beta-stage settings. They do not run outer Gibbs and they do not load the original gene-set statistics as beta input; gene-set beta-tildes and joint betas are recomputed. With no exclusion list, the rerun should closely match the original beta estimates, but exact equality is not guaranteed when the source run was a Gibbs posterior summary.

For older runs that did not write a rerun bundle, `--pigean-params-in previous.params.out` can replay beta-stage settings from the ordinary params file. The user must still provide the fixed Y input, gene universe mode, and X inputs. In `betas` mode, params replay uses the learned `p` and `sigma2` rows from the params file, maps vector values back onto loaded gene sets by annotation-library label, and defaults to `--update-hyper none` unless explicitly overridden.

### Expert beta-stage controls

| Flag | Meaning |
|---|---|
| `--retain-all-beta-uncorrected` | in pure `betas` runs, preserve independent `beta_uncorrected` values for gene sets dropped only by the expensive `--max-num-gene-sets` cap |
| `--independent-betas-only` | in pure `betas` runs, compute only independent `beta_uncorrected` and skip the covariance-backed corrected-beta solve |
| `--track-filtered-beta-uncorrected-mode` | in `betas`/`gibbs` runs, choose which ignored gene sets keep tracked `beta_uncorrected` sidecars: `none`, `all`, or `cap_only` |

Notes:
- These flags are aimed at large expanded-X seeded `betas` reruns where the raw regression stage is cheap but the final covariance-backed beta solve is what forces aggressive top-N truncation.
- `--retain-all-beta-uncorrected` keeps the expensive corrected `beta` path capped, but it still writes real independent `beta_uncorrected` values for capped-out rows in `gene_set_stats.out`.
- `--independent-betas-only` implies `--retain-all-beta-uncorrected`.
- `--track-filtered-beta-uncorrected-mode cap_only` is the default in `betas` and `gibbs`. It preserves tracked `beta_uncorrected` sidecars only for gene sets that were dropped by the expensive `--max-num-gene-sets` cap, not for rows filtered earlier by p-value or zero-beta prefilters.
- `--track-filtered-beta-uncorrected-mode all` restores the broader legacy behavior for every ignored row that makes it into the ignored sidecar pool.
- `--track-filtered-beta-uncorrected-mode none` disables tracked ignored-sidecar beta updates.
- `--retain-all-beta-uncorrected` and `--independent-betas-only` currently support only pure `betas` mode.
- `--track-filtered-beta-uncorrected-mode` currently supports `betas` and `gibbs`.

### Core filters and outputs

| Flag | Meaning |
|---|---|
| `--min-gene-set-size` | minimum retained gene-set size after runtime filtering |
| `--filter-gene-set-metric-z` | post-read gene-set QC metric threshold; values `<= 0` disable the QC-metric filter |
| `--filter-gene-set-p` | prefilter gene sets by association p-value (Gibbs default 0.01) |
| `--max-gene-set-read-p` | max p-value to keep in the initial read/beta stage |
| `--no-filter-negative` | keep negative beta-tilde gene sets rather than dropping them |
| `--gene-stats-out` | gene-level output table |
| `--gene-set-stats-out` | gene-set output table, including [per-effect precision warnings](GIBBS_STOPPING.md#gene-set-precision-in-the-output) when Gibbs MCSE is available |
| `--max-no-write-gene-combined` | optional write-time filter for `gene_stats.out` based on absolute combined score |
| `--params-out` | params/diagnostics output table |

Notes:
- `--gene-stats-output-scope universe` is the default and writes only genes in the active analysis universe.
- `--gene-stats-output-scope current` restores the older behavior that also appends missing-gene rows after the active universe block.
- Both `--output-detail main` (default) and `full` append `beta_rel_mcse` and `beta_rel_mcse_flag` for joint estimates and `beta_uncorrected_rel_mcse` and `beta_uncorrected_rel_mcse_flag` for marginal estimates when available. A flag of `1` means relative MCSE exceeds 0.25. These warnings leave the results and stopping rules unchanged.
- Use `--output-detail full` for the absolute MCSE columns in the same units as the reported effects. Older files used internal units.

## Testing expectations for this reference

This document is intentionally smaller than the full parser surface.

Testing tiers:
- toy tier:
  - uses `tests/data/t2d_smoke/gene_set_list_mouse_t2d_toy.txt`
  - exercises bundled GWAS + exomes + positive controls + case/control counts
  - uses `--filter-gene-set-metric-z 0` to disable QC-metric filtering on the intentionally tiny toy gene-set file
- validation tier:
  - uses the real mouse gene-set file from `bundles/model_large-2026.02.22/data/gene_set_list_mouse_2024.txt` when present
  - uses bundled GWAS without the toy QC override

Current reference tests:
- toy bundled-input path: `tests/test_t2d_toy_bundle_inputs_unittest.py`
- validation bundled-input path: `tests/test_t2d_validation_bundle_inputs_unittest.py`
- precomputed gene-stats path: `tests/test_mody_core_modes_regression_unittest.py`
- full Gibbs MODY regression path: `tests/test_mody_gibbs_regression_unittest.py`
- parser/config/error handling: `tests/test_pigean_cli_unittest.py`
- bundled real-GWAS HuGE regression: `tests/test_huge_real_gwas_regression_unittest.py`
