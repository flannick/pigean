# PIGEAN

PIGEAN is the package-owned runtime for gene-set enrichment from GWAS, exomes, positive controls, and case/control burden counts. The active entrypoints are:

- `PYTHONPATH=src python -m pigean`
- `PYTHONPATH=src python -m eaggl`

## Overview

PIGEAN is the trait-to-gene and trait-to-gene-set inference layer.
- At a high level, it combines direct human-genetic evidence with indirect support from shared gene annotations or gene sets.
- Its main outputs are:
  - gene-level support scores
  - gene-set regression effects
  - optional downstream phenotype-resolved summaries
- The mathematical writeup is in:
  - `docs/methods.tex`

EAGGL is the latent-mechanism layer that follows PIGEAN.

Follow the [single-trait workflow](docs/eaggl/WORKFLOWS.md#analyze-one-trait) to fit mechanisms from one PIGEAN run and open its dashboard. Fresh factor discovery selects phi automatically and pools supported factors across five restarts per candidate. [CLI defaults and overrides](docs/eaggl/RECOMMENDED_DEFAULTS.md)

- Fresh discovery factors gene-pair affinities derived from shared annotations. Rectangular gene-by-annotation discovery is also available.
- It then annotates those factors with genes, gene sets, canonical trait linkage summaries, and optionally expert factor-level phenotype enrichment.
- The mathematical writeup is in:
  - `docs/eaggl/methods.tex`

## Where To Begin

If you want to run the code:
- Start with the [single-trait PIGEAN workflow](docs/PIGEAN_CLI_REFERENCE.md#single-trait-gwas-with-mouse-and-msigdb) or the [EAGGL CLI reference](docs/eaggl/CLI_REFERENCE.md).
- PIGEAN can [resolve older gene symbols](docs/PIGEAN_CLI_REFERENCE.md#resolving-older-gene-symbols) in the distance correction using the supplied gene map. This works with or without an LD reference.
- Then use the minimal setup and example commands in `README.md` below.

If you want to follow the paper or understand the scientific method:
- Read `docs/methods.tex` for PIGEAN and `docs/eaggl/methods.tex` for EAGGL.
- Then use `docs/pigean/METHODS_TO_CODE.md` to map methods-level concepts onto the owning modules.

If you want to modify the implementation:
- Start with the architecture summary in this `README.md`.
- Then read `docs/pigean/README.md`, `docs/eaggl/README.md`, and `docs/CANONICAL_SOURCE.md`.
- Use `docs/pigean/METHODS_TO_CODE.md` when you need to connect a methods section to the current code owner.

The current code layout is:
- `src/`: active PIGEAN and EAGGL implementation
- `legacy/`: frozen historical scripts
- `config/profiles/`: reusable config profiles
- `scripts/`: fetch/build/release helpers
- `catalog/`: bundle catalogs
- `docs/`: user, architecture, release, and interoperability docs
- `tests/`: unit, regression, and bundled-fixture coverage

## Documentation Map

Use this as the index for the repo documentation set.

### Main entry docs

- `README.md`: project entrypoint, architecture summary, test tiers, and documentation index
- `docs/PIGEAN_CLI_REFERENCE.md`: human-written manual for how to run PIGEAN
- `docs/GIBBS_STOPPING.md`: outer-Gibbs iteration, precision-stopping, and optional stall/restart controls
- [Gibbs optimizations](docs/GIBBS_OPTIMIZATIONS.md): automatic fast arithmetic for GWAS and cached-HuGE Gibbs, the legacy opt-out, and performance evidence
- [Optional preparation arithmetic](docs/PREPARATION_ARITHMETIC.md): startup selector, four-trait runtime/memory measurements, and the unresolved NAFLD trajectory qualification
- [Preparation defaults](docs/PREPARATION_ARITHMETIC.md): faster genetic-input Gibbs preparation, independent opt-outs and memory limits
- [Stable inner variance](docs/INNER_CENTERED_VARIANCE.md): numerical stopping correction, NAFLD output changes and EAGGL release review
- [Optional LD reference](docs/PIGEAN_CLI_REFERENCE.md#optional-ld-reference-experimental) for raw GWAS. Standard HuGE requires no panel. With a matched panel, inspect lead matches using `--ld-mode audit` before trying shared competition.
- Raw-GWAS variant QC keeps sample-size-eligible genome-wide-significant candidates within 250 kb of a genome-wide-significant variant that passes ordinary QC. Use `--regional-retain-p-value 0` for strict filtering. [GWAS input options](docs/PIGEAN_CLI_REFERENCE.md)
- [Gibbs sampling defaults](docs/GIBBS_SAMPLING_DEFAULTS.md): adaptive stopping for single-trait GWAS, the fixed-budget opt-out, qualification and limitations
- `docs/PIGEAN_DASHBOARD.md`: post-processing dashboard for existing PIGEAN/EAGGL outputs
- `docs/PIGEAN_PORTAL.md`: thresholded SQLite + served viewers — Explorer (one run) and Comparer (two runs) — for existing PIGEAN outputs
- `docs/eaggl/CLI_REFERENCE.md`: human-written manual for how to run EAGGL
- `docs/CLI_OPTIONS.md`: machine-generated exhaustive PIGEAN CLI inventory
- `docs/eaggl/CLI_OPTIONS.md`: machine-generated exhaustive EAGGL CLI inventory

### Scientific method docs

- `docs/methods.tex`: primary PIGEAN methods writeup
- `docs/eaggl/methods.tex`: primary EAGGL methods writeup
- `docs/pigean/METHODS_TO_CODE.md`: developer map from methods-level concepts to owning code modules

### User workflow and interoperability docs

- `docs/ADVANCED_SET_B.md`: supported advanced PIGEAN workflows, especially precomputed inputs and PheWAS-related paths
- `docs/EAGGL_INTEROP.md`: PIGEAN to EAGGL handoff bundle workflow
- `docs/eaggl/INTEROP.md`: EAGGL-specific interoperability notes
- `docs/eaggl/WORKFLOWS.md`: human-written EAGGL workflow guide
- `docs/eaggl/LABELING.md`: how optional EAGGL labeling works and why it remains integrated into `factor`
- `docs/pigean/README.md`: focused PIGEAN package notes for developers working inside `src/pigean/`
- `docs/eaggl/README.md`: focused EAGGL package notes for developers working inside `src/eaggl/`

### Architecture and transition docs

- `docs/CANONICAL_SOURCE.md`: canonical source-of-truth and active package architecture
- `docs/LEGACY_RETIREMENT_REPORT.md`: summary of the legacy-runtime retirement work
- `docs/eaggl/TRANSITION.md`: EAGGL transition and package-ownership notes
- `docs/eaggl/SHARED_CODE.md`: how EAGGL shares code with the main repo instead of maintaining a separate duplicated core
- `legacy/README.md`: what remains in the frozen legacy area and how it should be interpreted

### Setup, release, and repo operations docs

- `docs/REPO_BOOTSTRAP.md`: repository setup and bundle bootstrap steps
- `docs/BUNDLES.md`: bundle structure and handling
- `docs/CONFIGS.md`: config-profile structure and usage
- `docs/RELEASE_CHECKLIST.md`: PIGEAN release checklist
- `docs/RELEASE_STATUS.md`: PIGEAN release-status tracking notes
- `docs/eaggl/RELEASE_CHECKLIST.md`: EAGGL release checklist
- `docs/eaggl/RELEASE_STATUS.md`: EAGGL release-status tracking notes
- `docs/STITCHED_ARTIFACTS.md`: optional stitched single-file artifact generation

### Limitations and caveats

- `docs/KNOWN_LIMITATIONS.md`: known PIGEAN limitations
- `docs/eaggl/KNOWN_LIMITATIONS.md`: known EAGGL limitations

### Config and fixture docs

- `config/profiles/README.md`: profile layout and usage conventions
- `tests/data/t2d_smoke/README.md`: bundled toy/validation T2D fixtures used in repo tests
- `tests/data/reference/eaggl_factor_workflow_effective_config/README.md`: reference effective-config fixture used by EAGGL tests

## Quick start

Minimal setup:

1. Use the repo-tracked model bundle under `bundles/model_large-2026.02.22/data/`, or install an alternate bundle and override the paths on the command line.
2. Run commands from the repository root so the default profile paths resolve correctly.
3. Use `docs/PIGEAN_CLI_REFERENCE.md` for actual command shapes and workflow-specific flags.

Minimal example:

```bash
GENE_CSV=$(awk 'NF && $1 !~ /^#/ {print $1}' data/mody.gene.list | awk '!seen[$1]++' | paste -sd ',' -)

PYTHONPATH=src python -m pigean gibbs \
  --config config/profiles/gene_list.default.json \
  --gene-list "$GENE_CSV" \
  --gene-stats-out results/MODY.gene_stats.out.gz \
  --gene-set-stats-out results/MODY.gene_set_stats.out.gz \
  --params-out results/MODY.params.out.gz
```

When Gibbs precision estimates are available, the gene-set table flags joint and marginal effects whose Monte Carlo standard error exceeds 25% of the effect magnitude. Flagged rows stay in the output. See [gene-set precision](docs/GIBBS_STOPPING.md#gene-set-precision-in-the-output) for the columns, units and guidance on older files.

For the practical run manual, use:
- `docs/PIGEAN_CLI_REFERENCE.md`

For the exhaustive generated parser surface, use:
- `docs/CLI_OPTIONS.md`
- `docs/cli_option_manifest.json`

## Test tiers

Two bundled T2D fixture tiers are available for repo-tracked testing:

- Toy tier:
  - inputs live under `tests/data/t2d_smoke/`
  - includes compact GWAS + exomes + MODY positive controls + synthetic case/control counts
  - uses `tests/data/t2d_smoke/gene_set_list_mouse_t2d_toy.txt`
  - intended for quick regression coverage of mixed input parsing and staged Y assembly
- Validation tier:
  - uses the same compact bundled GWAS fixture
  - uses the real mouse gene-set file from the model bundle, `bundles/model_large-2026.02.22/data/gene_set_list_mouse_2024.txt`, when present
  - intended for slower but more faithful gene-set validation without the toy QC-filter override

Run the toy tier:

```bash
cd pigean
PYTHONPATH=src ../../.venv/bin/python -m pytest \
  tests/test_t2d_toy_bundle_inputs_unittest.py
```

Run the validation tier:

```bash
cd pigean
PYTHONPATH=src ../../.venv/bin/python -m pytest \
  tests/test_t2d_validation_bundle_inputs_unittest.py \
  tests/test_huge_real_gwas_regression_unittest.py
```

Run the broader focused slice covering bundled fixtures plus MODY/CLI paths:

```bash
cd pigean
PYTHONPATH=src ../../.venv/bin/python -m pytest \
  tests/test_t2d_toy_bundle_inputs_unittest.py \
  tests/test_t2d_validation_bundle_inputs_unittest.py \
  tests/test_huge_real_gwas_regression_unittest.py \
  tests/test_mody_core_modes_regression_unittest.py \
  tests/test_mody_gibbs_regression_unittest.py \
  tests/test_pigean_cli_unittest.py
```

## Architecture summary

Current architecture:
- Both flat legacy runtime files have been retired; the package-owned `python -m pigean` and `python -m eaggl` entrypoints are canonical.
- `src/pigean/app.py` and `src/eaggl/app.py` are the package-owned runtime entry modules
- `src/pigean/dispatch.py`, `src/pigean/pipeline.py`, `src/pigean/gibbs.py`, `src/pigean/huge.py`, and `src/pigean/model.py` own the stage-level PIGEAN flow
- `src/eaggl/dispatch.py`, `src/eaggl/factor.py`, `src/eaggl/phewas.py`, `src/eaggl/regression.py`, and `src/eaggl/io.py` own the stage-level EAGGL flow
- `src/pigean/main_support.py` and `src/eaggl/main_support.py` are narrow package-owned support layers for entry/runtime wiring
- `src/pigean/state.py` and `src/eaggl/state.py` are the remaining deep runtime-coupled modules and the canonical deep engines; further splitting should be seam-driven
- `src/pigean/state.py` is organized around:
  - `PhewasLabelState`
  - `GeneSetRegressionState`
  - `GeneSignalHugeState`
  - `ModelSummaryState`
- `src/eaggl/state.py` is organized around:
  - `PhewasPhenoState`
  - `GeneSetRegressionState`
  - `GeneSignalHugeState`
  - `FactorModelState`
- `src/pegs_utils.py` is no longer the catch-all owner for shared runtime behavior and continues to shrink toward a narrow transitional shim
