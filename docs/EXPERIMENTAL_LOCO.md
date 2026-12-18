# Experimental chromosome holdout for PIGEAN

Review only. This branch does not change the ordinary `python -m pigean gibbs`
command, variant rescue policy, or standard 6,000-draw cap. The separate
entry point below is for single-trait GWAS runs on chromosomes 1–22, X and Y
with the matching gene location/annotation inputs and no external LD.

```sh
python -m pigean.experimental_loco --out "$OUT" --jobs 6 -- \
  --gwas-in "$SUMSTATS" --gwas-chrom-col CHROM --gwas-pos-col POS \
  --gwas-p-col P --gwas-n-col N --gwas-se-col SE --gwas-z-source p \
  --gene-map-in "$GENE_MAP" --gene-loc-file "$GENE_LOC" \
  --gene-loc-file-huge "$HUGE_LOC" --exons-loc-file-huge "$HUGE_EXONS" \
  --X-in "$MOUSE_2024" --X-in "$MSIGDB_NOHP" \
  --seed 1 --deterministic --num-chains 10 --sigma-power -2 --update-hyper p \
  --filter-gene-set-p 0.005 --max-num-gene-sets 5000 --max-gb 32
```

Pass the same input and variant-QC flags as the matched native fit, but omit
output paths, sampling controller flags and `--no-update-huge-scores`.
The runner handles those. The output directory must not exist.
Add `--check` before `--` to validate effective options without fitting.
For a quick training check, use a fresh output directory and add
`--smoke-chromosome 6 --retained-cap 1000`. A smoke run never emits stitched
gene scores. Use fewer workers on memory-constrained machines.

## What changes

1. Preprocess the GWAS once through the native path (including sample-size
   QC, inverse-variance QC and regional rescue). Freeze the resulting peaks,
   candidate maps and starting direct scores; there is no annotation feedback
   into the GWAS labels during fitting.
2. In each fold remove the reference chromosome's genes and every candidate
   linked to one of its peaks, before annotation screening, learning p, or
   Gibbs sampling. Project the fitted priors to the held-out genes.
3. Score the unchanged GWAS peaks once. For peak-to-gene competition use the
   peak chromosome's fold, including for cross-chromosome candidates. Use a
   gene's reference chromosome's fold for its exported annotation prior.

Each fold uses native export-QC stopping, with checks starting at 1,000
retained draws and the normal 250-draw check interval and two confirming
checks. The **experimental ceiling** is 40,000 retained draws per chain,
overridable with `--retained-cap`. This is not a target. In separate native
higher-cap reruns, eight of nine traits stopped early (4,000–24,750 draws);
CHIP_SRSF2 still failed at 40,000. Those were not holdout fits. The earlier
multi-trait holdout pilot used a fixed 1,000 draws, so this higher-cap
combination still needs a production-worker pilot.

## Outputs and review

- `gwas_peaks.tsv` and `prepare/run.log`: unchanged discovery and variant QC.
- `fold_qc.tsv`, `chr*/run.log`, and `review_status.json`: per-fold stopping
  status and unconfirmed folds. Review any flagged fold before using scores.
- `holdout_gene_scores.tsv`: experimental rank inputs, with initial direct
  support, cross-fitted prior, reweighted direct and combined support. The
  duplicate-locus flag identifies rows excluded from pilot rankings.
- `chr*/gene-set-stats.tsv`: **fold-specific training** annotations only.
  There is no stitched gene-set beta table. The runner deliberately does not
  overwrite the native gene export, publish portal data, or generate an
  EAGGL input bundle. Decide which gene/gene-set exports are fit for those
  consumers before production integration.

## Before production

Confirm that unchanged variant and peak totals match the native run and that
LiverIron, Cellulitis and a historically difficult trait behave on the
actual production worker. For Cellulitis, review the old chr8 candidates
alongside the new top genes; the holdout preserves the direct evidence but
the replacement ranking has not been validated. Collect wall/CPU cost and
the cap-hit rate before scaling.
