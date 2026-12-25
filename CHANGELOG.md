# Changelog

## v0.5.1

- Set bulk TF and SIG defaults to a minimum of 15 supporting resamples, a dynamic
  DPI offset of 0.05 and an MI probability of 0.001. DREAM tuning informed the TF
  settings. On BRCA100, LUAD517 and BLCA406, applying them to SIG increased target
  coverage and reduced edge agreement between seed sets.
- Add `--data-type metacell` for pre-aggregated expression matrices. Both networks
  require 10 supporting resamples by default. TF uses an MI probability of 0.005
  and a dynamic DPI offset of 0.05. SIG uses 0.01 and 0.075, respectively.
  Bulk remains the default. `sjaracne local --help` lists all four combinations.
- To reproduce the v0.5.0 bulk defaults, use `-k 20 --dpi-offset 0.025` for TF
  or `-pb 0.0005 -k 20 --dpi-offset 0.025` for SIG.

## v0.5.0

- Add optional CUDA adaptive-partitioning MI on Linux and WSL, with eight
  lanes per pair, FP32 scoring, and FP64 split decisions.
- Accumulate CPU and CUDA consensus in memory by default. Use
  `--write-raw-graphs` to retain the per-resample graphs.
- Support WSL-native Sprocket scratch through `-tmp`.
- Batch final Pearson and Spearman correlations, regression slopes, and
  p-values. Reuse ranked expression values across edges that share a gene.

## v0.4.1

- Generate network QC reports by default after WDL and CWL reconstruction.
  Reports include an HTML summary, a summary TSV, and a driver metrics TSV.
- Add standalone `sjaracne qc` and a `--no-network-qc` workflow option.
- Simplify native argument parsing and improve CWL output parity checks.

## v0.4.0

First SJARACNe2 release, following legacy SJARACNe v0.3.0.

- Use 80% resampling without replacement and PCHIP-calibrated MI cutoffs.
- Apply native C++ K20 consensus and supporting-run mean MI before DPI, with
  an adjustable dynamic-tolerance offset (default 0.025).
- Read raw MI files sequentially with buffered input; make hash re-verification
  optional to avoid an extra full read.
- Provide WDL/CWL workflows through one CLI, automatic native builds and locked
  environments. Require Python 3.11 or newer; CI tests 3.11 and 3.14.

The explicit legacy profile remains available. The command remains `sjaracne`.
