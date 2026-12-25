# SJARACNe2 WDL 1.3 / Sprocket workflow

The default local engine is **Sprocket 0.32.0** with WDL 1.3. It prepares inputs,
runs seeded MI reconstructions, then applies consensus/DPI and annotates
the final graph. The `sjaracne` command and `SJARACNe/` source paths are retained.

## Local use

Use Linux or WSL. Install this checkout in the Python environment used by its
tasks, and install Sprocket separately using the
[installation guide](https://sprocket.bio/getting-started/installation).
The CLI requires version 0.32.0. CI checks the Linux x86_64
[release archive](https://github.com/stjude-rust-labs/sprocket/releases/tag/v0.32.0)
against SHA256 `27dbf45e3ceaad9e13d416fdf44e8741af1a98c6a516723b27057e695cab0756`.

Choose the network type explicitly:

```bash
sjaracne local --network-type TF \
  -e tests/inputs/BRCA100.exp -g tests/inputs/BRCA100_TF.txt \
  -o brca100_tf

sjaracne local --network-type SIG \
  -e tests/inputs/BRCA100.exp -g tests/inputs/BRCA100_SIG.txt \
  -o brca100_sig
```

Bulk TF and SIG both use `pb=0.001`. Override with `-pb`. The current
profile requires a network type even with an explicit probability. Supply inputs
using the [matrix and ID rules](../../README.md#inputs); the same full hub list
supplies native `-s` and `-l`.

## Default parameter values

Omit `--data-type` for bulk. For a prepared metacell matrix, use
`--data-type metacell` or set `"SJARACNe.data_type": "metacell"` in direct
WDL inputs. The CLI and preparation task resolve the MI probability, minimum
support K and dynamic DPI offset from the same [parameter file](../config/default_parameters.json).
See the [four combinations](../../README.md#current-workflow-defaults).
Explicit overrides take precedence. The legacy profile does not support metacell.
[Bare native defaults differ](../../docs/BACKWARD_COMPATIBILITY.md#direct-native-executable).

| Setting | Current workflow default |
| --- | --- |
| Resampled networks | 100, seeds 1 through 100 |
| Sampling | 80% without replacement; `ceil(0.8 * N)` observations |
| AP-MI Npar limit | 40 |
| MI conversion | Experimental PCHIP |
| Per-resample probability | Selected by data type and network type |
| Order | Raw MI resamples, K-support consensus, supporting-run mean MI, then DPI |
| DPI | Dynamic epsilon with Href=479, slope=0.05, cap=0.30 and the selected offset |
| Consensus | Minimum support of 15 resamples for bulk and 10 for metacell |
| Raw-graph hash re-verification | Off; operational option `--verify-raw-hashes` |
| Network QC | On after the final network is built |

### Recurrence cutoff

K is an absolute count. Inspect target coverage, especially with few observations.
Use `-k COUNT` to override the selected support threshold. Metacell settings
are provisional pending validation beyond THP-1.
See the [bulk benchmark summary](https://github.com/adamdingliang/sjaracne_benchmark/pull/4).

### Dynamic DPI tolerance

One scalar tolerance applies to the final consensus graph:

```text
epsilon(H) = min(dpi_max, dpi_offset + dpi_slope * max(0, log2(H / dpi_href)))
```

For bulk with consensus first, the offset is 0.05 for both TF and SIG.

`H` counts unique reconstructed source rows, including zero-target rows. Larger
epsilon relaxes pruning. At or below Href, epsilon equals the offset, subject to
the cap. The executable records the resolved value. Set `--dpi-offset 0` to test
the unshifted schedule; fixed DPI does not use the offset.

Retained MI is averaged over supporting runs only. Raw MI uses 17 significant
digits, and consensus-first final outputs preserve those tokens. DPI-first keeps
its historical four-decimal output format. See the
[native interface](../../docs/native_consensus_before_dpi.md).

### Interpretation and calibration limits

Edges are candidate associations, not verified direct or causal regulation.
TF/SIG probabilities are provisional operating choices, not biological FDR
controls or universal optima.

For a PCHIP cutoff (`pb != 1`), the empirical null surface requires Npar=40,
selected observation count `m=50..10000`, probabilities `1e-7..0.05` and sampling
without replacement. Unsupported inputs fail without fallback or extrapolation.
`pb=1` bypasses cutoff lookup and retains all MI candidates. Probabilities below
`0.0005` warn that they are outside the main assessment range; extreme-tail
assessment has limited Monte Carlo precision. Warnings remain in the logs.

Dynamic DPI adjusts pruning for reconstructed hub count; DREAM5 tests did not
establish a dynamic-specific accuracy advantage. See the
[DPI benchmark summaries](https://github.com/adamdingliang/sjaracne_benchmark/blob/main/docs/benchmark_summaries/README.md).

## Explicit alternatives

Use `--dpi-offset 0` to keep consensus first with the unshifted dynamic schedule,
or `--consensus-order dpi-first` to prune each resample first. DPI-first defaults
to zero offset. These choices do not select the full legacy profile:

```bash
sjaracne local --network-type TF --dpi-offset 0 \
  -e /absolute/path/input.exp -g /absolute/path/hubs.txt -o unshifted_tf

sjaracne local --network-type TF --consensus-order dpi-first \
  -e /absolute/path/input.exp -g /absolute/path/hubs.txt -o dpi_first_tf
```

```bash
# Bulk TF defaults with strict fixed DPI
sjaracne local --network-type TF --fixed-dpi \
  -e /absolute/path/input.exp -g /absolute/path/hubs.txt -o strict_tf

# Historical pre-sampling scientific profile, still executed with Sprocket:
sjaracne local --profile legacy \
  -e /absolute/path/input.exp -g /absolute/path/hubs.txt -o legacy_network

# Same historical profile through the retained CWL runner:
sjaracne local --engine cwl --profile legacy \
  -e /absolute/path/input.exp -g /absolute/path/hubs.txt -o legacy_cwl
```

`--tolerance 0` also selects strict fixed DPI. Fixed tolerance conflicts with
explicit dynamic-DPI tuning. `-M affine` changes MI conversion only. Probability
consensus (`-pc`) requires DPI-first; consensus-first requires recurrence K.
See the [compatibility guide](../../docs/BACKWARD_COMPATIBILITY.md) for legacy
settings and supported overrides.

## Direct WDL inputs

[`sjaracne.wdl`](sjaracne.wdl) supports both processing orders. Its workflow ID
remains `SJARACNe`, preserving `SJARACNe.*` input/output keys; its display name is
"Reconstruct a regulatory network".

| Step | Operation |
| --- | --- |
| `prepare_inputs` | Validate matrix/hub IDs and options, normalize line endings and record input/runtime hashes. |
| `resample_and_estimate_mi` | Resample by seed, estimate MI and apply the cutoff. Consensus-first emits raw MI; DPI-first prunes each graph here. |
| `build_consensus_network` | Check resample receipts, combine edges and annotate the final graph. Consensus-first performs K-support selection, supporting-run mean MI and DPI in C++; DPI-first combines pruned graphs in Python. |
| `report_network_qc` | Generate the HTML report and metric tables from the final graph, validated expression input and requested hubs. |

Example inputs for a six-resample functional check:

```json
{
  "SJARACNe.exp_file": "/absolute/path/input.exp",
  "SJARACNe.probe_file": "/absolute/path/hubs.txt",
  "SJARACNe.network_type": "TF",
  "SJARACNe.bootstrap_num": 6,
  "SJARACNe.min_recurrence": 6
}
```

Save as `wdl-inputs.json`, then run from the repository root:

```bash
sprocket --skip-config-search --config SJARACNe/wdl/sprocket.local.toml \
  check SJARACNe/wdl/sjaracne.wdl
sprocket --skip-config-search --config SJARACNe/wdl/sprocket.local.toml \
  validate SJARACNe/wdl/sjaracne.wdl @wdl-inputs.json
sprocket --skip-config-search --config SJARACNe/wdl/sprocket.local.toml \
  run SJARACNe/wdl/sjaracne.wdl @wdl-inputs.json --output-dir /absolute/path/wdl-output
```

Omitted scientific inputs use the CLI's shared profile resolver. This example
sets K6 explicitly. If the resample count is below the selected K, specify
a smaller K explicitly. `profile: legacy` selects historical settings and
makes `network_type` optional.

Optional scientific inputs include `data_type`, `sampling_method`, `subsample_spec`, `depth`,
`p_value_bootstrap`, `apmi_null_model`, `min_recurrence`, `p_value_consensus`,
`tolerance`, `dynamic_dpi`, `dpi_href`, `dpi_slope`, `dpi_max`, `dpi_offset` and
`consensus_order`. Replacement and unique-sampling inputs cannot be combined.
`aracne_config_dir` selects a configuration directory.

The current consensus-first workflow accumulates retained scores on the CPU
in seed order. Set `SJARACNe.write_raw_graphs: true` to retain raw graph files.
DPI-first and legacy runs continue to use files. To retain and verify the
raw graphs, set:

```json
{
  "SJARACNe.verify_raw_hashes": true
}
```

The CLI equivalent is `--verify-raw-hashes`. Direct CWL documents have different
input schemas and retained defaults; see the [CWL guide](../cwl/README.md).

## Resources, outputs and provenance

The local backend runs trusted tasks directly on the host, without container
isolation. CLI defaults are four task slots (`--jobs`) and a 16-GiB scheduling
budget (`--memory`); `--serial` uses one slot. Task requests are 2 GiB for
preparation, 4 GiB per reconstruction and 8 GiB for consensus, adjustable with
`--prepare-memory`, `--inference-memory` and `--consensus-memory`. For
in-memory CPU runs the CLI uses up to `--jobs` reconstruction workers as
the memory budget permits. The combined task reserves at least the consensus
request and the sum of the active workers' inference requests. With a custom
backend configuration the CLI uses one collector worker. Direct WDL jobs
can set `SJARACNe.consensus_workers` and size `SJARACNe.consensus_memory`
for both inference and the tally.

The direct-WDL configuration uses two CPUs/two scatter slots and 16 GiB.

### Sprocket scratch

Add `--write-raw-graphs -tmp "$HOME/sjaracne-scratch"` to `sjaracne local`
in Bash on Linux or WSL to retain raw graphs on that filesystem. The
`-tmp` path also selects scratch for in-memory runs. Sprocket creates a
fresh child for each run and retains its work files. The `-o` directory
receives the published network and reports. Find the scratch child in
`engine_output_dir` in `sjaracne_run.json`.

On Windows, open Ubuntu from PowerShell with `wsl.exe -d Ubuntu` and run
the Linux command there. In WSL, keep scratch under the Linux home directory
for faster file I/O. Use a mounted path such as `/mnt/c/Users/your-name/results`
for `-o` if the final files should be on the Windows drive.
[Microsoft WSL storage guidance](https://learn.microsoft.com/en-us/windows/wsl/filesystems#file-storage-and-performance-across-file-systems)

### CUDA inference

Build in Linux or WSL with an NVIDIA driver and `nvcc` on `PATH`.
The Make target defaults to `CUDA_ARCH=86` for the RTX 3060. Override it
with `80` for A100, `90` for H100 or H200, `100` for B200, or `120` for
the RTX 5070 Laptop GPU. Blackwell targets require CUDA Toolkit 12.8 or later.
Run `SJARACNe/bin/sjaracne-cuda.exe --cuda-check` before starting the workflow.
End-to-end workflows were validated on WSL2 with the RTX 3060 and RTX 5070
Laptop GPU. Kernel compilation was checked for A100, H100, H200 and B200.
[CUDA architectures](https://developer.nvidia.com/cuda/gpus) · [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/)

For CUDA, build the optional executable with `make -C SJARACNe cuda` and
set `SJARACNe.mi_backend` to `cuda` in the WDL job inputs. Use a local
backend configuration with `[run.workflow.scatter]` set to
`concurrency = 1` for a single GPU. The CLI generates this setting
automatically for `--mi-backend cuda` on the trusted local backend.
In-memory runs keep one CUDA process across all seeds. With
`--write-raw-graphs`, CUDA tasks default to ten sequential seeds per
process and each seed writes its own graph and provenance. Use
`--cuda-seeds-per-task` or `SJARACNe.cuda_seeds_per_task` to change the
file-backed batch size or the interval for recording batch completion in memory.

CUDA uses eight lanes per pair, FP32 MI scoring and FP64 partition
decisions. Small scoring differences can change cutoff or DPI decisions.
Local CWL supports both modes with `--engine cwl` and the current profile.

These WSL2 TF benchmarks used 100 resamples, K20, consensus-first DPI
and network QC. File-backed CPU ran four concurrent single-threaded tasks. File-backed
CUDA ran ten seeds per task on one RTX 3060.

| Dataset | CPU | File-backed CUDA | Speedup | CPU-only / CUDA-only edges |
| --- | ---: | ---: | ---: | ---: |
| BRCA100 | 27m 02s | 9m 11s | 2.95× | 1 / 0 |
| TCGA-LUAD | 1h 29m 13s | 46m 04s | 1.94× | 2 / 4 |
| TCGA-BLCA | 1h 13m 23s | 39m 44s | 1.85× | 3 / 3 |

Moving the file-backed TCGA-LUAD run's [Sprocket scratch](#sprocket-scratch)
from `/mnt/c` to WSL ext4 reduced wall time from 46m 04s to 34m 20s
(1.34× faster). The estimated resampling span fell from 33m 02s to 23m 40s.
Both final network files were byte-identical, and all 100 raw graphs matched
after excluding their two path headers.
[Scratch benchmark](https://github.com/adamdingliang/SJARACNe2/issues/35)

The TCGA-LUAD in-memory run took 25m 06s and produced byte-identical final
networks compared with file-backed CUDA. Peak process RSS was 1.48 GiB
for the collector and 0.90 GiB for the file-backed run.
[Collector validation](https://github.com/adamdingliang/SJARACNe2/issues/34) · [AP-MI kernel experiments](../../tools/apmi_cuda/README.md)

The 100-resample TCGA BLCA406 in-memory workflow took 18m 08s on the RTX 3060
desktop and 8m 15.7s on the RTX 5070 laptop. Both final network files were
byte-identical across the two runs.

### Published outputs

The CLI publishes four network/metadata files and `sjaracne_run.json` with resolved
options and engine paths. It refuses nonempty output directories. Logs, engine
work and task attempts are retained. `-tmp` chooses a scratch parent without
deleting existing contents.

Direct outputs include `out_dir` (the enhanced network **file**),
`consensus_network` (three columns), `bootstrap_info`, `parameter_info`,
`adjacencies`, `run_provenance`, `native_stdout`, `native_stderr`,
`validation_report`, `parameters`, `consensus_provenance`,
`consensus_native_stdout` and `consensus_native_stderr`. Use Sprocket's
`outputs.json` for their paths. See the [output formats](../../README.md#outputs).

Preparation records runtime, native, configuration and normalized input hashes.
In-memory runs publish an empty `adjacencies` list and record the seed
receipts and completed batch boundaries in `consensus_provenance`.
The tally lives for the duration of the task. A failed attempt restarts at seed 1.
File-backed runs record each graph's producer SHA-256. `--verify-raw-hashes`
also recomputes those hashes before consensus. Both modes check seed order,
input/settings/runtime fingerprints and final-output hashes.
See [hash verification](../../docs/native_consensus_before_dpi.md#optional-raw-graph-hash-verification).

File-backed consensus-first passes the graph paths directly to the native
accumulator. Empty graphs count as resamples in both modes. Enhancement
uses the full original expression matrix; its regression p-value is not an MI or
consensus-edge probability. Publication checks final provenance and all four
output hashes. Input transformation, filtering and hub reordering are not added;
line endings are normalized on staged copies.

## Regression and validation limits

The small regression executes real default-CLI and paired CWL/WDL runs with
pinned Sprocket. A focused paired-engine run is also available:

```bash
python tests/wdl/run_parity.py --sprocket /absolute/path/sprocket \
  --output-dir /absolute/path/new-parity-evidence
```

The runner installs nothing and records versions, commands, hashes and logs.
Checks cover per-seed MI/edge bytes, consensus, enhancement, recurrence/mean-MI,
current TF/SIG settings, explicit DPI choices, legacy, CRLF and invalid inputs.
These are implementation checks, not biological-accuracy validation.

The [default-profile report](../../docs/default_profiles_validation.md) and
[initial parity report](../../docs/wdl13_parity.md) are historical snapshots.
The local configuration disables call caching and retries. Production scheduler,
cloud, container and recovery behavior require separate validation.

## Network QC

Network QC runs after the final network is built. Use `--no-network-qc` with
the CLI or set `"SJARACNe.network_qc": false` in direct WDL inputs to skip it.
When enabled, the workflow returns `network_qc_html`, `network_qc_summary`, and
`network_qc_drivers`. See the [network QC guide](../../docs/network_qc.md) for
report contents and methods.
