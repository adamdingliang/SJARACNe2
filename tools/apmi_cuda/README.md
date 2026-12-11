# Standalone CUDA AP-MI benchmark

This experiment compares one independent CUDA thread per pair with teams of
four, eight, 16, or 32 lanes per pair. Each worker owns one scratch slot and reuses it for
its grid-stride assignments. In the cooperative mappings, lanes count quadrants
and pack observations, while the team leader evaluates splits and accumulates MI in CPU
order. The runner uploads a resample's CPU rank cache once and streams bounded
tiles of pair IDs and results. The benchmark compiles the same
[CUDA source](../../SJARACNe/src/cuda) as the workflow and links the CPU
estimator from `SJARACNe/src/apmi.cpp` for comparison. The standalone build
enables the native AP-MI capture and CPU trace hooks for testing.

## How CUDA follows the CPU scorer

The workflow's `CudaResampleScorer::score` sends a tile of gene-pair IDs to
`scoreWarpTile`. That kernel assigns eight lanes to each pair and calls
`scoreWarp` on its two rank rows. [Host scorer](../../SJARACNe/src/cuda/apmi_cuda.cu) · [Device scorer](../../SJARACNe/src/cuda/apmi_warp.cuh)

| Step | CPU and CUDA behavior |
| --- | --- |
| Count and split | Use the midpoint of each rank axis to define the four quadrants. Always split the root. For later partitions, split when the FP64 chi-square statistic exceeds 7.8. CUDA uses lane votes for the quadrant counts. |
| Pack and visit | Pack children with more than two observations in quadrant order, preserving observation order within each child. Visit them last-in, first-out. The reported maximum `Npar` measures peak pending stack entries. |
| Score leaves | Add a contribution for each unsplit partition and each nonempty child with one or two observations. Normalize the sum in the same order as the CPU scorer. The workflow computes these scores in FP32, so the MI weights can differ from CPU FP64. |

The self-test compares partition trace fingerprints with the C++ reference.
The trace records each visited partition's bounds, observation order,
quadrant counts, and split decision. [C++ reference](../../SJARACNe/src/apmi.cpp)

## Build and check

From the repository root on Linux or WSL2, with GNU Make, a C++17 compiler,
and CUDA `nvcc` installed:

```sh
make -j8 -C tools/apmi_cuda all capture
make -C tools/apmi_cuda check
```

The default CUDA target is `sm_86`. To build for another device, give the
architecture its own build directory, for example
`make -C tools/apmi_cuda CUDA_ARCH=89 BUILD=build/sm_89 all`.
The kernels compile without fast math or contraction and emit native GPU code
for that architecture.

The self-test checks CPU and GPU partition fingerprints, statuses, peak live
`Npar`, MI values, and edge decisions. Cases include the exact split threshold,
immediate leaves, overflow, and workspace reuse within a launch and across tiles.

## Benchmark a seeded resample

```sh
out=tools/apmi_cuda/build
SJARACNE_APMI_CAPTURE="$out/brca100-seed1.bin" \
SJARACNE_APMI_CAPTURE_PAIRS=1000000 \
    "$out/apmi_rank_capture.exe" \
    -i tests/inputs/BRCA100.exp -s tests/inputs/BRCA100_TF.txt \
    -S 1 -u '80%' -N 40 -M pchip -p 0.001 --raw-mi -o "$out/unused.adj"

for blocks in 64 128 256; do
    "$out/apmi_cuda_bench" "$out/brca100-seed1.bin" "$blocks" 128 262144 3
done
```

The opt-in native executable exits after capturing ranks, the full-precision
cutoff, and eligible pair IDs in CPU sweep order. Omit
`SJARACNE_APMI_CAPTURE_PAIRS` to capture the full sweep. The full BRCA100 capture
uses about 600 MB on disk and over 4 GB of host memory when scoring. The
benchmark currently handles inference with the native noise correction
disabled. It checks the exact retained-pair decisions from the native cutoff
and reports bitwise score differences and absolute, relative, and ULP errors.

The optional arguments after the repeat count are `thread|subwarp4|subwarp8|subwarp16|warp`,
`fp64|fp32`, and `global|shared`. The default is `thread fp64 global`. The
cooperative mappings need a block size divisible by 32 and support dynamic
shared scratch when the workspace fits the default per-block limit. `subwarp8`
uses four independently masked teams per warp. The experimental `subwarp4` and
`subwarp16` modes use eight and two teams per warp respectively and require FP32 scoring.
`fp32` keeps split decisions in FP64 and changes only MI score arithmetic.
It reports threshold decision changes as diagnostics against the CPU FP64
reference. FP64 runs require identical retained-pair decisions.

Each configuration warms both paths once, validates the output, and then
reports measured runs and their median. CPU time is serial AP-MI scoring with
the production workspace. GPU wall time includes host validation and device
setup, transfers, kernel execution, and teardown. Explicit device bytes cover
the rank, global workspace, pair, and result buffers. Input capture and downstream
network construction are outside both scores.

## First measurement

Ubuntu WSL2, i7-10700F, RTX 3060 12 GiB, driver 610.88, GCC 13.3.0, CUDA
13.5.37. BRCA100 TF seed 1 selected 80 of 100 observations without replacement.
The first 1,000,000 eligible pairs used 28,278 rank rows, `Npar=40`, and the
production PCHIP cutoff for `p=0.001` (0.14783093032516142). Each launch used
128 threads per block and 262,144 pairs per tile. Times are three-run medians.

| Blocks | CPU score (ms) | GPU kernel (ms) | GPU wall (ms) | GPU wall speedup | Explicit device MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 558.410 | 219.552 | 230.252 | 2.43× | 30.4 |
| 128 | 581.630 | 358.731 | 369.919 | 1.57× | 44.1 |
| 256 | 561.803 | 369.918 | 382.564 | 1.47× | 71.6 |

All three configurations agreed bit for bit on every score, matched peak
`Npar` (9), and retained the same 2,191 edges. At 64 blocks the GPU scored about
4.34 million pairs/s including setup and transfers, compared with 1.79 million
pairs/s on one CPU scoring thread. Median host-to-device and device-to-host
times were 1.964 ms and 3.301 ms.

These measurements compare a single CPU scorer with one GPU. The concurrent
CPU workflow, consensus, and DPI are outside this experiment.

## Full resample

The same 64-block launch also scored all 73,743,244 eligible pairs after
capturing with no pair cap. After one warm-up, the single measured pass took
41.524 s on one CPU scoring thread and 16.761 s on the GPU including setup,
transfers, and teardown, a 2.48× speedup. GPU kernel time was 16.323 s.
Host-to-device and device-to-host times were 89.118 ms and 261.290 ms.
Explicit device allocations remained 30.4 MiB.

The full sweep had zero bitwise score differences, equal peak Npar (9), and
identical retention for all 174,843 retained pairs. To reproduce, omit
the capture cap in the command above and run the resulting capture with
arguments `64 128 262144 1`.

## Warp and precision comparison

The same BRCA100 million-pair capture was used for both mappings. The table
reports three-run median GPU wall time including setup and transfers. Launches
that have the same number of logical workers isolate changing block size from
changing the work pool size.

| Mapping | Precision | Scratch | Blocks × threads | Workers | GPU wall (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| Thread | FP64 | Global | 64 × 128 | 8,192 | 230.616 |
| Thread | FP64 | Global | 32 × 256 | 8,192 | 227.106 |
| Thread | FP64 | Global | 64 × 256 | 16,384 | 349.114 |
| Warp | FP64 | Global | 256 × 128 | 1,024 | 137.142 |
| Warp | FP64 | Global | 128 × 256 | 1,024 | 137.170 |
| Warp | FP64 | Shared | 256 × 128 | 1,024 | 135.766 |
| Warp | FP64 | Shared | 128 × 256 | 1,024 | 136.108 |
| Warp | FP64 | Shared | 256 × 256 | 2,048 | 135.841 |
| Thread | FP32 | Global | 64 × 128 | 8,192 | 232.080 |
| Warp | FP32 | Shared | 256 × 128 | 1,024 | 57.977 |
| Warp | FP32 | Shared | 128 × 256 | 1,024 | 56.998 |

For this capture, doubling threads per block produced no material speedup for
warp FP64. With the same block count, doubling the number of independent thread
workers was slower. Warp FP64 matched CPU FP64 bit for bit across the sweep.
FP32 kept all threshold decisions on this prefix, but changed the score in
848,778 out of 1,000,000 pairs compared with CPU FP64. The unit tests detected
FP32 retention changes when using cutoffs precisely at or near CPU scores.

### Full resample with warp per pair

The two warp modes used the same full 73,743,244-pair capture, 256 blocks,
128 threads per block, shared scratch, and 262,144 pairs per tile. Each had
one warm-up and one measured pass.

| Warp precision | CPU score (s) | GPU kernel (s) | GPU wall (s) | GPU wall speedup | Different scores | Cutoff changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP64 | 41.675 | 9.427 | 9.830 | 4.24× | 0 | 0 |
| FP32 scores | 41.501 | 3.454 | 3.901 | 10.64× | 62,628,818 | 0 |

Both kept the same 174,843 pairs at the captured cutoff and matched peak
`Npar` (9). FP32's maximum absolute score error was 1.1673e-6. It is a
diagnostic mode because boundary tests found threshold decision changes and
the full resample showed that most weights differ from FP64.

```sh
for precision in fp64 fp32; do
    "$out/apmi_cuda_bench" "$out/brca100-seed1-full.bin" 256 128 262144 1 \
        warp "$precision" shared
done
```

## Eight lanes per pair in FP64

The `subwarp8` mapping lets the CUDA warp's four aligned groups of eight
lanes score separate pairs. Each group has private scratch and uses its own
mask to count and compact observations. The group leader maintains the CPU
split logic and FP64 accumulation order.

The same seed-1 BRCA100 million-pair capture was run three times per launch.
The GPU wall medians include setup and transfers. At equal launch geometry
the 8-lane kernel uses four times as many pair workers. The 64 × 128 subwarp
launch and 256 × 128 full-warp launch both use 1,024 pair workers.

| Lanes per pair | Scratch | Blocks × threads | Pair workers | GPU kernel (ms) | GPU wall (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | Shared | 256 × 128 | 1,024 | 124.800 | 135.543 |
| 8 | Shared | 64 × 128 | 1,024 | 47.407 | 58.486 |
| 8 | Shared | 128 × 128 | 2,048 | 47.086 | 57.602 |
| 8 | Shared | 256 × 128 | 4,096 | 42.434 | 54.258 |
| 8 | Shared | 128 × 64 | 1,024 | 42.150 | 53.210 |
| 32 | Global | 256 × 128 | 1,024 | 125.663 | 136.759 |
| 8 | Global | 64 × 128 | 1,024 | 47.551 | 59.014 |
| 8 | Global | 256 × 128 | 4,096 | 38.418 | 49.739 |

All scores matched the FP64 CPU reference bit for bit and retained the same
2,191 pairs. At 80 observations, shared scratch for the eight-lane mapping
takes 28,160 bytes per 128-thread block. A 256-thread block needs 56,320 bytes
and exceeds the default shared limit, so use global scratch for that size.

```sh
"$out/apmi_cuda_bench" "$out/brca100-seed1.bin" 256 128 262144 3 subwarp8 fp64 global
"$out/apmi_cuda_bench" "$out/brca100-seed1-full.bin" 256 128 262144 1 subwarp8 fp64 global
```

On the complete seed-1 capture of 73,743,244 pairs, the 256 × 128 global
eight-lane launch took 3.418 s including setup and transfers (3.017 s in
the kernel). Its production CPU reference took 41.436 s, a 12.12× scoring
speedup. This was one measured pass after a warm-up. It matched every CPU
score bit for bit, peak `Npar` (9), and all 174,843 retained pairs.

The earlier 32-lane run took 9.830 s in FP64 and 3.901 s with FP32 scores on
the same capture. The eight-lane FP64 run was faster than either in this
experiment. The comparison covers scoring at 80 observations, and does
not measure full workflow time or behavior at other sample counts.

## Comparing eight-lane score precision across resamples

The precision validation uses the same BRCA100 TF cohort, full eligible pair
list, 80% sampling without replacement, and seeds 1 through 100. Both CUDA
modes use eight lanes per pair and FP64 partition decisions. The candidate
uses FP32 for leaf scores, accumulation, and final normalization. The
reference keeps the score in FP64. The standalone CPU benchmark and traced
unit tests serve as the CPU reference checks.

From the repository root in Ubuntu or WSL2:

```sh
make -j8 -C tools/apmi_cuda all capture
make -C tools/apmi_cuda check
out="$PWD/tools/apmi_cuda/build"
make -j6 -C SJARACNe BUILDDIR="$out/cpu-native" TARGETDIR="$out/cpu-bin" all
bash tools/apmi_cuda/precision_sweep.sh "$out/precision-validation" 100
```

The results directory must be new. The sweep keeps rank captures and
retained pairs on the Linux filesystem and writes seed-level metrics
and native replay results to the specified directory. It checks that
the rank-row and source mapping is stable over seeds. It reconstructs
the native adjacency inputs with their original source order and
round-trip weights, and replays K=20 consensus before and after
dynamic DPI. The paired scorer runs FP64 first on each seed. Its
kernel timings compare scoring, and its wall times include the
first-use CUDA context cost for FP64. Neither measures full workflow
runtime.

### BRCA100 result

The eight-lane kernel passed CPU partition-trace and overflow tests in both
precisions. On the 100 paired resamples it evaluated 7,374,324,400 pairs per
precision, with no cutoff changes and identical support counts for all pairs.
Both modes retained 17,575,939 seed-pair events. FP32 changed 6,260,522,351
scores, with a maximum absolute error of 1.2620e-6. Median kernel times per
seed were 2.740 s (FP64) and 1.500 s (FP32), or 1.83× faster for FP32.

| Native comparison | FP64 | FP32 | Edge membership differences |
| --- | ---: | ---: | ---: |
| K=20 consensus before DPI | 122,025 | 122,025 | 0 |
| Network after dynamic DPI | 82,907 | 82,908 | 1 FP32-only |

All pre-DPI weights differed, with a maximum absolute change of 4.6646e-7.
Both native runs used the identical DPI epsilon of 0.12224231542474487.
`ILMN_1651365 → ILMN_2099277` had pre-DPI weights 0.1719846993093167
in FP64 and 0.17198487122853598 in FP32. It survived DPI only in FP32.
These results describe the standalone precision experiment. The standalone
benchmark defaults to `thread fp64 global`. The opt-in workflow backend uses
eight lanes per pair with FP32 scoring and FP64 split decisions.

The run wrote per-seed scoring metrics to `paired-scoring.log` and native
network comparisons to `network/comparison.json` under the results directory.

## Four lanes per pair with FP32 scoring

The `subwarp4` mode groups eight independent four-lane pair workers into
one CUDA warp. It changes the team size. Partition decisions remain FP64,
and score arithmetic uses the same FP32 path as `subwarp8`.

On the one-million-pair BRCA100 prefix, three-run GPU wall medians included
setup and transfers. The 128 × 128 four-lane launch matches the eight-lane
reference's 4,096 pair workers. The 256 × 128 four-lane launch matches the
reference's physical layout and gives it twice as many pair workers.

| Lanes per pair | Scratch | Blocks × threads | Pair workers | GPU kernel (ms) | GPU wall (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Global | 256 × 128 | 4,096 | 20.918 | 31.362 |
| 4 | Global | 64 × 128 | 2,048 | 37.179 | 48.564 |
| 4 | Global | 128 × 128 | 4,096 | 35.082 | 46.890 |
| 4 | Global | 256 × 128 | 8,192 | 35.570 | 48.594 |
| 4 | Global | 256 × 64 | 4,096 | 35.962 | 46.779 |
| 4 | Shared | 256 × 64 | 4,096 | 54.562 | 65.582 |
| 4 | Global | 64 × 256 | 4,096 | 45.844 | 57.342 |

Both mappings retained the same 2,191 pairs as the CPU reference. The four-lane
variant was slower than eight lanes at both matched worker count and matched
physical launch. The lowest four-lane wall time used 256 blocks of 64 threads
and global scratch.

```sh
"$out/apmi_cuda_bench" "$out/brca100-seed1-full.bin" 256 64 262144 3 subwarp4 fp32 global
```

On the full 73,743,244-pair resample, the four-lane median was 2.992 s
including setup and transfers (2.593 s in the kernel), versus 42.620 s
for the single-thread FP64 CPU scorer, a 14.25× speedup. The earlier
eight-lane FP32 result on this capture was 1.893 s and 22.40× versus its
CPU reference. Both GPU modes retained the same 174,843 pairs as the CPU.
Three measured passes after one warm-up were used for both full runs.
Eight lanes remains the faster FP32 mapping at 80 observations.

## Sixteen lanes per pair with FP32 scoring

The `subwarp16` mode gives each physical warp two teams of 16 lanes.
Partition decisions still use FP64 and scoring uses the existing FP32
arithmetic.

The one-million-pair BRCA100 timings are medians of three passes, including
setup and transfers. The 256 × 128 launches have the same physical layout.
The 512 × 128 sixteen-lane launches match the eight-lane reference's 4,096
pair workers.

| Lanes per pair | Scratch | Blocks × threads | Pair workers | GPU kernel (ms) | GPU wall (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | Global | 256 × 128 | 4,096 | 20.986 | 31.937 |
| 16 | Global | 128 × 128 | 1,024 | 26.417 | 37.462 |
| 16 | Global | 256 × 128 | 2,048 | 26.062 | 38.191 |
| 16 | Global | 512 × 128 | 4,096 | 24.613 | 37.059 |
| 16 | Global | 256 × 256 | 4,096 | 26.446 | 37.376 |
| 16 | Shared | 256 × 128 | 2,048 | 26.106 | 36.583 |
| 16 | Shared | 512 × 128 | 4,096 | 24.538 | 34.750 |
| 16 | Shared | 256 × 256 | 4,096 | 26.361 | 37.433 |

All launches retained the same 2,191 pairs as the CPU. The fastest
sixteen-lane launch used 512 blocks of 128 threads and shared scratch.

```sh
"$out/apmi_cuda_bench" "$out/brca100-seed1-full.bin" 512 128 262144 3 subwarp16 fp32 shared
```

On the full 73,743,244-pair BRCA100 resample, the sixteen-lane median
was 2.144 s including setup and transfers (1.739 s in the kernel).
The FP64 CPU scorer took 42.270 s on one thread, a 19.72× speedup.
The earlier eight-lane FP32 run on this capture took 1.893 s, so the
sixteen-lane run took about 13% longer. Both retained the same 174,843
pairs as the CPU. These are three measured passes after one warm-up.
