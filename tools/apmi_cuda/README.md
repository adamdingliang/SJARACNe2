# Standalone CUDA AP-MI benchmark

This experiment compares one independent CUDA thread per pair with one warp
per pair. Each worker owns one scratch slot and reuses it for its grid-stride
assignments. In the warp mapping, lanes count quadrants and pack observations
cooperatively, while lane zero evaluates splits and accumulates MI in CPU
order. The runner uploads a resample's CPU rank cache once and streams bounded
tiles of pair IDs and results. It links the production CPU estimator from
`SJARACNe/src/apmi.cpp` for comparison. The native AP-MI capture and trace hooks
compile only into the experiment's separate binaries.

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

The optional arguments after the repeat count are `thread|warp`, `fp64|fp32`,
and `global|shared`. The default is `thread fp64 global`. The warp mapping needs
a block size divisible by 32. It supports global scratch and dynamic shared
scratch when the workspace fits the device's default per-block limit.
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
