# Standalone CUDA AP-MI benchmark

This experiment scores each pair on one independent CUDA thread. Each launched
thread owns one scratch slot in device memory and reuses it for its grid-stride
assignments. The runner uploads a resample's CPU rank cache once and streams
bounded tiles of pair IDs and results. It links the production CPU estimator
from `SJARACNe/src/apmi.cpp` for comparison. The native AP-MI capture and trace
hooks compile only into the experiment's separate binaries.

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
The kernel compiles FP64 arithmetic without fast math or contraction and emits
native GPU code for that architecture.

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

Each configuration warms both paths once, validates the output, and then
reports measured runs and their median. CPU time is serial AP-MI scoring with
the production workspace. GPU wall time includes host validation and device
setup, transfers, kernel execution, and teardown. Explicit device bytes cover
the rank, workspace, pair, and result buffers. Input capture and downstream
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
