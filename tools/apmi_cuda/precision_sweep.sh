#!/usr/bin/env bash
# Paired BRCA100 precision validation. Run from Linux or Ubuntu WSL2.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/../.." && pwd)
build="$root/tools/apmi_cuda/build"
results=$(realpath -m -- "${1:-$build/precision-validation}")
seeds=${2:-100}
if [[ $# -gt 2 || ! "$seeds" =~ ^[1-9][0-9]*$ || "$seeds" -lt 20 || "$seeds" -gt 100 ]]; then
    printf '%s\n' 'usage: bash precision_sweep.sh [NEW_RESULTS_DIRECTORY] [SEED_COUNT=100; 20–100]' >&2
    exit 2
fi

capture="$build/apmi_rank_capture.exe"
compare="$build/apmi_precision_compare"
native="$build/cpu-bin/sjaracne.exe"
exp="$root/tests/inputs/BRCA100.exp"
hubs="$root/tests/inputs/BRCA100_TF.txt"
config="$root/SJARACNe/config"
for executable in "$capture" "$compare" "$native"; do
    if [[ ! -x "$executable" ]]; then
        printf 'Missing executable: %s\n' "$executable" >&2
        exit 2
    fi
done

mkdir -- "$results"
scratch=$(mktemp -d /tmp/sjaracne-precision.XXXXXX)
printf 'out=%s\nscratch=%s\n' "$results" "$scratch" | tee "$results/run-paths.txt"
mkdir -p "$scratch/pairs/fp64" "$scratch/pairs/fp32" "$results/capture"
capture_pid=
trap 'if [[ -n "$capture_pid" ]]; then kill "$capture_pid" 2>/dev/null || true; wait "$capture_pid" 2>/dev/null || true; fi' EXIT

capture_seed() {
    local seed=$1 slot=$2
    SJARACNE_APMI_CAPTURE="$scratch/capture-$slot.bin" \
    SJARACNE_APMI_CAPTURE_MAP="$scratch/map-$slot.tsv" \
        "$capture" -i "$exp" -s "$hubs" -l "$hubs" -H "$config" -S "$seed" \
        -u '80%' -N 40 -M pchip -p 0.001 --raw-mi -o "$scratch/unused.adj" \
        > "$results/capture/$seed.log" 2>&1
}

# Keep just two captures on the Linux filesystem and overlap the next native
# rank capture with the current GPU comparison.
unset SJARACNE_APMI_CAPTURE_PAIRS
capture_seed 1 1
cp -- "$scratch/map-1.tsv" "$results/row-map.tsv"
for (( seed=1; seed<=seeds; ++seed )); do
    slot=$(( seed % 2 ))
    if (( seed < seeds )); then
        capture_seed "$(( seed + 1 ))" "$(( 1 - slot ))" &
        capture_pid=$!
    fi
    if ! cmp -s -- "$scratch/map-$slot.tsv" "$results/row-map.tsv"; then
        printf 'Seed %d has a different rank-row or source mapping.\n' "$seed" >&2
        exit 1
    fi
    stats=$("$compare" "$scratch/capture-$slot.bin" \
        "$scratch/pairs/fp64/$seed.tsv" "$scratch/pairs/fp32/$seed.tsv" 256 128 262144)
    printf 'seed=%d %s\n' "$seed" "$stats" | tee -a "$results/paired-scoring.log"
    rm -f -- "$scratch/capture-$slot.bin" "$scratch/map-$slot.tsv"
    if [[ -n "$capture_pid" ]]; then
        wait "$capture_pid"
        capture_pid=
    fi
done

python3 "$root/tools/apmi_cuda/precision_network.py" --row-map "$results/row-map.tsv" \
    --pairs-dir "$scratch/pairs" --output "$results/network" --native "$native" \
    --expression "$exp" --hubs "$hubs" --config "$config" --seeds "$seeds" \
    | tee "$results/native-network.log"
