#!/usr/bin/env bash
set -euo pipefail
unset DW_DISABLE_PSF_CACHE
gpu=$(realpath "$1")
cpu=$(realpath "${2:-$1}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -O2 "$(dirname "$0")/cuda_check.c" -ltiff -lm -o "$tmp/check"
cd "$tmp"
./check
for q in 0 1 2; do
    args=(--iter 12 --float --threads 2 --verbose 0 --bq "$q" image.tif psf.tif)
    "$cpu" --method shb --out "cpu$q.tif" "${args[@]}"
    "$gpu" --method shbcuda --out "gpu$q.tif" "${args[@]}"
    printf 'bq=%s ' "$q"
    ./check "cpu$q.tif" "gpu$q.tif"
done
# Upstream returns the preceding update; compare like with like.
"$gpu" --method shbcuda --cuda-latest --iter 11 --float --threads 2 --verbose 0 --bq 2 --out latest.tif image.tif psf.tif
./check cpu2.tif latest.tif
"$gpu" --method shbcuda --tilesize 0 --iter 12 --float --threads 2 --verbose 0 --bq 2 --out full.tif image.tif psf.tif
./check gpu2.tif full.tif
# Odd width forces different padded shapes. Compare matching tiled CPU/GPU runs.
args=(--iter 12 --float --threads 2 --verbose 0 --bq 1 --tilesize 40 --tilepad 5 image.tif psf.tif)
"$cpu" --method shb --out tiled_cpu.tif "${args[@]}"
"$gpu" --method shbcuda --out tiled_gpu.tif "${args[@]}"
./check tiled_cpu.tif tiled_gpu.tif
test "$(grep -c 'cuFFT plans: created' tiled_gpu.tif.log.txt)" -ge 2
test "$(grep -c 'boundary weights: CUDA' tiled_gpu.tif.log.txt)" -eq 4
test "$(grep -c 'PSF cache: hit' tiled_gpu.tif.log.txt)" -eq 2
test "$(grep -c 'PSF cache: miss' tiled_gpu.tif.log.txt)" -eq 2
DW_DISABLE_PSF_CACHE=1 "$gpu" --method shbcuda --out uncached.tif "${args[@]}"
test "$(grep -c 'PSF cache: miss' uncached.tif.log.txt)" -eq 4
./check tiled_gpu.tif uncached.tif
if ./check image.tif cpu2.tif >/dev/null 2>&1; then echo "No change from input"; exit 1; fi
