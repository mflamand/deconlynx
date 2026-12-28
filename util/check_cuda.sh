#!/usr/bin/env bash
set -euo pipefail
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
if ./check image.tif cpu2.tif >/dev/null 2>&1; then echo "No change from input"; exit 1; fi
