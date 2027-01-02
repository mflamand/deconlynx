#!/usr/bin/env bash
# Use a private temporary directory: VkFFT may cache plans in the cwd.
set -euo pipefail
exe=$(realpath "$1")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -O2 "$(dirname "$0")/cuda_check.c" -ltiff -lm -o "$tmp/check"
cd "$tmp"
./check
common=(--float --threads 2 --noplan --verbose 0 --bq 2 image.tif psf.tif)
unset DW_DISABLE_CL_REUSE DW_DISABLE_OPENCL DW_DISABLE_CUDA
run() {
    local name=$1
    shift
    "$exe" --out "$tmp/$name.tif" "$@" "${common[@]}"
    test -s "$name.tif"
}
run zero --method shb --iter 0
for method in shbcl2 shbcl; do
    run "$method-zero" --method "$method" --iter 0
    cmp zero.tif "$method-zero.tif"
    for n in 1 2 3 4; do
        run "$method$n" --method "$method" --iter "$n"
        grep -Eq "^Iteration +$n/" "$method$n.tif.log.txt"
    done
    run "$method-stop" --method "$method" --abserror 1e10 --maxiter 4
    cmp "$method-stop.tif" "${method}1.tif"
    run "$method-tile" --method "$method" --iter 3 --tilesize 40 --tilepad 5
    test "$(grep -c '^Iteration *3/' "$method-tile.tif.log.txt")" -eq 4
    grep -q '^OpenCL plan: reused' "$method-tile.tif.log.txt"
    DW_DISABLE_CL_REUSE=1 run "$method-rebuild" --method "$method" --iter 3 --tilesize 40 --tilepad 5
    test "$(grep -c '^OpenCL plan: created' "$method-rebuild.tif.log.txt")" -eq 4
    cmp "$method-tile.tif" "$method-rebuild.tif"
    run "$method-trace" --method "$method" --iter 3 --tsv "$method.tsv"
    test "$(wc -l < "$method.tsv")" -eq 4
    cmp "$method-trace.tif" "${method}3.tif"
    run "$method-mse" --method "$method" --iter 3 --mse
    grep -q 'fMSE=' "$method-mse.tif.log.txt"
    cmp "$method-mse.tif" "${method}3.tif"
done
export DW_DISABLE_CUDA=1
for n in 1 2 3; do
    run "latest$n" --gpu --cldevice 0 --cuda-latest --iter "$n"
    cmp "latest$n.tif" "shbcl2$((n+1)).tif"
done
export DW_DISABLE_OPENCL=1
run fallback --gpu --cuda-latest --iter 3
run cpu --method shb --iter 4
cmp fallback.tif cpu.tif
