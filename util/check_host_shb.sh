#!/usr/bin/env bash
# Compare two CLI builds on identical synthetic inputs, never user images.
set -euo pipefail
old=$(realpath "$1")
new=$(realpath "$2")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -O2 "$(dirname "$0")/cuda_check.c" -ltiff -lm -o "$tmp/check"
cd "$tmp"
./check
count=0
compare() {
    local args=(--method shb --threads 1 --noplan --verbose 0 --float "$@" image.tif psf.tif)
    "$old" --out "old$count.tif" "${args[@]}"
    "$new" --out "new$count.tif" "${args[@]}"
    cmp "old$count.tif" "new$count.tif"
    count=$((count+1))
}
for q in 0 1 2; do
    for n in 3 4; do
        compare --bq "$q" --iter "$n"
        compare --bq "$q" --iter "$n" --start_id
        compare --bq "$q" --iter "$n" --start_lp
    done
done
# Compare early exits as well as a convergence run hitting its hard cap.
compare --abserror 1e20 --maxiter 5
compare --relerror 0.02 --maxiter 5
compare --abserror 0 --maxiter 4 --mse
compare --iter 3 --bq 2 --no-inplace
compare --iter 3 --bq 1 --tilesize 40 --tilepad 5
compare --iter 4 --bq 2 --tilesize 40 --tilepad 5 --start_id
# Diagnostic mode writes fixed names, including the final numbered estimate.
mkdir before after
args=(--method shb --threads 1 --noplan --verbose 0 --float --iter 3 --bq 2
      --iterdump --fulldump --out result.tif "$tmp/image.tif" "$tmp/psf.tif")
(cd before && "$old" "${args[@]}")
(cd after && "$new" "${args[@]}")
test -s before/itd00003.tif
test -s before/fulldump.tif
test -s before/fullPSF.tif
for f in before/*.tif; do
    cmp "$f" "after/${f##*/}"
    count=$((count+1))
done
echo "CPU SHB: $count byte-identical TIFF results including diagnostics"
