#!/usr/bin/env bash
# Compare terminal output with a pre-step snapshot, not another backend
# that could share the same off-by-one bug. Use only synthetic images.
set -euo pipefail
exe=$(realpath "$1")
shift
if (( !$# )); then set -- shb; fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -O2 "$(dirname "$0")/cuda_check.c" -ltiff -lm -o "$tmp/check"
cd "$tmp"
./check
for method in "$@"; do
    mkdir "$method"
    (
        cd "$method"
        args=(--method "$method" --threads 2 --noplan --verbose 0 --float
              --bq 2 ../image.tif ../psf.tif)
        # At the start of step N+1, the current buffer holds update N.
        "$exe" --iter 51 --iterdump --out trace.tif "${args[@]}"
        for n in 1 2 3 4 50; do
            "$exe" --iter "$n" --out "final$n.tif" "${args[@]}"
            ../check "final$n.tif" "$(printf 'itd%05d.tif' "$n")" | grep -Fx 'relative L2: 0'
        done
        echo "$method: terminal updates 1, 2, 3, 4 and 50 verified"
    )
done
