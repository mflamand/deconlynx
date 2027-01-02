#!/usr/bin/env bash
set -euo pipefail
unset DW_DISABLE_PSF_CACHE DW_DISABLE_TILE_CACHE DW_DISABLE_WEIGHT_CACHE
unset DW_DISABLE_CUDA DW_DISABLE_OPENCL DW_DISABLE_CUDA_PSF DW_DISABLE_CUDA_INIT
unset DW_DISABLE_CUDA_CROP
unset DW_DISABLE_CUDA_ASSEMBLY
unset DW_DISABLE_CUDA_GLOBAL_BG DW_CUDA_GLOBAL_INIT
unset DW_CUDA_WORK_BUFFER DW_CUDA_WEIGHTS
unset DW_CUDA_PSF_SPECTRUM
gpu=$(realpath "$1")
cpu=$(realpath "${2:-$1}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -O2 "$(dirname "$0")/cuda_check.c" -ltiff -lm -o "$tmp/check"
cd "$tmp"
# Keep the cold-cache assertions independent of the user's previous runs.
export DW_CUDA_FFT_CACHE="$tmp/fft-cache"
./check
# Force a real packed stream, not just the bounded host fallback. Use
# the same grid on both sides so byte comparison includes all voxels.
# Compare planned bytes to independent allocation sizes, including cached
# tiles. Only the packed representation keeps minima and offsets on device.
check_weight_bytes() {
    awk '/^CUDA weights:/ {mode=$3; bytes=$4; pending=1}
         /^CUDA weight accounting:/ {
             groups=int(($5/4+127)/128)
             if (!pending || bytes != $11 || $7 != groups*144+8) exit 1
             if (mode=="dense" && ($9 != 0 || bytes != $5)) exit 1
             if (mode=="streamed" && ($9 != 0 || bytes != $7)) exit 1
             if (mode=="packed" && ($9 != groups*8+4 || bytes < $9+4)) exit 1
             pending=0; seen++
         }
         END {if (pending || !seen) exit 1}' "$1"
}
for storage in separate shared; do
    for weights in dense packed; do
        file="wide-$storage-$weights.tif"
        DW_CUDA_WORK_BUFFER=$storage DW_CUDA_WEIGHTS=$weights "$gpu" --method shbcuda \
            --cuda-latest --iter 3 --float --threads 2 --verbose 0 --bq 2 --out "$file" wide.tif psf.tif
        grep -q "^CUDA weights: $weights " "$file.log.txt"
        check_weight_bytes "$file.log.txt"
    done
    cmp "wide-$storage-dense.tif" "wide-$storage-packed.tif"
done
# Same FFT grid, different PSF storage: all output bits must survive.
wide=(--method shbcuda --cuda-latest --iter 3 --float --threads 2 --verbose 0 --bq 2 wide.tif psf.tif)
DW_CUDA_PSF_SPECTRUM=packed "$gpu" --out spectrum.tif "${wide[@]}"
grep -q '^CUDA PSF spectrum: packed ' spectrum.tif.log.txt
check_weight_bytes spectrum.tif.log.txt
grep -q '^CUDA execution: .* tiles 1 overlap 0 output direct .* work shared weights packed PSF packed$' spectrum.tif.log.txt
# The encoded size includes its index and guard. The base already contains
# scratch and the working spectrum, so neither may be added a second time.
awk '/^CUDA spectrum selection: .* fit$/ {psf=$6; weights=$8; total=$10; cap=$12}
     /^CUDA PSF accounting:/ {
         if (!psf || $7 != psf || $5 <= $7 || $5-$7 != $9 ||
             $11 + psf + weights != total || total+0 > cap+0) exit 1
         seen++
     }
     END {if (!seen) exit 1}' spectrum.tif.log.txt
cmp wide-shared-packed.tif spectrum.tif
DW_CUDA_PSF_SPECTRUM=packed "$gpu" --cuda-fft-auto --out spectrum-auto.tif "${wide[@]}"
grep -q '^CUDA spectrum timing:' spectrum-auto.tif.log.txt
grep -q '^CUDA FFT resident spectrum:' spectrum-auto.tif.log.txt
# Explicit separate storage must not be overridden by a packed probe.
DW_CUDA_PSF_SPECTRUM=packed DW_CUDA_WORK_BUFFER=separate "$gpu" --out ordinary.tif "${wide[@]}"
grep -q '^CUDA packed spectrum unavailable' ordinary.tif.log.txt
cmp wide-separate-dense.tif ordinary.tif
for q in 0 1 2; do
    args=(--iter 12 --float --threads 2 --verbose 0 --bq "$q" image.tif psf.tif)
    "$cpu" --method shb --out "cpu$q.tif" "${args[@]}"
    "$gpu" --method shbcuda --out "gpu$q.tif" "${args[@]}"
    grep -q '^PSF transform: cuFFT' "gpu$q.tif.log.txt"
    grep -q '^SHB initialization: CUDA flat' "gpu$q.tif.log.txt"
    # Fixed-grid auto prefers separate when both fit. Compare the shared
    # real/spectrum path for BQ 0, 1 and 2, including odd real strides.
    grep -q '^CUDA work buffer: separate; saved 0 bytes' "gpu$q.tif.log.txt"
    DW_CUDA_WORK_BUFFER=shared "$gpu" --method shbcuda --out "compact$q.tif" "${args[@]}"
    awk '/^job:/ {n=substr($3,2)+0}
         /^CUDA work buffer: shared;/ {if(n<=0 || $6!=4*n) exit 1; ok++}
         END {if(ok!=1) exit 1}' "compact$q.tif.log.txt"
    ./check "gpu$q.tif" "compact$q.tif"
    # A crop changes addresses, not arithmetic. Require exact voxel equality
    # against full readback for contiguous, partially and fully padded grids.
    DW_DISABLE_CUDA_CROP=1 "$gpu" --method shbcuda --out "padded$q.tif" "${args[@]}"
    grep -q '^CUDA final readback: cropped 175760 bytes' "gpu$q.tif.log.txt"
    grep -q '^CUDA final readback: padded ' "padded$q.tif.log.txt"
    ./check "padded$q.tif" "gpu$q.tif" | grep -Fx 'relative L2: 0'
    printf 'bq=%s ' "$q"
    ./check "cpu$q.tif" "gpu$q.tif"
done
# One historical pass returns the initial estimate. The latest convention
# returns update one. Exercise the deferred output and diagnostic buffers.
args=(--method shbcuda --iter 1 --float --threads 2 --verbose 0 --bq 2 image.tif psf.tif)
for mode in previous latest; do
    extra=()
    if [[ $mode == latest ]]; then extra=(--cuda-latest --tsv trace.tsv); fi
    "$gpu" --out "$mode-flat.tif" "${extra[@]}" "${args[@]}"
    DW_DISABLE_CUDA_INIT=1 "$gpu" --out "$mode-host.tif" "${extra[@]}" "${args[@]}"
    grep -q '^SHB initialization: host upload' "$mode-host.tif.log.txt"
    ./check "$mode-host.tif" "$mode-flat.tif"
done
for mode in id lp; do
    "$gpu" "--start_$mode" --out "$mode.tif" "${args[@]}"
    grep -q '^SHB initialization: host upload' "$mode.tif.log.txt"
done
# Change only PSF preparation. Padding, SHB iterations and device stay fixed.
args=(--method shbcuda --iter 12 --float --threads 2 --verbose 0 --bq 2 image.tif tied.tif)
"$gpu" --out tie_gpu.tif "${args[@]}"
DW_DISABLE_CUDA_PSF=1 "$gpu" --out tie_host.tif "${args[@]}"
grep -q '^PSF transform: cuFFT' tie_gpu.tif.log.txt
grep -q '^PSF transform: FFTW' tie_host.tif.log.txt
./check tie_host.tif tie_gpu.tif
# Upstream returns the preceding update; compare like with like.
"$gpu" --method shbcuda --cuda-latest --iter 11 --float --threads 2 --verbose 0 --bq 2 --out latest.tif image.tif psf.tif
./check cpu2.tif latest.tif
# Profiling must not change the selected iterate or leak into normal logs.
! grep -q '^PROFILE ' latest.tif.log.txt || exit 1
"$gpu" --method shbcuda --cuda-profile --cuda-latest --iter 11 --float --threads 2 --verbose 0 --bq 2 --out profiled.tif image.tif psf.tif
grep -q '^PROFILE steps 11$' profiled.tif.log.txt
grep -q '^PROFILE gpu forward ' profiled.tif.log.txt
grep -q '^PROFILE host readback ' profiled.tif.log.txt
./check latest.tif profiled.tif
# Full diagnostics must still expose the padded grid and the same final ROI.
"$gpu" --method shbcuda --cuda-latest --iter 11 --float --threads 2 --verbose 0 --bq 2 --fulldump --out dump.tif image.tif psf.tif
test -s fulldump.tif
grep -q '^CUDA final readback: padded ' dump.tif.log.txt
./check latest.tif dump.tif
# Eleven latest updates must match twelve historical passes on every route.
auto=(--gpu --cuda-latest --iter 11 --float --threads 2 --verbose 0 --bq 2 image.tif psf.tif)
"$gpu" --out auto.tif "${auto[@]}"
grep -q '^method: .*CUDA' auto.tif.log.txt
./check cpu2.tif auto.tif
DW_DISABLE_CUDA=1 "$gpu" --out secondary.tif "${auto[@]}"
grep -Eq '^method: Scaled Heavy Ball (\(SHB\)|\+ OpenCL)' secondary.tif.log.txt
./check cpu2.tif secondary.tif
DW_DISABLE_CUDA=1 DW_DISABLE_OPENCL=1 "$gpu" --out fallback.tif "${auto[@]}"
grep -Fq 'method: Scaled Heavy Ball (SHB)' fallback.tif.log.txt
./check cpu2.tif fallback.tif
"$gpu" --method shbcuda --tilesize 0 --iter 12 --float --threads 2 --verbose 0 --bq 2 --out full.tif image.tif psf.tif
./check gpu2.tif full.tif
# Odd width forces different padded shapes. Compare matching tiled CPU/GPU runs.
args=(--iter 12 --float --threads 2 --verbose 0 --bq 1 --tilesize 40 --tilepad 5 image.tif psf.tif)
"$cpu" --method shb --out tiled_cpu.tif "${args[@]}"
"$gpu" --method shbcuda --out tiled_gpu.tif "${args[@]}"
./check tiled_cpu.tif tiled_gpu.tif
# The only zero is in the last tile. Automatic bg must match an explicit
# post-offset value, independent of assembly strategy or tile order.
vary=(--method shbcuda --iter 12 --float --threads 2 --verbose 0 --bq 1 --tilesize 40 --tilepad 5 varying.tif psf.tif)
"$gpu" --out global.tif --offset 3 "${vary[@]}"
grep -q '^tiling, padding: 5$' global.tif.log.txt
test "$(grep -c '^CUDA global PSF:' global.tif.log.txt)" -eq 1
if grep -q '^CUDA global flat start:' global.tif.log.txt; then exit 1; fi
# A global start must not depend on whether background is explicit.
DW_CUDA_GLOBAL_INIT=1 "$gpu" --out seed.tif --offset 3 "${vary[@]}"
DW_CUDA_GLOBAL_INIT=1 "$gpu" --out seedfixed.tif --bg 3 --offset 3 "${vary[@]}"
test "$(grep -c '^CUDA global flat start:' seed.tif.log.txt)" -eq 1
./check seed.tif seedfixed.tif | grep -Fx 'relative L2: 0'
# A constant image has a known flat start: sum(input+offset) / CPU FFT volume.
DW_CUDA_GLOBAL_INIT=1 "$gpu" --method shbcuda --tilesize 40 --bq 2 --offset 3 --iter 2 --float --verbose 0 --threads 2 --out defaultpad.tif constant.tif psf.tif
grep -q '^tiling, padding: 192$' defaultpad.tif.log.txt
awk '/^CUDA global PSF:/ {split($4,d,"x"); v=(64+d[1])*(51+d[2])*(12+d[3])}
     /^CUDA global flat start:/ {e=$5-13*65*52*13/v; if(e*e>1e-9) exit 1; n++}
     END {if(n!=1) exit 1}' defaultpad.tif.log.txt
test "$(grep -c '^CUDA global background: 3 (offset 3)' global.tif.log.txt)" -eq 1
if grep -q '^Setting the background level' global.tif.log.txt; then exit 1; fi
"$gpu" --out fixed.tif --offset 3 --bg 3 "${vary[@]}"
if grep -q '^CUDA global background:' fixed.tif.log.txt; then exit 1; fi
./check fixed.tif global.tif | grep -Fx 'relative L2: 0'
DW_DISABLE_CUDA_ASSEMBLY=1 "$gpu" --out floor.tif --offset 0 "${vary[@]}"
"$gpu" --out fixed_floor.tif --offset 0 --bg 0.01 "${vary[@]}"
./check fixed_floor.tif floor.tif | grep -Fx 'relative L2: 0'
DW_DISABLE_CUDA_GLOBAL_BG=1 "$gpu" --out local.tif --offset 3 "${vary[@]}"
test "$(grep -c '^Setting the background level' local.tif.log.txt)" -eq 4
test "$(grep -c '^Setting the background level' tiled_cpu.tif.log.txt)" -eq 4
test "$(grep -c 'cuFFT plans: created' tiled_gpu.tif.log.txt)" -ge 2
# A cache hit must not allocate another workspace. Check the size even
# when a transform needs no external scratch on this GPU.
awk '/^Shared cuFFT workspace:/ {
    sub(/,$/,"",$7); sub(/\)$/,"",$9);
    if ($4+0 != ($7+0 > $9+0 ? $7+0 : $9+0)) exit 1;
    areas++
} /^cuFFT plans: created/ { plans++ }
END { if (!areas || areas != plans) exit 1 }' tiled_gpu.tif.log.txt
test "$(grep -c 'boundary weights: CUDA' tiled_gpu.tif.log.txt)" -eq 4
test "$(grep -c 'PSF cache: hit' tiled_gpu.tif.log.txt)" -eq 2
test "$(grep -c '^SHB initialization: CUDA flat' tiled_gpu.tif.log.txt)" -eq 4
grep -q '^CUDA tile assembly: resident' tiled_gpu.tif.log.txt
test "$(grep -c '^CUDA execution: .* tiles 4 overlap .* output resident ' tiled_gpu.tif.log.txt)" -eq 4
# One image accumulator survives the multiple FFT grids checked above.
test "$(grep -c '^CUDA assembly allocation:' tiled_gpu.tif.log.txt)" -eq 1
# The allocation log reports actual bytes; the global plan must include
# them once, alongside the largest tile rather than the sum of all tiles.
awk '/^CUDA assembly allocation:/ {allocated=$4}
     /^CUDA global plan:/ {
         if (!allocated || allocated != $7 || $5+$7 != $9 || $9+0 > $11+0) exit 1
         seen++
     }
     END {if (seen!=1) exit 1}' tiled_gpu.tif.log.txt
test "$(grep -c '^CUDA final readback: resident tile' tiled_gpu.tif.log.txt)" -eq 4
DW_DISABLE_CUDA_ASSEMBLY=1 "$gpu" --method shbcuda --out disk.tif "${args[@]}"
grep -q '^CUDA tile assembly: disk' disk.tif.log.txt
test "$(grep -c '^CUDA execution: .* tiles 4 overlap .* output disk ' disk.tif.log.txt)" -eq 4
if grep -q '^CUDA assembly allocation:' disk.tif.log.txt; then exit 1; fi
test "$(grep -c '^CUDA final readback: cropped ' disk.tif.log.txt)" -eq 4
./check disk.tif tiled_gpu.tif | grep -Fx 'relative L2: 0'
DW_DISABLE_CUDA_CROP=1 "$gpu" --method shbcuda --out tiled_padded.tif "${args[@]}"
./check tiled_padded.tif tiled_gpu.tif | grep -Fx 'relative L2: 0'
DW_DISABLE_CUDA_INIT=1 "$gpu" --method shbcuda --out tiled_host_init.tif "${args[@]}"
./check tiled_host_init.tif tiled_gpu.tif
test "$(grep -c '^PSF transform: cuFFT' tiled_gpu.tif.log.txt)" -eq 2
# Two distinct edge shapes, each used twice. Do not assert a specific
# winner: trial timing varies by device and padding changes the SHB domain.
"$gpu" --method shbcuda --cuda-fft-auto --out tuned.tif "${args[@]}"
test "$(grep -c '^CUDA FFT selected:' tuned.tif.log.txt)" -eq 2
# The assembly preflight now chooses each shape before the first iteration.
test "$(grep -c '^CUDA FFT cache hit:' tuned.tif.log.txt)" -eq 4
test "$(grep -c '^CUDA FFT trial:' tuned.tif.log.txt)" -ge 4
./check tuned.tif tuned.tif # Validate shape, finite pixels and nonzero norm.
# Explicit tiling must not enter layout search or change BQ1 depth.
if grep -q '^CUDA joint trial:' tuned.tif.log.txt; then exit 1; fi
awk '/^CUDA FFT trial:/ {split($4,d,"x"); if(d[3]!=17) exit 1}' tuned.tif.log.txt
# Both layouts fit. Never tune a split once the whole image fits.
"$gpu" --method shbcuda --cuda-fft-auto --tilepad 5 --bq 2 --iter 12 --float --threads 2 --verbose 0 --out joint.tif image.tif psf.tif
test "$(grep -c '^CUDA joint trial:' joint.tif.log.txt)" -eq 1
grep -q '^CUDA joint trial: 1 tile(s)' joint.tif.log.txt
grep -q '^CUDA execution: .* tiles 1 overlap 0 output direct ' joint.tif.log.txt
grep -q '^CUDA auto: .*; 1 tile(s), .*padding 0$' joint.tif.log.txt
grep -q '^CUDA free .* (7% reserved)' joint.tif.log.txt
test "$(grep -c '^CUDA FFT cache hit:' joint.tif.log.txt)" -eq "$(grep -c '^job:' joint.tif.log.txt)"
./check joint.tif joint.tif
# Start a new process. A disk hit still checks current cuFFT workspace.
"$gpu" --method shbcuda --cuda-fft-auto --tilepad 5 --bq 2 --iter 12 --float --threads 2 --verbose 0 --out warm.tif image.tif psf.tif
grep -q '^CUDA FFT disk hit:' warm.tif.log.txt
if grep -q '^CUDA FFT trial:' warm.tif.log.txt; then exit 1; fi
./check joint.tif warm.tif
grep -q '^CUDA FFT trial: .*work=separate' joint.tif.log.txt
grep -q '^CUDA FFT trial: .*work=shared' joint.tif.log.txt
test "$(grep '^CUDA work buffer:' joint.tif.log.txt)" = "$(grep '^CUDA work buffer:' warm.tif.log.txt)"
# Each policy has its own record. A forced mode must not inherit auto.
for mode in separate shared; do
    for pass in cold warm; do
        file="$mode-$pass.tif"
        DW_CUDA_WORK_BUFFER=$mode "$gpu" --method shbcuda --cuda-fft-auto --tilepad 5 --bq 2 --iter 12 --float --threads 2 --verbose 0 --out "$file" image.tif psf.tif
        grep -q "^CUDA work buffer: $mode;" "$file.log.txt"
    done
    grep -q '^CUDA FFT trial:' "$mode-cold.tif.log.txt"
    grep -q "^CUDA FFT disk hit: .*work=$mode" "$mode-warm.tif.log.txt"
    ./check "$mode-cold.tif" "$mode-warm.tif"
done
# Corrupt only the temporary test cache. Invalid records must be replaced.
for record in "$DW_CUDA_FFT_CACHE"/*.txt; do printf 'bad\n' > "$record"; done
"$gpu" --method shbcuda --cuda-fft-auto --tilepad 5 --bq 2 --iter 12 --float --threads 2 --verbose 0 --out repair.tif image.tif psf.tif
grep -q '^CUDA FFT trial:' repair.tif.log.txt
grep -q '^CUDA FFT disk cache: saved' repair.tif.log.txt
# A periodic convolution must keep the original grid, even when requested.
"$gpu" --method shbcuda --cuda-fft-auto --bq 0 --iter 12 --float --threads 2 --verbose 0 --out periodic.tif image.tif psf.tif
if grep -q '^CUDA FFT' periodic.tif.log.txt; then exit 1; fi
./check gpu0.tif periodic.tif
test "$(grep -c 'PSF cache: miss' tiled_gpu.tif.log.txt)" -eq 2
test "$(grep -c 'Tile buffers: reused; weight cache: hit' tiled_gpu.tif.log.txt)" -eq 2
test "$(grep -c 'Tile buffers: allocated; weight cache: miss' tiled_gpu.tif.log.txt)" -eq 2
DW_DISABLE_PSF_CACHE=1 "$gpu" --method shbcuda --out uncached.tif "${args[@]}"
test "$(grep -c 'PSF cache: miss' uncached.tif.log.txt)" -eq 4
test "$(grep -c 'weight cache: miss' uncached.tif.log.txt)" -eq 4
./check tiled_gpu.tif uncached.tif
DW_DISABLE_WEIGHT_CACHE=1 "$gpu" --method shbcuda --out fresh.tif "${args[@]}"
test "$(grep -c 'Tile buffers: reused; weight cache: miss' fresh.tif.log.txt)" -eq 2
./check tiled_gpu.tif fresh.tif
# Odd update counts swap the iterate pointers before the next tile starts.
for q in 0 2; do
    args=(--method shbcuda --cuda-latest --iter 11 --float --threads 2 --verbose 0 --bq "$q" --tilesize 40 --tilepad 5 image.tif psf.tif)
    "$gpu" --out "reuse$q.tif" "${args[@]}"
    # An odd update count swaps current and previous. On the next tile,
    # the host seed must upload to the current owner, not always estimate A.
    "$gpu" --start_id --out "seed$q.tif" "${args[@]}"
    DW_DISABLE_TILE_CACHE=1 "$gpu" --start_id --out "freshseed$q.tif" "${args[@]}"
    test "$(grep -c '^SHB initialization: host upload' "seed$q.tif.log.txt")" -eq 4
    test "$(grep -c '^Tile buffers: reused' "seed$q.tif.log.txt")" -eq 2
    ./check "freshseed$q.tif" "seed$q.tif" | grep -Fx 'relative L2: 0'
    DW_CUDA_WORK_BUFFER=shared "$gpu" --out "alias$q.tif" "${args[@]}"
    test "$(grep -c '^CUDA work buffer: shared;' "alias$q.tif.log.txt")" -eq 4
    test "$(grep -c '^Tile buffers: reused' "alias$q.tif.log.txt")" -eq 2
    ./check "reuse$q.tif" "alias$q.tif"
    # Partial blocks, in-place row strides and a reused tile must preserve
    # every FP32 result. BQ 0 never allocates weights, even if forced.
    DW_CUDA_WEIGHTS=packed DW_CUDA_WORK_BUFFER=shared "$gpu" --out "packed$q.tif" "${args[@]}"
    ./check "alias$q.tif" "packed$q.tif" | grep -Fx 'relative L2: 0'
    if [ "$q" = 0 ]; then
        if grep -q '^CUDA weights:' packed0.tif.log.txt; then exit 1; fi
        test "$(grep -c '^CUDA execution: .* weights off PSF dense$' packed0.tif.log.txt)" -eq 4
    else
        test "$(grep -Ec '^CUDA weights: (packed|streamed) ' packed2.tif.log.txt)" -eq 4
        check_weight_bytes packed2.tif.log.txt
        test "$(grep -c 'weight cache: hit' packed2.tif.log.txt)" -eq 2
        DW_CUDA_WEIGHTS=packed DW_CUDA_WORK_BUFFER=shared DW_DISABLE_WEIGHT_CACHE=1 "$gpu" --out repack.tif "${args[@]}"
        ./check packed2.tif repack.tif | grep -Fx 'relative L2: 0'
    fi
    DW_DISABLE_CUDA_ASSEMBLY=1 "$gpu" --out "disk$q.tif" "${args[@]}"
    ./check "reuse$q.tif" "disk$q.tif" | grep -Fx 'relative L2: 0'
    DW_DISABLE_TILE_CACHE=1 "$gpu" --out "new$q.tif" "${args[@]}"
    test "$(grep -c 'Tile buffers: reused' "reuse$q.tif.log.txt")" -eq 2
    test "$(grep -c 'Tile buffers: allocated' "new$q.tif.log.txt")" -eq 4
    # Replacing a tile must not replace a compatible FFT pair or its scratch.
    # Compare the event sequence as well as checking each allocation size.
    for run in reuse new; do
        awk '/^Shared cuFFT workspace:/ {
                 fw=$7+0; inv=$9+0
                 if ($4+0 != (fw>inv ? fw : inv)) bad=1
                 scratch++; print
             }
             /^cuFFT plans: created/ { created++; print }
             /^cuFFT plans: reused/ { reused++; print }
             END { if (bad || !scratch || scratch!=created || reused<2 ||
                       created+reused!=4) exit 1 }' "$run$q.tif.log.txt" > "$run.events"
    done
    cmp reuse.events new.events
    ./check "reuse$q.tif" "new$q.tif"
done
test "$(grep -c 'weight cache: off' reuse0.tif.log.txt)" -eq 4
test "$(grep -c 'weight cache: hit' reuse2.tif.log.txt)" -eq 2
if ./check image.tif cpu2.tif >/dev/null 2>&1; then echo "No change from input"; exit 1; fi
