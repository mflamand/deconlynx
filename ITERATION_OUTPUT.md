# DeconLynx: backend-independent iteration output convention

SHB returns the last completed update. Initialization is not an update.
With `--iter 50`, the saved image is update 50, not update 49. No output
selector is needed. The stopping rule when no fixed count is given is unchanged.

- CPU, CUDA, hybrid OpenCL and resident OpenCL use the same counting rule.
- Automatic fallback changes the engine, not the requested update count.
- Each tile contributes its current estimate before blending. Cropped and
  full readback select the same update.
- Zero iterations bypass deconvolution. A convergence stop after K updates
  returns update K. Momentum still uses the previous estimate internally.

## Verification

Compare a fixed N run with the estimate immediately before step N+1 of a
longer run on the same backend. Check odd and even N to catch buffer swaps.
Use identical inputs, initialization, boundaries and FFT grids. Different
backends need not be bitwise identical because their arithmetic can differ.

The [Phase 5B measurements](PHASE5B.md) predate this change. Their three-pass
legacy results represent two completed updates in the saved images.
