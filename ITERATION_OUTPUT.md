# Proposed SHB output convention

Status: draft. Phase 5B preserves existing defaults and command-line options.
The new switches below are proposals, not implemented CLI flags.

Let x0 be the initialized estimate and xk the estimate after k completed
updates, including positivity projection. Count actual updates, not loop
entries, requested iterations, or which allocation currently holds xk.

| Proposed --estimate value | Result after k > 0 updates |
| --- | --- |
| latest | xk |
| previous | x(k-1) |
| legacy (migration default) | Existing selection for the original invocation |

For an explicit zero-iteration request return the unmodified input, as today.
If convergence stops before any update after initialization, select x0 for
either role. With early stopping, k may be less than the cap. Never perform
an extra update to compensate for the output setting.

Resolve the role once before backend selection. Both OpenCL methods, CPU,
CUDA and any fallback must honor that role. Select before cropping, blending,
full-volume dumping or direct GPU assembly. For independent tile convergence
record k and the returned index for each tile, not a fictitious global k.
Pre-update dumps remain xi; post-update images in TSV diagnostics are x(i+1).
Do not relabel the algorithm's pre-update residual as a measurement of x(i+1).

Legacy behavior: explicit CPU, shbcl, shbcl2 and default CUDA select previous.
CUDA with --cuda-latest selects latest, as do its automatic CPU/shbcl2
fallbacks. Keep this behavior until the new CLI lands. Then accept
--cuda-latest as an alias of latest and reject conflicting flags. Log
requested role, resolved role, backend, completed updates and returned index.
Do not change the default without a versioned migration notice.

Acceptance: check 0/1/2/3/4 updates, fixed and early exits, direct and tiled
outputs, and forced fallback. On identical grids within one deterministic
backend, latest(k) must equal previous(k+1) for fixed k >= 1 with identical
initialization and no intervening diagnostics that mutate input. Compare
different backends separately using relative L2 and maximum absolute error;
matching update indices alone does not ensure equivalent arithmetic.
