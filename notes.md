# Sheaf-PC-ALM: closing notes

## Claim tested

Test whether the augmented-Lagrangian duals of the sheaf edge constraints can
replace backpropagation in the Sheaf-ADMM consensus network: edge duals
`lambda_e`, shifted credit `sigma_e = lambda_e + rho r_e`, and a local primal-dual
learning rule for the shared encoder, decoder, and restriction maps.

## Verified

- **Exact duals equal the adjoint on the sheaf at every `b1`.** On the float64
  linear-quadratic toy, assembled credit `delta^T lambda` matched the autograd
  adjoint to relative error `~1e-11` at every Betti number `b1=0..36`, for both
  generic `k<d` and trivial-P arms. Two-node hand sign test: `1.42e-14`
  (gate `1e-8`); 7x7 spanning tree: `4.05e-13` generic, `2.03e-13` trivial.
- **Conditioning, not cycle count, predicts solver cost.** Across all 74 E1
  runs, `iterations ~ a/(alpha sigma_min(G))` had `R^2=0.995971`; adding `b1`
  was non-significant (`p=0.104` no-intercept model, `p=0.331` with intercept).
  Fixed `(N=49,E=84,b1=36)` different layouts differed 2.55x in iterations
  tracking `sigma_min(G)`; rescaling maps at fixed topology gave Spearman
  `0.997` / `R^2=0.9967`.
- **Truncation is usable before exactness.** On the tanh generic `b1=36` case,
  `K_inf=200` gave credit relative error `5.92e-2` and theta-gradient cosine
  `0.997842` vs converged; cosine crossed `0.95` at `K=20`, `0.99` at `K=200`.
  Trivial-P crossed `0.99` at `K=50` and converged 23x faster.
- **ReLU on the constrained state is degenerate.** With generic full-row-rank
  `delta`, the LP `max 1^T a s.t. delta a=0, a>=0` has optimum `0.0`: no
  nonzero nonnegative kernel. Thus `delta ReLU(x)=0` forces `ReLU(x)=0`
  everywhere; on the toy this yielded all nodes dead and active Jacobian rank
  `0/672`. Architecture constraint: do not put ReLU on the constrained state.
  The repo model's constrained state is linear, so this does not apply to it.
- **The local update rule is exact.** Finite-difference gradient checks with
  Newton-converged KKT settlements passed on the exact Phase-3 objective:
  max relative error `2.30e-7` (raw lasso objective, stationarity `~1e-15`,
  autograd cosine `1.0`, relative vector error `1.27e-14`), and `4.29e-7` on
  the anchor objective; ReLU mask flips excluded (`0` kink-adjacent coords).
  The Task H toy check passed at max relative error `2.11e-8` and cosine
  `1.0`.

## Falsified (headline)

**PC-ALM requires the constraint to pin the state. The sheaf consensus
constraint leaves free directions, and supervision inside it is absorbed.**

On the 7x7 grid `delta` has rank `672/672`, leaving `784-672=112` free
directions in `ker(delta)` (`400` for trivial `P=[I8,0]`). Per-node CE gave 49
independent targets to fit in that subspace.

Evidence:

- **Arm B (exact autograd through the same 200-step AL settlement) also fails.**
  At Step-2 smoke scale (1 seed, 10k train subset, batch 64, 5 epochs,
  `prior_weight=0.2`, `K_inf=200`), label-free test accuracy was:
  - A backprop + ADMM: **0.8720** (train loss `0.5452`, train acc `0.9122`);
  - B backprop through AL settlement: **0.1095** (train loss `0.0046`,
    train acc `1.0000`, residual `8.80`, peak CUDA `0.482 GB`);
  - C local AL: **0.0960** (train loss `0.0894`, train acc `1.0000`,
    residual `53.50`, peak CUDA `0.045 GB`).
  Chance is ~0.10. Arm B failing despite exact autograd isolates absorption to
  the objective, not the local update rule.
- **Absorption diagnostic at trained arm B.** `x_sup` uses effectively all 112
  free directions (projection effective rank **10/64 = 10 classes**, capped by
  batch 64; initial model `64/64`), drives node-mean CE from **2.428 to
  0.000209**, and collapses `||dCE/dx||` from **497.22 to 0.0718**. Relative
  displacement `||x_sup-x_free||/||x_free|| = 30.75`; projection norm on
  `ker(delta) = 95.11`. The decoder is 1.000 accurate on the label-clamped
  state but only 0.203 label-free.

Negative-result statement: *the PC-ALM dual-credit construction requires the
constraint to pin the state; a consensus constraint leaves 112-400 free
directions and supervision inside it is absorbed.*

## Final fixed-curvature anchor check

We bounded the encoder's curvature with `q_diag = 1 + softplus(raw)` (measured
initial `qdiag ∈ [1.572, 1.824]`, mean `1.706`) and swept `prior_weight` at
smoke scale (`batch=64,K=200,eta=0.005,rho=1,alpha=1`; `eta=0.005` chosen so
all weights were in/near the stable region; at `eta=0.2` larger weights had
linearized spectral radius `7.3`, and `20` diverged to NaN). `rank(delta)=672`,
free dims `112`.

| arm | prior wt | rel. displacement | `||dCE/dx||` sup | CE sup | eff. rank on ker | spec rad free / sup |
|---|---:|---:|---:|---:|---:|---:|
| node CE | 0.2 | 3.408 | 13.046 | node 2.2849 | 34/64 | 0.9969 / 0.9972 |
| node CE | 1.0 | 0.652 | 13.044 | node 2.2889 | 62/64 | 0.9941 / 0.9941 |
| node CE | 5.0 | 0.132 | 13.069 | node 2.2923 | 64/64 | 0.9866 / 0.9868 |
| node CE | 20.0 | 0.0344 | 13.072 | node 2.2930 | 64/64 | 0.9928 / 0.9928 |
| pooled CE | 0.2 | 0.0654 | 0.2643 | pooled 2.2944 | 62/64 | 0.9969 / 1.0013 |
| pooled CE | 1.0 | 0.0133 | 0.2656 | pooled 2.2941 | 64/64 | 0.9941 / 1.0164 |
| pooled CE | 5.0 | 0.00273 | 0.2665 | pooled 2.2940 | 64/64 | 0.9866 / 0.9866 |
| pooled CE | 20.0 | 0.000702 | 0.2667 | pooled 2.2937 | 64/64 | 0.9928 / 0.9908 |

Reading: fixed curvature suppresses per-node absorption as anchor weight rises
(displacement `3.41 -> 0.034`) and pooled confidence-weighted CE suppresses it
at every weight (`0.065 -> 0.0007`), but the 112 free dimensions remain and
per-node CE gradient stays `~13` (balanced by the stiffer prior rather than
eliminated). Even where absorption is suppressed, the computation has **depth
1** (encoder -> pinned/strongly anchored state -> readout), so the sheaf acts
only as a regularizer and dual credit has no chain over which to transport
credit. Pooled CE also couples agents globally, so it is not a purely local
`f_i(x_i)` objective.

## Other findings

- **Training destroys settlement stability.** At the initial model the
  linearized joint `(x,lambda)` operator at `eta=0.2,rho=1,alpha=1` had
  spectral radius `0.9938` (183/252 stable grid cells at `x=0` and prior
  minimizer; leading eigenvalues real or negligible imaginary part). After arm
  B training the free-point spectral radius was **4.348** (`x_sup` 0.9994),
  explaining the growing residual `8.3 -> 53.5` seen in the failed local smoke.
- **The encoder kills its own prior.** In the trained arm-B checkpoint,
  `||x_free||` fell **9.319 -> 3.197**; the raw lasso objective is also
  unbounded below in theta via `q/q_diag`, which motivated the Gaussian anchor
  `0.5 q_diag (x+q/q_diag)^2`.
- **Objective confound for the baseline.** The anchor objective is a different
  objective from the repo's raw lasso. Arm A uses the existing ADMM/raw-lasso
  model, while arms B/C use the anchor objective (and arm B/C use the sheaf-AL
  settlement instead of ADMM/CG). A vs B is therefore not a pure solver
  comparison; A vs C is only the end-to-end headline. Arm B/C/AL also use
  smooth-L1 (`delta=1e-3`) whereas the repo uses hard L1.
- **Z-update constraint.** The repo's existing `z`-update enforces edge
  consensus **`delta z = F_i z_i - F_j z_j -> 0`** (approximate projection on
  `ker(delta)` via finite-T CG), not `F z_i -> 0` at each node. The Phase-0
  residual plateau (`||delta x||~8.3e-3`) was the finite inner CG `T=5` (reduced
  to `1.22e-3` at `T=20`, `2.62e-4` at `T=50`).

## Limitations

- **Weight transport survives.** Credit still propagates through transposed
  restriction maps and decoder weights; this removes the global backward pass
  and stored graph, not symmetric weights. Feedback alignment is a separate
  problem.
- **Local arm is slower / less accurate at equal compute.** The local arm runs
  a 200-step settlement per minibatch with explicit local algebra; measured
  ~`0.258 s/settlement` at batch 64 on the RTX 4000 (`K=200`), and its smoke
  test did not train. The PC-ALM claim is about whether local duals suffice,
  not that they win at fixed compute.
- **Encoder MLP still contains a small local backward pass.** The decoder and
  restriction maps use explicit local three-factor updates; the shared
  two-layer encoder uses an explicit local chain rule with cached ReLU masks.
  The architectural claim is *no global backward pass / no BPTT through the
  unrolled solver*, not that the encoder MLP has no local backward chain.
- **README accuracy is unverified in-repo.** There was no saved checkpoint or
  MNIST dataset initially; the claimed 96.52% is not reproducible from the
  repository as shipped. First in-repo re-measurement of the existing
  backprop+ADMM path was **0.8720** on 5 epochs, 10k-train/2k-test subset (not
  the 20-epoch/full-60k protocol).
- **Trivial-sheaf dimension convention.** `k=d=16` with literal `I16` has
  cokernel `36*16=576`; the implemented frozen `P=[I8,0]` (`k=8,d=16`) has
  rank `384/672`, cokernel `36*8=288`.
- **Branch selection under nonlinearity.** On the tanh toy the settled point
  was a different KKT point from the forward pass (`||x*-x_fwd||/||x_fwd||=0.415`,
  loss 346.288 vs 346.473, both KKT-feasible); the local credit matched
  `g_settled` to `2.2e-11` but `g_forward` only to ~17%. On a graph the
  settlement is the computation; `g_forward` is not a meaningful reference.

## What the next experiment would be

A **pinned architecture**: put the sheaf message-passing layer inside a stack
of `L` layers and make each layer constraint a functional graph again,
`x^{l+1}_i = t_i(x^l; theta_enc)` or a sheaf message-passing layer whose output
is pinned to the next state, so each hidden state has zero free directions and
the duals carry credit across `L` stages (restoring depth). The baseline to
compare against is **Salvatori et al. (2022) PC-graphs**; the fair comparison
should re-run the repo's ADMM baseline on the same anchored objective and
budget.

## Artifacts

- `experiments/outputs/final_anchor_check.json` — fixed-curvature sweep
- `experiments/outputs/phase3_absorption.json`, `phase3_absorption_Btrained.json`
- `experiments/outputs/phase3_{A,B,C}_smoke.json`
- `experiments/outputs/phase3_step1_fd.json`, `phase3_stability.json`
- `experiments/outputs/e0_report.json`, `e1_betti_sweep.json`
- `experiments/outputs/{a_conditioning,b_nonlinear,c_acceleration}.json`
- `experiments/outputs/{e_truncation,f_tiny_train,g_architecture_diag,i_cost_model,h_gradient_check}.json`
- `experiments/run_all.py --freeze` writes one consolidated JSON per phase to
  `experiments/outputs/phases/` and `experiments/outputs/phase_index.json`.
