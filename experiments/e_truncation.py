"""Phase 2.75 Task E: truncation curve for single-primal-step joint dynamics.

Generic b1=36 tanh sheaf and trivial-P contrast. For each K_inf in the sweep:
  credit relative error vs the settled autograd adjoint,
  residual ||r||,
  cosine/angle of the theta-gradient of a shared linear target encoder
  theta: t_i = W u_i against the converged theta-gradient.
Definitions:
  state credit_i = (1 - tanh(x_i)^2) * (delta^T lambda)_i
  theta gradient = sum_i credit_i u_i^T  (up to overall sign)
E2: Anderson m=10 on the stacked (x, lambda) joint primal-dual map.
E3: k primal steps per dual step for k=1,2,5,10 and stiffer rho.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import torch

from adaptive_consensus.graph import build_grid
from experiments.oracle import true_adjoint_quadratic
from experiments.toy_sheaf import (
    build_coboundary,
    generic_sheaf_maps,
    trivial_sheaf_maps,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ETA = 0.2
RHO = 1.0
ALPHA = 1.0
TOL = 1e-10
K_SWEEP = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
K_EXACT_MAX = 30000
U_DIM = 4


def _step(delta: torch.Tensor, targets_flat: torch.Tensor, x: torch.Tensor,
          lam: torch.Tensor, *, eta: float, rho: float, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    th = torch.tanh(x)
    deriv = 1.0 - th * th
    r = -(delta @ th)
    sigma = lam + rho * r
    grad = (x - targets_flat) - deriv * (delta.transpose(0, 1) @ sigma)
    x_new = x - eta * grad
    lam_new = lam + alpha * r
    return x_new, lam_new


def _metrics(delta: torch.Tensor, targets_flat: torch.Tensor, x: torch.Tensor,
             lam: torch.Tensor, *, g_exact: torch.Tensor, u_feat: torch.Tensor,
             x_exact: torch.Tensor) -> dict:
    th = torch.tanh(x)
    deriv = 1.0 - th * th
    r = -(delta @ th)
    res_norm = float(torch.linalg.vector_norm(r).item())
    t_norm = float(torch.linalg.vector_norm(targets_flat).item())
    credit_state = deriv * (delta.transpose(0, 1) @ lam)
    g_flat = g_exact.reshape(-1)
    credit_err = float(
        torch.linalg.vector_norm(credit_state - g_flat).item()
        / max(torch.linalg.vector_norm(g_flat).item(), 1e-300)
    )
    # theta = W in t_i = W u_i; dL/dtheta = -sum_i credit_i u_i^T (sign irrelevant for cosine)
    credit_nodes = credit_state.reshape(g_exact.shape)
    g_nodes = g_exact
    theta_k = torch.einsum("nd,np->dp", credit_nodes, u_feat)
    theta_exact = torch.einsum("nd,np->dp", g_nodes, u_feat)
    dot = float((theta_k * theta_exact).sum().item())
    n1 = float(torch.linalg.vector_norm(theta_k).item())
    n2 = float(torch.linalg.vector_norm(theta_exact).item())
    cosine = dot / max(n1 * n2, 1e-300)
    cosine = max(-1.0, min(1.0, cosine))
    angle = math.degrees(math.acos(cosine))
    x_rel = float(
        torch.linalg.vector_norm(x - x_exact).item()
        / max(torch.linalg.vector_norm(x_exact).item(), 1e-300)
    )
    return {
        "residual_norm": res_norm,
        "relative_residual": res_norm / max(t_norm, 1e-300),
        "credit_relative_error_vs_g_settled": credit_err,
        "theta_grad_cosine_vs_exact": cosine,
        "theta_grad_angle_deg": angle,
        "x_relative_to_exact": x_rel,
    }


def _run_baseline(delta: torch.Tensor, targets: torch.Tensor, u_feat: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor]:
    n_nodes, d = targets.shape
    t = targets.reshape(-1)
    x = torch.zeros_like(t)
    lam = torch.zeros(delta.shape[0], dtype=delta.dtype, device=delta.device)
    snapshots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    kset = set(K_SWEEP)
    converged = False
    last_iter = 0
    for it in range(1, K_EXACT_MAX + 1):
        x, lam = _step(delta, t, x, lam, eta=ETA, rho=RHO, alpha=ALPHA)
        if it in kset:
            snapshots[it] = (x.detach().clone(), lam.detach().clone())
        if it >= max(K_SWEEP) or it % 50 == 0:
            r = -(delta @ torch.tanh(x))
            rel = float(torch.linalg.vector_norm(r).item() / torch.linalg.vector_norm(t).item())
            if rel < 1e-11:
                converged = True
                last_iter = it
                break
    r = -(delta @ torch.tanh(x))
    rel = float(torch.linalg.vector_norm(r).item() / torch.linalg.vector_norm(t).item())
    if not converged:
        last_iter = K_EXACT_MAX
    # Fill snapshots beyond convergence with the converged state.
    for k in K_SWEEP:
        if k not in snapshots:
            snapshots[k] = (x.detach().clone(), lam.detach().clone())
    x_flat_exact = x.detach().clone()
    lam_exact = lam.detach().clone()
    g_exact = true_adjoint_quadratic(x_flat_exact.reshape(n_nodes, d), targets)
    rows = []
    for k in K_SWEEP:
        xk, lk = snapshots[k]
        row = {"K_inf": k, **_metrics(delta, t, xk, lk,
                                      g_exact=g_exact, u_feat=u_feat,
                                      x_exact=x_flat_exact)}
        rows.append(row)
    meta = {
        "converged": converged,
        "convergence_iterations": last_iter,
        "converged_relative_residual": rel,
        "converged_residual_norm": float(torch.linalg.vector_norm(r).item()),
        "rows": rows,
    }
    return meta, x_flat_exact, lam_exact


def _anderson_map(delta: torch.Tensor, t: torch.Tensor, z: torch.Tensor,
                  m: int, *, eta: float = ETA, rho: float = RHO,
                  alpha: float = ALPHA):
    n_state = t.numel()
    x = z[:n_state]
    lam = z[n_state:]
    gx, gl = _step(delta, t, x, lam, eta=eta, rho=rho, alpha=alpha)
    return torch.cat([gx, gl])


def _run_anderson(delta: torch.Tensor, targets: torch.Tensor, u_feat: torch.Tensor,
                  g_exact: torch.Tensor, x_exact: torch.Tensor, lam_exact: torch.Tensor,
                  *, m: int = 10, max_iter: int = max(K_SWEEP)) -> dict:
    n_nodes, d = targets.shape
    t = targets.reshape(-1)
    n_state = t.numel()
    n_edge = delta.shape[0]
    z = torch.zeros(n_state + n_edge, dtype=delta.dtype, device=delta.device)
    hist_z: list[torch.Tensor] = []
    hist_g: list[torch.Tensor] = []
    hist_f: list[torch.Tensor] = []
    snapshots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    kset = set(K_SWEEP)
    converged = False
    last_iter = 0
    for it in range(1, max_iter + 1):
        g = _anderson_map(delta, t, z, m)
        f = g - z
        hist_z.append(z.detach().clone())
        hist_g.append(g.detach().clone())
        hist_f.append(f.detach().clone())
        use = min(len(hist_z), m + 1)
        rg = hist_g[-use:]
        rf = hist_f[-use:]
        g_last = rg[-1]
        f_last = rf[-1]
        if use > 1:
            diffs_f = torch.stack([fi - f_last for fi in rf[:-1]], dim=1)
            diffs_g = torch.stack([gi - g_last for gi in rg[:-1]], dim=1)
            ata = diffs_f.transpose(0, 1) @ diffs_f
            ata = ata + 1e-12 * torch.eye(ata.shape[0], dtype=delta.dtype, device=delta.device)
            rhs = -(diffs_f.transpose(0, 1) @ f_last)
            gamma = torch.linalg.solve(ata, rhs)
            z = g_last + diffs_g @ gamma
        else:
            z = g
        if it in kset:
            snapshots[it] = (z[:n_state].detach().clone(), z[n_state:].detach().clone())
        if it % 25 == 0 or it == max_iter:
            xk = z[:n_state]
            r = -(delta @ torch.tanh(xk))
            rel = float(torch.linalg.vector_norm(r).item() / torch.linalg.vector_norm(t).item())
            if rel < 1e-11:
                converged = True
                last_iter = it
                break
        if not torch.isfinite(z).all():
            raise RuntimeError(f"Anderson diverged at iteration {it}")
    if not converged:
        last_iter = max_iter
    for k in K_SWEEP:
        if k not in snapshots:
            snapshots[k] = (z[:n_state].detach().clone(), z[n_state:].detach().clone())
    rows = []
    for k in K_SWEEP:
        xk, lk = snapshots[k]
        rows.append({"K_inf": k, **_metrics(delta, t, xk, lk,
                                             g_exact=g_exact, u_feat=u_feat,
                                             x_exact=x_exact)})
    x_final = z[:n_state]
    lam_final = z[n_state:]
    return {
        "m": m,
        "converged": converged,
        "convergence_iterations": last_iter,
        "x_relative_diff_vs_baseline": float(
            torch.linalg.vector_norm(x_final - x_exact).item()
            / max(torch.linalg.vector_norm(x_exact).item(), 1e-300)
        ),
        "lambda_relative_diff_vs_baseline": float(
            torch.linalg.vector_norm(lam_final - lam_exact).item()
            / max(torch.linalg.vector_norm(lam_exact).item(), 1e-300)
        ),
        "rows": rows,
    }


def _crossings(rows: list[dict]) -> dict:
    out = {}
    for thresh in (0.99, 0.95, 0.90):
        hit = next((r["K_inf"] for r in rows if r["theta_grad_cosine_vs_exact"] > thresh), None)
        out[f"cos_gt_{thresh}"] = hit
    return out


def _run_hybrid(delta: torch.Tensor, targets: torch.Tensor, *, primal_steps: int,
                eta: float, rho: float, alpha: float, tol: float = TOL,
                max_outer: int = 20000) -> dict:
    n_nodes, d = targets.shape
    t = targets.reshape(-1)
    t_norm = torch.linalg.vector_norm(t)
    x = torch.zeros_like(t)
    lam = torch.zeros(delta.shape[0], dtype=delta.dtype, device=delta.device)
    converged = False
    rel = float("inf")
    outer = 0
    for outer in range(1, max_outer + 1):
        # Multiple inner primal steps on the AL objective for fixed lambda;
        # shifted credit is recomputed at each inner step.
        for _ in range(primal_steps):
            th = torch.tanh(x)
            deriv = 1.0 - th * th
            r = -(delta @ th)
            sigma = lam + rho * r
            grad = (x - t) - deriv * (delta.transpose(0, 1) @ sigma)
            x = x - eta * grad
        r_new = -(delta @ torch.tanh(x))
        lam = lam + alpha * r_new
        if outer % 10 == 0 or outer == max_outer:
            rel = float(torch.linalg.vector_norm(r_new).item() / t_norm.item())
            if rel <= tol:
                converged = True
                break
    r_final = -(delta @ torch.tanh(x))
    rel = float(torch.linalg.vector_norm(r_final).item() / t_norm.item())
    return {
        "primal_steps_per_dual": primal_steps,
        "eta": eta,
        "rho": rho,
        "alpha": alpha,
        "outer_iterations": outer,
        "total_primal_steps": outer * primal_steps,
        "converged": bool(converged),
        "relative_residual": rel,
        "residual_norm": float(torch.linalg.vector_norm(r_final).item()),
        "x": x,
        "lam": lam,
    }


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    torch.set_default_dtype(torch.float64)
    print(f"device: {DEVICE}")
    full_edges, _npos, gh, gw, n_nodes = build_grid(28, 4, 4, 4)
    full_edges = full_edges.to(DEVICE)
    d, k = 16, 8
    gen = torch.Generator(device="cpu").manual_seed(11)
    targets = torch.randn(n_nodes, d, generator=gen, dtype=torch.float64).to(DEVICE)
    u_gen = torch.Generator(device="cpu").manual_seed(23)
    u_feat = torch.randn(n_nodes, U_DIM, generator=u_gen, dtype=torch.float64).to(DEVICE)

    maps = {
        "generic": generic_sheaf_maps(len(full_edges), k, d, seed=42, device=DEVICE),
        "trivial_P": trivial_sheaf_maps(len(full_edges), k, d, device=DEVICE),
    }

    results = {}
    all_rows = []
    for arm, f_maps in maps.items():
        delta = build_coboundary(full_edges, f_maps, n_nodes)
        base_meta, x_exact, lam_exact = _run_baseline(delta, targets, u_feat)
        g_exact = true_adjoint_quadratic(x_exact.reshape(n_nodes, d), targets)
        anderson = _run_anderson(delta, targets, u_feat, g_exact, x_exact, lam_exact, m=10)
        print(f"[{arm}] baseline converged={base_meta['converged']} "
              f"at {base_meta['convergence_iterations']} rel={base_meta['converged_relative_residual']:.2e}; "
              f"Anderson converged={anderson['converged']} at {anderson['convergence_iterations']}")
        for r in base_meta["rows"]:
            all_rows.append({"arm": arm, "method": "baseline", **r})
        for r in anderson["rows"]:
            all_rows.append({"arm": arm, "method": "anderson_m10", **r})
        results[arm] = {
            "rank_delta": int(torch.linalg.matrix_rank(delta).item()),
            "baseline": base_meta,
            "baseline_crossings": _crossings(base_meta["rows"]),
            "anderson_m10": anderson,
            "anderson_crossings": _crossings(anderson["rows"]),
        }
        print(f"[{arm}] baseline crossings {results[arm]['baseline_crossings']}")
        print(f"[{arm}] anderson crossings {results[arm]['anderson_crossings']}")

    # E3 hybrid: generic arm only, k primal steps per dual step, stiffening rho.
    delta_generic = build_coboundary(full_edges, maps["generic"], n_nodes)
    hybrid_rows = []
    for k_steps in (1, 2, 5, 10):
        for rho in (0.5, 1.0, 2.0):
            res = _run_hybrid(delta_generic, targets, primal_steps=k_steps,
                              eta=ETA, rho=rho, alpha=ALPHA, tol=TOL,
                              max_outer=8000 if k_steps <= 2 else 3000)
            row = {kk: vv for kk, vv in res.items() if kk not in ("x", "lam")}
            hybrid_rows.append(row)
            print(f"[E3 k={k_steps} rho={rho:g}] outer={row['outer_iterations']} "
                  f"primal_steps={row['total_primal_steps']} rel={row['relative_residual']:.2e} "
                  f"conv={row['converged']}")

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(all_rows, out_dir / "e_truncation_curve.csv")
    payload = {
        "device": str(DEVICE),
        "dtype": "float64",
        "topology": {"n_nodes": n_nodes, "edges": len(full_edges), "b1": 36, "d": d, "k": k},
        "joint_dynamics": {"eta": ETA, "rho": RHO, "alpha": ALPHA, "tol": TOL},
        "K_sweep": K_SWEEP,
        "theta_definition": (
            "theta = W in t_i = W u_i, fixed u_i in R^4; theta-gradient = -sum_i credit_i u_i^T"
        ),
        "arms": results,
        "hybrid": hybrid_rows,
    }
    out_path = out_dir / "e_truncation.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_dir / 'e_truncation_curve.csv'}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
