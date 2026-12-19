"""Phase 2.5 Task B: nonlinear gate (tanh and ReLU).

Nonlinear sheaf toy:
    phi(x) = tanh(x) or ReLU(x)
    r_e = F_{j->e} phi(x_j) - F_{i->e} phi(x_i) = -delta phi(x)
    f_i(x_i) = 0.5 ||x_i - t_i||^2

Positive-credit convention:
    lambda <- lambda + alpha * r
    sigma = lambda + rho * r
    primal gradient = (x - t) - diag(phi'(x)) delta^T sigma

At a stationary point with r=0:
    J_phi(x)^T delta^T lambda = x - t = dL/dx
The raw channel pullback ``delta^T lambda`` only equals dL/dx when J_phi = I.
Both the raw and state-space (J_phi-pulled-back) credit are reported.

Forward reference definition for this symmetric sheaf toy:
    the exact zero-constraint-error stationary point of the constrained local
    objective, computed independently of the joint primal-dual iteration.
For tanh this is a Gauss-Newton KKT solve; for ReLU an LP check of the
nonnegative kernel is performed and the exact constrained minimizer is reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linprog

from adaptive_consensus.graph import build_grid
from experiments.oracle import true_adjoint_quadratic
from experiments.toy_sheaf import (
    build_coboundary,
    generic_sheaf_maps,
    flatten_node_state,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.linalg.vector_norm(a - b).item()
        / max(torch.linalg.vector_norm(b).item(), 1e-300)
    )


def _tanh_forward_kkt(delta: torch.Tensor, targets: torch.Tensor, *,
                      max_iter: int = 350) -> dict:
    """Gauss-Newton KKT solve for tanh constrained forward reference."""
    n_nodes, d = targets.shape
    t = flatten_node_state(targets)
    p = delta.shape[0]
    t_norm = torch.linalg.vector_norm(t)
    x = torch.zeros_like(t)
    lam = torch.zeros(p, dtype=delta.dtype, device=delta.device)
    eye_p = torch.eye(p, dtype=delta.dtype, device=delta.device)

    it = 0
    rel_c = float("inf")
    rel_stat = float("inf")
    for it in range(max_iter):
        th = torch.tanh(x)
        deriv = 1.0 - th * th
        c = delta @ th
        jac = delta * deriv.unsqueeze(0)
        stat = x - t - deriv * (delta.transpose(0, 1) @ lam)
        rhs = jac @ stat - c
        schur = jac @ jac.transpose(0, 1) + 1e-12 * eye_p
        d_lam = torch.linalg.solve(schur, rhs)
        d_x = jac.transpose(0, 1) @ d_lam - stat
        x = x + d_x
        lam = lam + d_lam
        rel_c = float(torch.linalg.vector_norm(c) / t_norm)
        rel_stat = float(torch.linalg.vector_norm(stat) / t_norm)
        if rel_c < 1e-11 and rel_stat < 1e-9:
            break

    th = torch.tanh(x)
    deriv = 1.0 - th * th
    residual = -(delta @ th)
    c = delta @ th
    stat = x - t - deriv * (delta.transpose(0, 1) @ lam)
    return {
        "x": x.reshape(n_nodes, d),
        "lam": lam,
        "iterations": it + 1,
        "relative_constraint_residual": float(torch.linalg.vector_norm(c) / t_norm),
        "relative_stationarity": float(torch.linalg.vector_norm(stat) / t_norm),
        "residual_norm": float(torch.linalg.vector_norm(residual).item()),
        "loss": float((0.5 * (x - t).pow(2).sum()).item()),
    }


def _tanh_joint(delta: torch.Tensor, targets: torch.Tensor, *, eta: float,
                rho: float, alpha: float, tol: float, max_iter: int) -> dict:
    """Joint single-primal-step + dual-step tanh iteration."""
    n_nodes, d = targets.shape
    t = flatten_node_state(targets)
    p = delta.shape[0]
    t_norm = torch.linalg.vector_norm(t)
    x = torch.zeros_like(t)
    lam = torch.zeros(p, dtype=delta.dtype, device=delta.device)
    converged = False
    rel_res = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        th = torch.tanh(x)
        deriv = 1.0 - th * th
        r = -(delta @ th)
        sigma = lam + rho * r
        grad = (x - t) - deriv * (delta.transpose(0, 1) @ sigma)
        x = x - eta * grad
        lam = lam + alpha * r
        if it % 10 == 0 or it == max_iter:
            th_now = torch.tanh(x)
            r_now = -(delta @ th_now)
            rel_res = float(torch.linalg.vector_norm(r_now) / t_norm)
            if rel_res <= tol:
                converged = True
                break

    th = torch.tanh(x)
    deriv = 1.0 - th * th
    r = -(delta @ th)
    stat = x - t - deriv * (delta.transpose(0, 1) @ lam)
    return {
        "x": x.reshape(n_nodes, d),
        "lam": lam,
        "iterations": it,
        "converged": bool(converged),
        "relative_residual": rel_res,
        "residual_norm": float(torch.linalg.vector_norm(r).item()),
        "relative_stationarity": float(torch.linalg.vector_norm(stat) / t_norm),
        "loss": float((0.5 * (x - t).pow(2).sum()).item()),
        "derivative_min": float(deriv.min().item()),
        "derivative_max": float(deriv.max().item()),
        "saturated_fraction_deriv_lt_0.1": float((deriv < 0.1).double().mean().item()),
    }


def _relu_nonnegative_kernel_check(delta: torch.Tensor) -> dict:
    """Check whether ker(delta) contains a nonzero nonnegative vector."""
    d_np = delta.detach().cpu().numpy()
    n_vars = d_np.shape[1]
    res = linprog(
        -np.ones(n_vars), A_eq=d_np, b_eq=np.zeros(d_np.shape[0]),
        bounds=(0, None), method="highs",
    )
    max_sum = float(-res.fun) if res.fun is not None else None
    return {
        "lp_status": int(res.status),
        "lp_message": str(res.message),
        "max_sum_nonnegative_kernel": max_sum,
        "nontrivial_nonnegative_kernel_exists": bool(
            res.status == 0 and max_sum is not None and max_sum > 1e-8
        ),
        "max_abs_kernel_residual_at_solution": (
            float(np.linalg.norm(d_np @ res.x)) if res.x is not None else None
        ),
    }


def _relu_joint(delta: torch.Tensor, targets: torch.Tensor, *, eta: float,
                rho: float, alpha: float, tol: float, max_iter: int) -> dict:
    n_nodes, d = targets.shape
    t = flatten_node_state(targets)
    p = delta.shape[0]
    t_norm = torch.linalg.vector_norm(t)
    x = torch.zeros_like(t)
    lam = torch.zeros(p, dtype=delta.dtype, device=delta.device)
    converged = False
    rel_res = float("inf")
    it = 0
    for it in range(1, max_iter + 1):
        a = torch.relu(x)
        mask = (x > 0).to(delta.dtype)
        r = -(delta @ a)
        sigma = lam + rho * r
        grad = (x - t) - mask * (delta.transpose(0, 1) @ sigma)
        x = x - eta * grad
        lam = lam + alpha * r
        if it % 100 == 0 or it == max_iter:
            r_now = -(delta @ torch.relu(x))
            rel_res = float(torch.linalg.vector_norm(r_now) / t_norm)
            if rel_res <= tol:
                converged = True
                break

    a = torch.relu(x)
    mask = (x > 0).to(delta.dtype)
    r = -(delta @ a)
    return {
        "x": x.reshape(n_nodes, d),
        "lam": lam,
        "iterations": it,
        "converged": bool(converged),
        "relative_residual": rel_res,
        "residual_norm": float(torch.linalg.vector_norm(r).item()),
        "active_unit_fraction": float(mask.mean().item()),
        "active_units": int((x > 0).sum().item()),
        "dead_units_fraction": float((x <= 0).double().mean().item()),
        "dead_nodes_all_units": int(((x <= 0).reshape(n_nodes, d)).all(dim=1).sum().item()),
        "active_jacobian_rank": int(
            torch.linalg.matrix_rank(delta * mask.unsqueeze(0)).item()
        ),
        "x_min": float(x.min().item()),
        "x_max": float(x.max().item()),
        "lambda_norm": float(torch.linalg.vector_norm(lam).item()),
    }


def main() -> None:
    torch.set_default_dtype(torch.float64)
    print(f"device: {DEVICE}")
    full_edges, _npos, gh, gw, n_nodes = build_grid(28, 4, 4, 4)
    full_edges = full_edges.to(DEVICE)
    d, k = 16, 8
    gen = torch.Generator(device="cpu").manual_seed(11)
    targets = torch.randn(n_nodes, d, generator=gen, dtype=torch.float64).to(DEVICE)
    f_maps = generic_sheaf_maps(len(full_edges), k, d, seed=42, device=DEVICE)
    delta = build_coboundary(full_edges, f_maps, n_nodes)

    # ---- tanh ----
    fwd = _tanh_forward_kkt(delta, targets)
    settle = _tanh_joint(delta, targets, eta=0.2, rho=1.0, alpha=1.0,
                         tol=1e-10, max_iter=20000)
    x_f, x_s = fwd["x"], settle["x"]
    g_forward = true_adjoint_quadratic(x_f, targets)
    g_settled = true_adjoint_quadratic(x_s, targets)

    deriv_s = 1.0 - torch.tanh(x_s.reshape(-1)).pow(2)
    raw_credit_s = delta.transpose(0, 1) @ settle["lam"]
    state_credit_s = deriv_s * raw_credit_s
    raw_credit_s = raw_credit_s.reshape(n_nodes, d)
    state_credit_s = state_credit_s.reshape(n_nodes, d)

    tanh_report = {
        "forward_reference": {
            **{k: v for k, v in fwd.items() if k not in ("x", "lam")},
            "definition": "Gauss-Newton KKT solve of min 0.5||x-t||^2 s.t. delta*tanh(x)=0",
            "j_phi_rank": int(delta.shape[0]),  # tanh' > 0 -> full row rank
        },
        "settled": {
            **{k: v for k, v in settle.items() if k not in ("x", "lam")},
            "eta": 0.2, "rho": 1.0, "alpha": 1.0, "tol": 1e-10,
            "max_iter": 20000,
        },
        "comparisons": {
            "x_settled_vs_forward_relative": _rel(x_s, x_f),
            "raw_credit_vs_g_forward_relative": _rel(raw_credit_s, g_forward),
            "raw_credit_vs_g_settled_relative": _rel(raw_credit_s, g_settled),
            "state_credit_vs_g_forward_relative": _rel(state_credit_s, g_forward),
            "state_credit_vs_g_settled_relative": _rel(state_credit_s, g_settled),
            "g_settled_vs_g_forward_relative": _rel(g_settled, g_forward),
            "raw_credit_norm": float(torch.linalg.vector_norm(raw_credit_s).item()),
            "state_credit_norm": float(torch.linalg.vector_norm(state_credit_s).item()),
            "g_forward_norm": float(torch.linalg.vector_norm(g_forward).item()),
            "g_settled_norm": float(torch.linalg.vector_norm(g_settled).item()),
            "loss_forward": fwd["loss"],
            "loss_settled": settle["loss"],
            "loss_settled_minus_forward": settle["loss"] - fwd["loss"],
            "gate_b_state_credit_matches_g_forward_lt_1e-3": bool(
                _rel(state_credit_s, g_forward) < 1e-3
            ),
            "gate_b_raw_credit_matches_g_forward_lt_1e-3": bool(
                _rel(raw_credit_s, g_forward) < 1e-3
            ),
            "state_credit_matches_g_settled_lt_1e-3": bool(
                _rel(state_credit_s, g_settled) < 1e-3
            ),
        },
    }
    print("[tanh]")
    print(json.dumps(tanh_report, indent=2))

    # ---- ReLU ----
    lp_check = _relu_nonnegative_kernel_check(delta)
    t_flat = flatten_node_state(targets)
    # Under the LP result ker(delta) ∩ R_+ = {0}, so delta ReLU(x)=0 forces
    # ReLU(x)=0, i.e. x <= 0, and the constrained minimizer is min(t,0).
    x_forward_relu = torch.minimum(t_flat, torch.zeros_like(t_flat)).reshape(n_nodes, d)
    g_forward_relu = true_adjoint_quadratic(x_forward_relu, targets)
    relu_joint = _relu_joint(delta, targets, eta=0.02, rho=1.0, alpha=0.1,
                             tol=1e-10, max_iter=10000)
    x_s_relu = relu_joint["x"]
    g_settled_relu = true_adjoint_quadratic(x_s_relu, targets)
    deriv_relu_s = (x_s_relu.reshape(-1) > 0).to(delta.dtype)
    raw_credit_relu = delta.transpose(0, 1) @ relu_joint["lam"]
    state_credit_relu = (deriv_relu_s * raw_credit_relu).reshape(n_nodes, d)
    raw_credit_relu = raw_credit_relu.reshape(n_nodes, d)

    boundary_mask = (x_forward_relu.reshape(-1) == 0)
    boundary_cols = int(boundary_mask.sum().item())
    boundary_delta_rank = (
        int(torch.linalg.matrix_rank(delta[:, boundary_mask]).item())
        if boundary_cols > 0 else 0
    )
    dead_nodes_forward = int(
        (x_forward_relu <= 0).all(dim=1).sum().item()
    )
    relu_report = {
        "nonnegative_kernel_check": lp_check,
        "forward_reference": {
            "definition": (
                "exact constrained minimizer when ker(delta) ∩ R_+ = {0}: "
                "x_forward = min(t, 0), ReLU(x_forward)=0"
            ),
            "residual_norm": 0.0,
            "relative_residual": 0.0,
            "loss": float((0.5 * (x_forward_relu - targets).pow(2).sum()).item()),
            "g_forward_norm": float(torch.linalg.vector_norm(g_forward_relu).item()),
            "active_unit_fraction": 0.0,
            "dead_units_fraction": 1.0,
            "dead_nodes_all_units": dead_nodes_forward,
            "active_jacobian_rank_standard_subgrad": 0,
            "boundary_zero_units": boundary_cols,
            "delta_boundary_column_rank_at_kink": boundary_delta_rank,
        },
        "settled": {
            **{k: v for k, v in relu_joint.items() if k not in ("x", "lam")},
            "eta": 0.02, "rho": 1.0, "alpha": 0.1, "tol": 1e-10,
            "max_iter": 10000,
        },
        "comparisons": {
            "x_settled_vs_forward_relative": _rel(x_s_relu, x_forward_relu),
            "raw_credit_vs_g_forward_relative": _rel(raw_credit_relu, g_forward_relu),
            "raw_credit_vs_g_settled_relative": _rel(raw_credit_relu, g_settled_relu),
            "state_credit_vs_g_forward_relative": _rel(state_credit_relu, g_forward_relu),
            "state_credit_vs_g_settled_relative": _rel(state_credit_relu, g_settled_relu),
            "g_settled_vs_g_forward_relative": _rel(g_settled_relu, g_forward_relu),
            "raw_credit_norm": float(torch.linalg.vector_norm(raw_credit_relu).item()),
            "state_credit_norm": float(torch.linalg.vector_norm(state_credit_relu).item()),
            "g_forward_norm": float(torch.linalg.vector_norm(g_forward_relu).item()),
            "g_settled_norm": float(torch.linalg.vector_norm(g_settled_relu).item()),
            "gate_b_state_credit_matches_g_forward_lt_1e-3": bool(
                _rel(state_credit_relu, g_forward_relu) < 1e-3
            ),
            "gate_b_raw_credit_matches_g_forward_lt_1e-3": bool(
                _rel(raw_credit_relu, g_forward_relu) < 1e-3
            ),
            "state_credit_matches_g_settled_lt_1e-3": bool(
                _rel(state_credit_relu, g_settled_relu) < 1e-3
            ),
        },
    }
    print("[relu]")
    print(json.dumps(relu_report, indent=2))

    payload = {
        "device": str(DEVICE),
        "dtype": "float64",
        "topology": {"n_nodes": n_nodes, "edges": len(full_edges), "b1": 36, "d": d, "k": k},
        "rank_delta": int(torch.linalg.matrix_rank(delta).item()),
        "convention": (
            "r = -delta*phi(x); lambda <- lambda + alpha r; "
            "state credit = J_phi(x)^T delta^T lambda; raw credit = delta^T lambda"
        ),
        "tanh": tanh_report,
        "relu": relu_report,
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "b_nonlinear.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
