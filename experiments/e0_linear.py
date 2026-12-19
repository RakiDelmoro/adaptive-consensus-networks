"""E0: does the local augmented-Lagrangian dual recover the true adjoint?

Runs, in order:
1. 2-node hand-computed sign test (gate 1e-8, float64).
2. Spanning-tree credit test on the 7x7 grid (gate relative error < 1e-4).
3. Stacked (x, lambda) primal-dual operator spectra for representative
   (eta, rho, alpha) settings, including unstable and complex-leading regimes.

All computations use an exact primal subproblem solve
``(I + rho * delta^T delta) x = t + delta^T lambda`` via Cholesky.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from adaptive_consensus.graph import build_grid
from experiments.oracle import true_adjoint_quadratic
from experiments.toy_sheaf import (
    build_coboundary,
    credit_error,
    generic_sheaf_maps,
    joint_operator_matrix,
    joint_spectrum_from_singular_values,
    joint_stability_alpha_window,
    run_exact_alm,
    svd_delta,
    topology_bases,
    trivial_sheaf_maps,
)


def two_node_sign_test() -> dict:
    """Hand-computed 2-node scalar problem.

    f_i(x_i) = 0.5 (x_i - t_i)^2, t = [0, 2], F_{0->e}=F_{1->e}=1.
    The constrained consensus optimum is x* = [1, 1], so the true adjoint is
    g = x* - t = [1, -1].  With r = x_1 - x_0 and credit = delta^T lambda,
    stationarity requires credit = [lambda, -lambda] = g, hence lambda = 1.
    """
    dtype = torch.float64
    edges = torch.tensor([[0, 1]], dtype=torch.long)
    f_maps = torch.ones(1, 2, 1, 1, dtype=dtype)
    targets = torch.tensor([[0.0], [2.0]], dtype=dtype)

    result = run_exact_alm(edges, f_maps, targets, rho=1.0, alpha=1.0,
                           tol=1e-14, max_iter=10000)
    delta = build_coboundary(edges, f_maps, n_nodes=2)
    credit = delta.transpose(0, 1) @ result.lam
    g_hand = torch.tensor([1.0, -1.0], dtype=dtype)
    max_abs_error = float((credit - g_hand).abs().max().item())
    lam_expected = torch.tensor([1.0], dtype=dtype)
    lam_error = float((result.lam - lam_expected).abs().max().item())

    passed = (
        result.converged
        and max_abs_error < 1e-8
        and lam_error < 1e-8
        and torch.allclose(result.x.reshape(-1), torch.ones(2, dtype=dtype), atol=1e-8)
    )
    return {
        "passed": bool(passed),
        "lambda": result.lam.tolist(),
        "credit": credit.tolist(),
        "hand_adjoint": g_hand.tolist(),
        "max_abs_credit_error": max_abs_error,
        "lambda_error": lam_error,
        "x": result.x.reshape(-1).tolist(),
        "iterations": result.iterations,
        "residual_norm": result.residual_norm,
        "relative_residual": result.relative_residual,
    }


def _tree_gate_arm(arm: str, edges: torch.Tensor, f_maps: torch.Tensor,
                   targets: torch.Tensor) -> dict:
    result = run_exact_alm(edges, f_maps, targets, rho=1.0, alpha=1.0,
                           tol=1e-12, max_iter=50000)
    delta = build_coboundary(edges, f_maps, n_nodes=targets.shape[0])
    g = true_adjoint_quadratic(result.x, targets)
    rel_err, credit = credit_error(result.lam, g, delta)
    residual_norm = float(torch.linalg.vector_norm(delta @ result.x.reshape(-1)).item())
    targets_norm = float(torch.linalg.vector_norm(targets).item())
    return {
        "arm": arm,
        "passed": bool(result.converged and rel_err < 1e-4),
        "rank_delta": None,  # filled by caller after SVD
        "edges": int(edges.shape[0]),
        "relative_credit_error": rel_err,
        "residual_norm": residual_norm,
        "relative_residual": residual_norm / max(targets_norm, 1e-300),
        "iterations": result.iterations,
        "converged": result.converged,
        "credit_norm": float(torch.linalg.vector_norm(credit).item()),
        "adjoint_norm": float(torch.linalg.vector_norm(g).item()),
    }


def _operator_report(edges: torch.Tensor, f_maps: torch.Tensor, n_nodes: int,
                     settings: list[tuple[float, float, float]]) -> dict:
    delta = build_coboundary(edges, f_maps, n_nodes)
    svd = svd_delta(delta)
    singular_values = svd["s"][:svd["rank"]]

    rows = []
    for eta, rho, alpha in settings:
        reduced = joint_spectrum_from_singular_values(
            singular_values, delta.shape, eta=eta, rho=rho, alpha=alpha
        )
        dense_matrix = joint_operator_matrix(delta, eta=eta, rho=rho, alpha=alpha)
        dense_eigs = torch.linalg.eigvals(dense_matrix)
        dense_abs = dense_eigs.abs()
        dense_idx = int(torch.argmax(dense_abs).item())
        dense_leading = dense_eigs[dense_idx]
        dense_spec = float(dense_abs[dense_idx].item())
        rows.append({
            "eta": eta,
            "rho": rho,
            "alpha": alpha,
            "dense_stacked_matrix_shape": list(dense_matrix.shape),
            "dense_spectral_radius": dense_spec,
            "dense_leading_real": float(dense_leading.real.item()),
            "dense_leading_imag": float(dense_leading.imag.item()),
            "dense_leading_is_complex": bool(abs(dense_leading.imag.item()) > 1e-12),
            "reduced_spectral_radius_active": reduced["spectral_radius_active"],
            "reduced_spectral_radius_including_gauge": reduced["spectral_radius_including_gauge"],
            "reduced_leading_real": reduced["leading_real"],
            "reduced_leading_imag": reduced["leading_imag"],
            "reduced_leading_is_complex": reduced["leading_is_complex"],
            "reduction_difference": abs(dense_spec - reduced["spectral_radius_active"]),
            "neutral_gauge_dim": reduced["neutral_gauge_dim"],
            "consensus_mode_count": reduced["consensus_mode_count"],
        })

    bounds = joint_stability_alpha_window(singular_values, eta=0.5, rho=0.5)
    return {
        "rank_delta": int(svd["rank"]),
        "max_rank": int(delta.shape[0]),
        "smallest_nonzero_singular_value": (
            float(singular_values[-1].item()) if singular_values.numel() else None
        ),
        "stability_alpha_window_at_eta_0.5_rho_0.5": bounds,
        "settings": rows,
    }


def main() -> None:
    torch.set_default_dtype(torch.float64)

    # 1. Sign test first; stop if it fails.
    sign_test = two_node_sign_test()
    print("[E0 sign test]")
    print(json.dumps(sign_test, indent=2))
    if not sign_test["passed"]:
        raise SystemExit("E0 FAILED: 2-node sign test did not pass 1e-8 gate")

    # 2. Spanning tree extracted from the 7x7 grid.
    full_edges, _npos, gh, gw, n_nodes = build_grid(28, 4, 4, 4)
    tree_indices, extra_indices = topology_bases(full_edges, n_nodes)
    tree_idx_t = torch.tensor(tree_indices, dtype=torch.long)
    tree_edges = full_edges[tree_idx_t]
    d, k = 16, 8
    gen = torch.Generator(device="cpu").manual_seed(7)
    targets = torch.randn(n_nodes, d, generator=gen, dtype=torch.float64)

    generic_full = generic_sheaf_maps(len(full_edges), k, d, seed=42)
    trivial_full = trivial_sheaf_maps(len(full_edges), k, d)

    tree_reports = {}
    for arm, full_maps in (("generic_full_row_rank", generic_full),
                           ("trivial_frozen_P", trivial_full)):
        f_tree = full_maps[tree_idx_t]
        delta = build_coboundary(tree_edges, f_tree, n_nodes)
        svd = svd_delta(delta)
        report = _tree_gate_arm(arm, tree_edges, f_tree, targets)
        report["rank_delta"] = int(svd["rank"])
        report["max_rank"] = int(delta.shape[0])
        report["ker_delta_T_dim"] = int(delta.shape[0] - svd["rank"])
        tree_reports[arm] = report
        print(f"[E0 tree gate: {arm}]")
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(f"E0 FAILED: tree gate failed for {arm}")

    # 3. Operator spectrum on the generic spanning-tree sheaf.
    spectral_settings = [
        (0.5, 0.5, 0.5),   # stable, real leading
        (0.5, 0.5, 0.0),   # alpha=0 ablation, unstable proportional-only limit
        (0.5, 0.1, 0.1),   # weak penalty, slow real decay
        (0.2, 1.0, 1.0),   # stable, complex leading (oscillatory)
        (0.5, 1.0, 1.0),   # outside stable alpha window
        (0.5, 1.0, 1.13),  # inside stable window, complex leading
    ]
    generic_tree = generic_full[tree_idx_t]
    operator_report = _operator_report(tree_edges, generic_tree, n_nodes,
                                       spectral_settings)
    for row in operator_report["settings"]:
        if row["reduction_difference"] > 1e-8:
            raise SystemExit(
                f"E0 FAILED: dense/reduced spectrum mismatch {row['reduction_difference']}")

    print("[E0 generic tree operator spectra]")
    print(json.dumps(operator_report, indent=2))

    output = {
        "convention": (
            "r = -(delta x); lambda <- lambda + alpha r; "
            "credit = delta^T lambda = +nabla f"
        ),
        "dtype": "float64",
        "exact_inner_primal_solver": "Cholesky on I + rho*delta^T delta",
        "grid": {"gh": gh, "gw": gw, "n_nodes": n_nodes,
                 "n_tree_edges": len(tree_indices), "n_extra_edges": len(extra_indices),
                 "d": d, "k": k},
        "sign_test": sign_test,
        "tree_gate": tree_reports,
        "operator": operator_report,
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "e0_report.json"
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
