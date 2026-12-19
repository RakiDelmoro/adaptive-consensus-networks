"""E1: Betti-number sweep on the linear sheaf toy.

Topology sweep: spanning tree (b1=0) -> add remaining 7x7 grid edges one at a
time up to b1=36.

Arms:
* ``trivial_P``: frozen P = [I_8, 0] at both endpoints of every edge.
* ``generic``: generic random k=8 < d=16 restriction maps.

Reported per (b1, arm):
* fixed-point assembled credit error vs autograd oracle, with residual norm;
* exact-inner-ALM iterations to tolerance, spectral radii and smallest
  nonzero eigenvalue of delta * (I + rho delta^T delta)^{-1} * delta^T;
* edge-dual distance to the minimum-norm dual and dim ker(delta^T);
* rank(delta) and max possible rank E*k.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from adaptive_consensus.graph import build_grid
from experiments.oracle import true_adjoint_quadratic
from experiments.toy_sheaf import (
    build_coboundary,
    credit_error,
    exact_alm_spectrum_from_singular_values,
    generic_sheaf_maps,
    joint_spectrum_from_singular_values,
    joint_stability_alpha_window,
    min_norm_dual_from_svd,
    run_exact_alm,
    svd_delta,
    topology_bases,
    trivial_sheaf_maps,
)


RHO = 1.0
ALPHA = 1.0
TOL = 1e-10
MAX_ITER = 50000
JOINT_ETA = 0.2
JOINT_RHO = 1.0
JOINT_ALPHA = 1.0


def _evaluate_case(*, arm: str, b1: int, edges: torch.Tensor, f_maps: torch.Tensor,
                   targets: torch.Tensor, n_nodes: int, d: int, k: int) -> dict:
    delta = build_coboundary(edges, f_maps, n_nodes)
    svd = svd_delta(delta)
    rank = int(svd["rank"])
    singular_values = svd["s"][:rank]

    result = run_exact_alm(edges, f_maps, targets, rho=RHO, alpha=ALPHA,
                           tol=TOL, max_iter=MAX_ITER)
    g = true_adjoint_quadratic(result.x, targets)
    rel_credit_error, credit = credit_error(result.lam, g, delta)
    residual_norm = float(torch.linalg.vector_norm(delta @ result.x.reshape(-1)).item())
    targets_norm = float(torch.linalg.vector_norm(targets).item())

    lam_min = min_norm_dual_from_svd(svd, g)
    dual_distance = float(torch.linalg.vector_norm(result.lam - lam_min).item())
    lam_min_norm = float(torch.linalg.vector_norm(lam_min).item())
    dual_distance_rel = dual_distance / max(lam_min_norm, 1e-300)
    minnorm_credit = delta.transpose(0, 1) @ lam_min
    minnorm_credit_residual = float(
        torch.linalg.vector_norm(minnorm_credit - g.reshape(-1)).item()
    )

    # Projection of lambda onto ker(delta^T).  The dual iteration starts at 0
    # and only adds vectors in im(delta), so this should remain ~0.
    if rank > 0:
        u_basis = svd["u"][:, :rank]
        lam_gauge = result.lam - u_basis @ (u_basis.transpose(0, 1) @ result.lam)
    else:
        lam_gauge = result.lam
    lam_gauge_norm = float(torch.linalg.vector_norm(lam_gauge).item())

    exact_spec = exact_alm_spectrum_from_singular_values(
        singular_values, delta.shape, rho=RHO, alpha=ALPHA
    )
    joint_spec = joint_spectrum_from_singular_values(
        singular_values, delta.shape, eta=JOINT_ETA, rho=JOINT_RHO, alpha=JOINT_ALPHA
    )
    alpha_window = joint_stability_alpha_window(
        singular_values, eta=JOINT_ETA, rho=JOINT_RHO
    )

    return {
        "arm": arm,
        "b1": b1,
        "n_nodes": n_nodes,
        "edges": int(edges.shape[0]),
        "d": d,
        "k": k,
        "rho": RHO,
        "alpha": ALPHA,
        "joint_eta": JOINT_ETA,
        "joint_rho": JOINT_RHO,
        "joint_alpha": JOINT_ALPHA,
        "tol": TOL,
        "max_iter": MAX_ITER,
        "converged": result.converged,
        "iterations": result.iterations,
        "residual_norm": residual_norm,
        "relative_residual": residual_norm / max(targets_norm, 1e-300),
        "credit_relative_error": rel_credit_error,
        "credit_norm": float(torch.linalg.vector_norm(credit).item()),
        "adjoint_norm": float(torch.linalg.vector_norm(g).item()),
        "rank_delta": rank,
        "max_rank_Ek": int(delta.shape[0]),
        "rank_deficiency": int(delta.shape[0] - rank),
        "dim_ker_delta_T": int(delta.shape[0] - rank),
        "smallest_nonzero_singular_value": (
            float(singular_values[-1].item()) if rank else None
        ),
        "dual_distance_to_minnorm": dual_distance,
        "dual_distance_to_minnorm_relative": dual_distance_rel,
        "minnorm_dual_norm": lam_min_norm,
        "lambda_norm": float(torch.linalg.vector_norm(result.lam).item()),
        "lambda_ker_component_norm": lam_gauge_norm,
        "minnorm_credit_residual": minnorm_credit_residual,
        "exact_alm_spectral_radius_active": exact_spec["exact_alm_spectral_radius_active"],
        "exact_alm_leading_real": exact_spec["exact_alm_leading_real"],
        "smallest_nonzero_eig_G": exact_spec["smallest_nonzero_eig_G"],
        "largest_eig_G": exact_spec["largest_eig_G"],
        "joint_spectral_radius_active": joint_spec["spectral_radius_active"],
        "joint_spectral_radius_including_gauge": joint_spec["spectral_radius_including_gauge"],
        "joint_leading_real": joint_spec["leading_real"],
        "joint_leading_imag": joint_spec["leading_imag"],
        "joint_leading_is_complex": joint_spec["leading_is_complex"],
        "neutral_gauge_dim": joint_spec["neutral_gauge_dim"],
        "consensus_mode_count": joint_spec["consensus_mode_count"],
        "joint_alpha_min": alpha_window["alpha_min"],
        "joint_alpha_max": alpha_window["alpha_max"],
    }


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_plot(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [("trivial_P", "trivial P=[I8,0]"), ("generic", "generic k=8<d=16")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)

    for arm, label in arms:
        arm_rows = [r for r in rows if r["arm"] == arm]
        b1 = [r["b1"] for r in arm_rows]

        axes[0, 0].semilogy(
            b1, [max(r["credit_relative_error"], 1e-18) for r in arm_rows],
            marker="o", ms=3, label=label,
        )
        axes[0, 1].plot(
            b1, [r["iterations"] for r in arm_rows], marker="o", ms=3, label=label
        )
        axes[1, 0].plot(
            b1, [r["joint_spectral_radius_active"] for r in arm_rows],
            marker="o", ms=3, label=f"{label} joint",
        )
        axes[1, 0].plot(
            b1, [r["exact_alm_spectral_radius_active"] for r in arm_rows],
            marker="x", ms=3, linestyle="--", label=f"{label} exact ALM",
        )
        axes[1, 1].plot(
            b1, [r["dim_ker_delta_T"] for r in arm_rows],
            marker="o", ms=3, label=f"{label} dim ker(delta^T)",
        )
        axes[1, 1].plot(
            b1, [r["dual_distance_to_minnorm"] for r in arm_rows],
            marker="x", ms=3, linestyle="--", label=f"{label} dual dist",
        )

    axes[0, 0].set_title("Fixed-point credit error vs autograd")
    axes[0, 0].set_ylabel("relative error")
    axes[0, 1].set_title("Exact-inner-ALM iterations to tol")
    axes[0, 1].set_ylabel("iterations")
    axes[1, 0].set_title("Active spectral radius")
    axes[1, 0].set_ylabel("spectral radius")
    axes[1, 1].set_title("Dual non-uniqueness / minimum-norm distance")
    axes[1, 1].set_ylabel("dimension / distance")
    for ax in axes.flat:
        ax.set_xlabel("b1 = E - N + 1")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.set_default_dtype(torch.float64)

    full_edges, _npos, gh, gw, n_nodes = build_grid(28, 4, 4, 4)
    tree_indices, extra_indices = topology_bases(full_edges, n_nodes)
    d, k = 16, 8
    if len(extra_indices) != 36:
        raise RuntimeError(f"expected b1 max 36, got {len(extra_indices)}")

    gen = torch.Generator(device="cpu").manual_seed(11)
    targets = torch.randn(n_nodes, d, generator=gen, dtype=torch.float64)

    f_full = {
        "trivial_P": trivial_sheaf_maps(len(full_edges), k, d),
        "generic": generic_sheaf_maps(len(full_edges), k, d, seed=42),
    }

    rows: list[dict] = []
    for b1 in range(len(extra_indices) + 1):
        selected = tree_indices + extra_indices[:b1]
        selected_t = torch.tensor(selected, dtype=torch.long)
        edges = full_edges[selected_t]
        for arm in ("trivial_P", "generic"):
            row = _evaluate_case(
                arm=arm,
                b1=b1,
                edges=edges,
                f_maps=f_full[arm][selected_t],
                targets=targets,
                n_nodes=n_nodes,
                d=d,
                k=k,
            )
            rows.append(row)
        if b1 % 4 == 0 or b1 == 36:
            cur = {r["arm"]: r for r in rows if r["b1"] == b1}
            print(
                f"b1={b1:2d}  "
                f"trivial: it={cur['trivial_P']['iterations']:5d} "
                f"rank={cur['trivial_P']['rank_delta']}/{cur['trivial_P']['max_rank_Ek']} "
                f"err={cur['trivial_P']['credit_relative_error']:.2e} | "
                f"generic: it={cur['generic']['iterations']:5d} "
                f"rank={cur['generic']['rank_delta']}/{cur['generic']['max_rank_Ek']} "
                f"err={cur['generic']['credit_relative_error']:.2e}"
            )

    failed = [r for r in rows if not r["converged"] or not (r["credit_relative_error"] < 1e-4)]
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "e1_betti_sweep.csv"
    json_path = out_dir / "e1_betti_sweep.json"
    plot_path = out_dir / "e1_betti_sweep.png"
    _write_csv(rows, csv_path)
    _write_plot(rows, plot_path)
    payload = {
        "convention": "r = -(delta x); lambda <- lambda + alpha r; credit = delta^T lambda = +nabla f",
        "dtype": "float64",
        "exact_inner_primal_solver": "Cholesky on I + rho*delta^T delta",
        "grid": {"gh": gh, "gw": gw, "n_nodes": n_nodes, "d": d, "k": k,
                 "tree_edges": len(tree_indices), "max_b1": len(extra_indices)},
        "exact_alm": {"rho": RHO, "alpha": ALPHA, "tol": TOL, "max_iter": MAX_ITER},
        "joint_operator": {"eta": JOINT_ETA, "rho": JOINT_RHO, "alpha": JOINT_ALPHA},
        "all_converged_and_under_gate": len(failed) == 0,
        "failed_rows": [
            {"arm": r["arm"], "b1": r["b1"], "converged": r["converged"],
             "credit_relative_error": r["credit_relative_error"]}
            for r in failed
        ],
        "rows": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote {plot_path}")
    if failed:
        raise SystemExit(f"E1 had {len(failed)} non-converged / gate-failing rows")


if __name__ == "__main__":
    main()
