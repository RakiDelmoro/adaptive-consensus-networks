"""Unit tests for the E0/E1 linear sheaf toy."""

from __future__ import annotations

import torch

from experiments.e0_linear import two_node_sign_test
from experiments.oracle import true_adjoint_quadratic
from experiments.toy_sheaf import (
    build_coboundary,
    credit_error,
    joint_operator_matrix,
    joint_spectrum_from_singular_values,
    run_exact_alm,
    svd_delta,
    trivial_sheaf_maps,
)


def test_two_node_hand_computed_sign_gate():
    result = two_node_sign_test()
    assert result["passed"]
    assert result["max_abs_credit_error"] < 1e-8
    assert result["lambda_error"] < 1e-8


def test_cycle_trivial_sheaf_credit_and_gauge():
    dtype = torch.float64
    edges = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long)
    d, k = 2, 1
    f_maps = trivial_sheaf_maps(4, k, d, dtype=dtype)
    targets = torch.tensor(
        [[1.0, 0.2], [2.0, -0.1], [0.5, 0.3], [-0.2, 0.4]], dtype=dtype
    )

    result = run_exact_alm(edges, f_maps, targets, rho=1.0, alpha=1.0,
                           tol=1e-12, max_iter=20000)
    delta = build_coboundary(edges, f_maps, n_nodes=4)
    svd = svd_delta(delta)

    assert result.converged
    assert svd["rank"] == 3              # (N-1) * k
    assert delta.shape[0] - svd["rank"] == 1  # b1 * k

    g = true_adjoint_quadratic(result.x, targets)
    rel_err, _credit = credit_error(result.lam, g, delta)
    assert rel_err < 1e-8

    # Dual ascent from lambda=0 stays in im(delta), leaving no gauge component.
    u_basis = svd["u"][:, :svd["rank"]]
    gauge = result.lam - u_basis @ (u_basis.transpose(0, 1) @ result.lam)
    assert torch.linalg.vector_norm(gauge).item() < 1e-10


def test_joint_operator_block_reduction_matches_dense():
    dtype = torch.float64
    edges = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.long)
    f_maps = trivial_sheaf_maps(3, 1, 2, dtype=dtype)
    delta = build_coboundary(edges, f_maps, n_nodes=3)
    svd = svd_delta(delta)
    singular_values = svd["s"][:svd["rank"]]

    eta, rho, alpha = 0.5, 0.5, 0.5
    dense = torch.linalg.eigvals(
        joint_operator_matrix(delta, eta=eta, rho=rho, alpha=alpha)
    )
    dense_spec = float(dense.abs().max().item())
    reduced = joint_spectrum_from_singular_values(
        singular_values, delta.shape, eta=eta, rho=rho, alpha=alpha
    )
    assert reduced["neutral_gauge_dim"] == 1
    assert abs(dense_spec - reduced["spectral_radius_including_gauge"]) < 1e-10
