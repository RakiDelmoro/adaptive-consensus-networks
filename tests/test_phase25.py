"""Unit tests for Phase 2.5 conditioning, nonlinear, and acceleration helpers."""

from __future__ import annotations

import torch

from experiments.a_conditioning import random_connected_graph
from experiments.b_nonlinear import _tanh_forward_kkt
from experiments.c_acceleration import _run_anderson
from experiments.oracle import true_adjoint_quadratic
from experiments.toy_sheaf import (
    build_coboundary,
    generic_sheaf_maps,
    run_exact_alm,
)


def test_random_connected_graph_expected_size_and_connectivity():
    edges = random_connected_graph(49, 84, seed=123)
    assert edges.shape == (84, 2)
    pairs = {tuple(sorted(p)) for p in edges.tolist()}
    assert len(pairs) == 84
    assert all(u != v for u, v in pairs)

    adj = [[] for _ in range(49)]
    for u, v in pairs:
        adj[u].append(v)
        adj[v].append(u)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    assert len(seen) == 49


def test_tanh_kkt_credit_matches_autograd_on_small_cycle():
    torch.set_default_dtype(torch.float64)
    edges = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.long)
    f_maps = generic_sheaf_maps(3, 1, 2, seed=0)
    targets = torch.tensor(
        [[0.3, -0.2], [0.5, 0.1], [-0.4, 0.6]], dtype=torch.float64
    )
    delta = build_coboundary(edges, f_maps, 3)
    fwd = _tanh_forward_kkt(delta, targets, max_iter=200)
    assert fwd["relative_constraint_residual"] < 1e-10
    assert fwd["relative_stationarity"] < 1e-8

    x = fwd["x"]
    g = true_adjoint_quadratic(x, targets)
    deriv = 1.0 - torch.tanh(x.reshape(-1)).pow(2)
    credit = (deriv * (delta.transpose(0, 1) @ fwd["lam"])).reshape_as(targets)
    rel_err = torch.linalg.vector_norm(credit - g) / torch.linalg.vector_norm(g)
    assert rel_err.item() < 1e-8


def test_anderson_preserves_small_cycle_fixed_point():
    torch.set_default_dtype(torch.float64)
    edges = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.long)
    f_maps = generic_sheaf_maps(3, 1, 2, seed=0)
    targets = torch.tensor(
        [[0.3, -0.2], [0.5, 0.1], [-0.4, 0.6]], dtype=torch.float64
    )
    delta = build_coboundary(edges, f_maps, 3)
    base = run_exact_alm(edges, f_maps, targets, rho=1.0, alpha=1.0,
                         tol=1e-10, max_iter=5000)
    acc = _run_anderson(delta, targets, rho=1.0, alpha=1.0, tol=1e-10,
                        max_iter=5000, m=5)
    assert acc["converged"]
    assert acc["iterations"] <= base.iterations
    rel_x = torch.linalg.vector_norm(acc["x"] - base.x) / torch.linalg.vector_norm(base.x)
    rel_lam = torch.linalg.vector_norm(acc["lam"] - base.lam) / torch.linalg.vector_norm(base.lam)
    assert rel_x.item() < 1e-6
    assert rel_lam.item() < 1e-5
