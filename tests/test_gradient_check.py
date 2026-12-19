"""Permanent Task H envelope/finite-difference gradient check."""

from __future__ import annotations

def test_task_h_local_gradient_matches_fd_and_autograd():
    from experiments.h_gradient_check import run_check

    report = run_check(n_coords=5)
    base = report["parameters"]
    assert base["base_relative_residual"] < 1e-12
    assert report["h1_finite_difference"]["gate_lt_1e-5"]
    assert report["h1_finite_difference"]["max_relative_error"] < 1e-5
    assert report["h2_autograd_converged"]["gate_cos_gt_0.999"]
    assert report["h2_autograd_converged"]["cosine_local_vs_autograd"] > 0.999
