"""Autograd answer key for E0/E1 diagnostics.

TEST ORACLE ONLY.  This module is imported by ``experiments.e0_linear`` and
``experiments.e1_betti_sweep`` solely to compute the true adjoint
``dL/dx_i`` at a settled forward point.  It is never part of a training path.
"""

from __future__ import annotations

import torch


def true_adjoint_quadratic(x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Return ``d/dx [ 0.5 * ||x - targets||^2 ]`` at ``x`` via autograd.

    The input ``x`` is detached before differentiation so the oracle always
    measures the adjoint at the *given* settled state rather than retaining a
    graph from the primal-dual solver.
    """
    x_key = x.detach().clone().requires_grad_(True)
    loss = 0.5 * (x_key - targets).pow(2).sum()
    (grad,) = torch.autograd.grad(loss, x_key)
    return grad.detach()
