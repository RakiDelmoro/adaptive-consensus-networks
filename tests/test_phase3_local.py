"""Tests for the explicit local sheaf-AL path (no Tensor.backward)."""

from __future__ import annotations

import torch

import adaptive_consensus.local_learning as ll
from experiments.phase3_train import forbid_backward


def test_local_step_runs_with_backward_guard():
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    from adaptive_consensus.config import ModelConfig
    from experiments.phase3_train import _make_model, _enc_input

    cfg = ModelConfig()
    model = _make_model(cfg, 0)
    n, b = model.n_agents, 4
    device = next(model.parameters()).device
    patches = torch.rand(n, b, cfg.patch_size ** 2, device=device)
    enc_in = _enc_input(model, patches)
    y = torch.randint(0, cfg.num_classes, (b,), device=device)

    with forbid_backward():
        with torch.no_grad():
            enc = ll.encoder_forward_manual(model.encoder, enc_in, cfg.l1_weight)
            delta = ll.build_delta_from_f(model.restriction.F.detach(), model.edge_indices, n, cfg.d)
            x = torch.zeros(n * cfg.d, b, device=device)
            lam = torch.zeros(delta.shape[0], b, device=device)
            x, lam = ll.settle_sheaf_al(
                delta, model.decoder.net, enc, x, y, lam,
                K=2, eta=0.2, rho=1.0, alpha=1.0, n_nodes=n, d=cfg.d,
            )
            grads = ll.local_parameter_gradients(
                model, enc_in, enc, x, y, lam, delta, trivial_sheaf=False,
            )
    assert grads[model.encoder.trunk[0].weight].shape == model.encoder.trunk[0].weight.shape
    assert grads[model.restriction.F].shape == model.restriction.F.shape
    assert all(torch.isfinite(g).all() for g in grads.values())
