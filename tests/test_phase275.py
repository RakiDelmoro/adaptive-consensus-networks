"""Smoke tests for Phase 2.75 tiny training helpers."""

from __future__ import annotations

import torch

from adaptive_consensus.graph import build_grid
import experiments.f_tiny_train as tiny
from experiments.toy_sheaf import build_coboundary, generic_sheaf_maps


def test_tiny_local_step_finite_and_updates_parameters():
    torch.set_default_dtype(torch.float64)
    edges, _npos, _gh, _gw, n = build_grid(16, 4, 4, 4)
    edges = edges.to(tiny.DEVICE)
    f_maps = generic_sheaf_maps(len(edges), tiny.K_CH, tiny.D, seed=7, device=tiny.DEVICE)
    delta = build_coboundary(edges, f_maps, tiny.N_NODES)
    assert delta.shape == (24 * tiny.K_CH, tiny.N_NODES * tiny.D)

    gen = torch.Generator(device="cpu").manual_seed(0)
    u = torch.randn(4, tiny.N_NODES, tiny.INPUT_DIM, generator=gen, dtype=torch.float64)
    u = u.to(tiny.DEVICE).permute(1, 0, 2)
    y = torch.tensor([0, 1, 2, 0], dtype=torch.long, device=tiny.DEVICE)

    net = tiny.TinySheafNet(seed=0).to(tiny.DEVICE)
    before = net.Wr.detach().clone()
    loss, gvec, x_nodes, t_nodes = tiny._local_step(net, delta, u, y, K=3)
    assert torch.isfinite(loss)
    assert torch.isfinite(gvec).all()
    assert x_nodes.shape == (tiny.N_NODES, 4, tiny.D)
    assert t_nodes.shape == (tiny.N_NODES, 4, tiny.D)
    assert torch.linalg.vector_norm(gvec).item() > 0

    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    opt.step()
    assert not torch.allclose(before, net.Wr.detach())
