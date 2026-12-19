"""Final fixed-curvature anchor check: q_diag = 1 + softplus(raw)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from adaptive_consensus.config import ModelConfig
import adaptive_consensus.local_learning as ll
from experiments.phase3_train import (
    _al_local_forward, _batches, _enc_input, _load_mnist, _make_model, _patches,
)
from experiments.phase3_absorption import _ce_grad_x

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KAPPA = 1e-3


def _prior_H(enc, prior_weight, x_nodes):
    n, b, d = x_nodes.shape
    m = n * d
    hsec = (x_nodes.abs() <= KAPPA).to(x_nodes.dtype) / KAPPA
    pd = prior_weight * (enc["qdiag"][:, :b] + enc["l1"][:, :b] * hsec)  # N,B,d
    H = torch.zeros(b, m, m, device=x_nodes.device, dtype=x_nodes.dtype)
    idx = torch.arange(m, device=x_nodes.device)
    H[:, idx, idx] = pd.permute(1, 0, 2).reshape(b, m)
    return H


def _node_H(model, enc, prior_weight, x_nodes):
    n, b, d = x_nodes.shape
    m = n * d
    hp, h, logits, xin = ll.decoder_forward_manual(model.decoder.net, x_nodes)
    probs = torch.softmax(logits, dim=-1)
    w0 = model.decoder.net[0].weight
    w2 = model.decoder.net[2].weight
    mask = (hp > 0).to(x_nodes.dtype).reshape(n, b, 32)
    A = torch.einsum("ch,nbh,hd->nbcd", w2, mask, w0)
    Hlog = torch.diag_embed(probs) - probs.unsqueeze(-1) * probs.unsqueeze(-2)
    Hce = torch.einsum("nbcd,nbce,nbef->nbdf", A, Hlog, A)
    H = _prior_H(enc, prior_weight, x_nodes)
    for i in range(n):
        H[:, i * d:(i + 1) * d, i * d:(i + 1) * d] += Hce[i]
    return H


def _apply(H, delta, eta, rho, alpha, vx, vl):
    Hv = torch.bmm(H, vx.T.unsqueeze(-1)).squeeze(-1).T
    dvx = delta @ vx
    yx = vx - eta * (Hv + rho * (delta.t() @ dvx)) + eta * (delta.t() @ vl)
    yl = vl - alpha * dvx
    return yx, yl


def _power_radius(H, delta, eta, rho, alpha, n_iter=80):
    m = H.shape[1]
    p = delta.shape[0]
    g = torch.Generator(device=DEVICE).manual_seed(7)
    vx = torch.randn(m, H.shape[0], generator=g, device=DEVICE)
    vl = torch.randn(p, H.shape[0], generator=g, device=DEVICE)
    nrm = torch.sqrt((vx * vx).sum() + (vl * vl).sum())
    vx, vl = vx / nrm, vl / nrm
    lam = 0.0
    for _ in range(n_iter):
        yx, yl = _apply(H, delta, eta, rho, alpha, vx, vl)
        nrm = torch.sqrt((yx * yx).sum() + (yl * yl).sum())
        lam = float(nrm.item())
        vx, vl = yx / nrm, yl / nrm
    return lam


def _pooled_radius(model, enc, prior_weight, delta, x_nodes, y, eta, rho, alpha,
                   n_iter=60, eps=1e-3):
    """Power radius with pooled-CE Hessian-vector via centered FD of grad."""
    n, b, d = x_nodes.shape
    m = n * d
    x_flat = x_nodes.permute(0, 2, 1).reshape(m, b)
    _, hval_grad = ll.smooth_l1_value_and_grad(x_nodes)
    hsec = (x_nodes.abs() <= KAPPA).to(x_nodes.dtype) / KAPPA
    pd = prior_weight * (enc["qdiag"][:, :b] + enc["l1"][:, :b] * hsec)
    g = torch.Generator(device=DEVICE).manual_seed(7)
    vx = torch.randn(m, b, generator=g, device=DEVICE)
    vl = torch.randn(delta.shape[0], b, generator=g, device=DEVICE)
    nrm = torch.sqrt((vx * vx).sum() + (vl * vl).sum())
    vx, vl = vx / nrm, vl / nrm
    lam = 0.0
    for _ in range(n_iter):
        vx_nodes = vx.reshape(n, d, b).permute(0, 2, 1)
        xp = x_nodes + eps * vx_nodes
        xm = x_nodes - eps * vx_nodes
        _, gp, _, _ = ll.pooled_ce_and_grad_x(model.decoder.net, model.decoder.conf_head, xp, y)
        _, gm, _, _ = ll.pooled_ce_and_grad_x(model.decoder.net, model.decoder.conf_head, xm, y)
        Hv = (gp - gm) / (2 * eps) + pd * vx_nodes
        Hv_flat = Hv.permute(0, 2, 1).reshape(m, b)
        dvx = delta @ vx
        yx = vx - eta * (Hv_flat + rho * (delta.t() @ dvx)) + eta * (delta.t() @ vl)
        yl = vl - alpha * dvx
        nrm = torch.sqrt((yx * yx).sum() + (yl * yl).sum())
        lam = float(nrm.item())
        vx, vl = yx / nrm, yl / nrm
    return lam


def _metrics(tag, model, enc, x_free, x_sup, y, n, d, b, prior_weight, delta, Z, rank, free_dim,
             mode, eta, rho, alpha):
    xf, xs = x_free["x"], x_sup
    df = xs - xf
    rel_disp = float(torch.linalg.vector_norm(df).item() / torch.linalg.vector_norm(xf).item())
    proj = Z.t() @ df
    svals = torch.linalg.svdvals(proj)
    eff_rank = int((svals > 1e-3 * svals[0]).sum().item()) if svals.numel() else 0
    if mode == "node":
        ce_grad, ce_node = _ce_grad_x(model, enc, xs, y, n, d, b)
        xn = xs.reshape(n, d, b).permute(0, 2, 1)
        _, _, logits, _ = ll.decoder_forward_manual(model.decoder.net, xn)
        ce_pooled = float(F.cross_entropy(logits.mean(0), y).item())
    else:
        xn = xs.reshape(n, d, b).permute(0, 2, 1)
        losses, gx, logits, conf = ll.pooled_ce_and_grad_x(
            model.decoder.net, model.decoder.conf_head, xn, y)
        ce_grad = float(torch.linalg.vector_norm(gx).item())
        ce_node = None
        ce_pooled = float(losses.mean().item())
    # spectral radius on first 4 batch items (block diagonal over batch)
    xf4 = xf.reshape(n, d, b).permute(0, 2, 1)[:, :4]
    xs4 = xs.reshape(n, d, b).permute(0, 2, 1)[:, :4]
    Hf = _prior_H(enc, prior_weight, xf4)
    spec_free = _power_radius(Hf, delta, eta, rho, alpha)
    if mode == "node":
        Hs = _node_H(model, enc, prior_weight, xs4)
        spec_sup = _power_radius(Hs, delta, eta, rho, alpha)
    else:
        spec_sup = _pooled_radius(model, enc, prior_weight, delta, xs4, y[:4], eta, rho, alpha)
    return {
        "arm": tag, "mode": mode, "prior_weight": prior_weight,
        "relative_displacement": rel_disp,
        "projection_norm_on_ker_delta": float(torch.linalg.vector_norm(proj).item()),
        "projection_effective_rank_gt_1e-3max": eff_rank,
        "rank_delta": rank, "free_dims": free_dim,
        "ce_grad_norm_sup": ce_grad,
        "ce_node_mean_sup": ce_node,
        "pooled_ce_sup": ce_pooled,
        "spectral_radius_x_free": spec_free,
        "spectral_radius_x_sup": spec_sup,
        "x_free_norm": float(torch.linalg.vector_norm(xf).item()),
        "x_sup_norm": float(torch.linalg.vector_norm(xs).item()),
    }


def main():
    torch.set_default_dtype(torch.float32)
    cfg = ModelConfig()
    train_x, train_y, _, _ = _load_mnist(128, 1, 0)
    model = _make_model(cfg, 0)
    images, labels = next(_batches(train_x, train_y, 64, 0, 1))
    enc_in = _enc_input(model, _patches(images, cfg))
    n, d, b = model.n_agents, cfg.d, 64
    eta, rho, alpha, K = 0.005, 1.0, 1.0, 200
    with torch.no_grad():
        enc = ll.encoder_forward_manual(model.encoder, enc_in, cfg.l1_weight, qdiag_floor=1.0)
        delta = ll.build_delta_from_f(model.restriction.F.detach(), model.edge_indices, n, d)
        u, s, vh = torch.linalg.svd(delta, full_matrices=True)
        rank = int((s > s[0] * max(delta.shape) * torch.finfo(delta.dtype).eps).sum().item())
        Z = vh[rank:].t()
        free_dim = n * d - rank
        rows = []
        for pw in (0.2, 1.0, 5.0, 20.0):
            x_free = _al_local_forward(
                model, enc_in, None, K, eta, rho, alpha, False, pw, ce_weight=0.0)
            x_node = _al_local_forward(
                model, enc_in, labels, K, eta, rho, alpha, False, pw, ce_weight=1.0)
            # pooled settlement
            x0 = torch.zeros(n * d, b, device=DEVICE)
            lam0 = torch.zeros(delta.shape[0], b, device=DEVICE)
            x_pool_flat, lam_pool = ll.settle_pooled_sheaf_al(
                delta, model.decoder, x_free["enc_out"], x0, labels, lam0,
                K=K, eta=eta, rho=rho, alpha=alpha, n_nodes=n, d=d,
                prior_weight=pw, ce_weight=1.0,
            )
            rows.append(_metrics("node_ce", model, enc, x_free, x_node["x"], labels,
                                 n, d, b, pw, delta, Z, rank, free_dim, "node",
                                 eta, rho, alpha))
            rows.append(_metrics("pooled_ce", model, enc, x_free, x_pool_flat, labels,
                                 n, d, b, pw, delta, Z, rank, free_dim, "pooled",
                                 eta, rho, alpha))
        out = {
            "qdiag_floor": 1.0,
            "qdiag_min": float(enc["qdiag"].min().item()),
            "qdiag_max": float(enc["qdiag"].max().item()),
            "qdiag_mean": float(enc["qdiag"].mean().item()),
            "q_min": float(enc["q"].min().item()),
            "q_max": float(enc["q"].max().item()),
            "rank_delta": rank, "delta_rows": int(delta.shape[0]), "free_dims": free_dim,
            "K": K, "eta": eta, "rho": rho, "alpha": alpha, "batch": b,
            "rows": rows,
        }
        p = Path("experiments/outputs/final_anchor_check.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
