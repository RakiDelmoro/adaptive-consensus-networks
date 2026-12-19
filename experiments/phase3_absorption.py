"""Absorption diagnostic at a fixed batch: settle with CE vs without CE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from adaptive_consensus.config import ModelConfig
import adaptive_consensus.local_learning as ll
from experiments.phase3_train import _batches, _enc_input, _load_mnist, _make_model, _patches, _al_local_forward
from experiments.phase3_stability import _build_H, _power_radius


def _ce_grad_x(model, enc, x_flat, y, n, d, b):
    xn = x_flat.reshape(n, d, b).permute(0, 2, 1)
    hp, h, logits, xin = ll.decoder_forward_manual(model.decoder.net, xn)
    probs = torch.softmax(logits, dim=-1)
    onehot = F.one_hot(y, logits.shape[-1]).to(xn.dtype)
    err = probs - onehot.unsqueeze(0)
    grad_logits = err.reshape(n * b, -1)
    grad_h = grad_logits @ model.decoder.net[2].weight
    grad_h_pre = grad_h * (hp > 0).to(hp.dtype)
    gx = (grad_h_pre @ model.decoder.net[0].weight).reshape(n, b, d)
    ce = -torch.log_softmax(logits, dim=-1).gather(-1, y.view(1, b, 1).expand(n, b, 1)).squeeze(-1)
    return float(torch.linalg.vector_norm(gx).item()), float(ce.mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior-weight", type=float, default=0.2)
    ap.add_argument("--eta", type=float, default=0.2)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default="experiments/outputs/phase3_absorption.json")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float32)
    cfg = ModelConfig()
    train_x, train_y, _, _ = _load_mnist(128, 1, args.seed)
    model = _make_model(cfg, args.seed)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cuda"))
    images, labels = next(_batches(train_x, train_y, args.batch, args.seed, 1))
    enc_in = _enc_input(model, _patches(images, cfg))
    with torch.no_grad():
        enc = ll.encoder_forward_manual(model.encoder, enc_in, cfg.l1_weight)
        delta = ll.build_delta_from_f(model.restriction.F.detach(), model.edge_indices,
                                      model.n_agents, cfg.d)
        x_free = _al_local_forward(
            model, enc_in, None, args.K, args.eta, args.rho, args.alpha,
            False, args.prior_weight, ce_weight=0.0,
        )
        x_sup = _al_local_forward(
            model, enc_in, labels, args.K, args.eta, args.rho, args.alpha,
            False, args.prior_weight, ce_weight=1.0,
        )
        n, d, b = model.n_agents, cfg.d, args.batch
        xf, xs = x_free["x"], x_sup["x"]
        df = xs - xf
        rel_disp = float(torch.linalg.vector_norm(df).item() / torch.linalg.vector_norm(xf).item())
        # nullspace of delta
        u, s, vh = torch.linalg.svd(delta, full_matrices=True)
        rank = int((s > s[0] * max(delta.shape) * torch.finfo(delta.dtype).eps).sum().item())
        Z = vh[rank:].t()
        proj = Z.t() @ df  # free_dim, B
        proj_norm = float(torch.linalg.vector_norm(proj).item())
        svals = torch.linalg.svdvals(proj)
        eff_rank = int((svals > 1e-3 * svals[0]).sum().item()) if svals.numel() else 0
        free_dim = int(n * d - rank)

        # decoder metrics at both points
        def decode_metrics(out, y):
            logits = out["logits"]  # pooled (B,C)
            ce_pool = F.cross_entropy(logits, y)
            acc = float((logits.argmax(1) == y).float().mean().item())
            return {"pooled_ce": float(ce_pool.item()), "label_free_acc": acc,
                    "residual": out["residual"]}

        # CE gradient at settled points
        gce_sup, ce_node_sup = _ce_grad_x(model, enc, xs, labels, n, d, b)
        gce_free, ce_node_free = _ce_grad_x(model, enc, xf, labels, n, d, b)

        # Stability spectral radius at both settled points with smoke parameters.
        Hf = _build_H(model, enc, xf.reshape(n, d, b).permute(0, 2, 1))
        Hs = _build_H(model, enc, xs.reshape(n, d, b).permute(0, 2, 1))
        spec_free = _power_radius(Hf, delta, args.eta, args.rho, args.alpha, n_iter=100)
        spec_sup = _power_radius(Hs, delta, args.eta, args.rho, args.alpha, n_iter=100)

        out = {
            "prior_weight": args.prior_weight, "K": args.K, "eta": args.eta,
            "rho": args.rho, "alpha": args.alpha, "batch": args.batch,
            "rank_delta": rank, "free_dims": free_dim,
            "x_free_norm": float(torch.linalg.vector_norm(xf).item()),
            "x_sup_norm": float(torch.linalg.vector_norm(xs).item()),
            "relative_displacement": rel_disp,
            "projection_norm_on_ker_delta": proj_norm,
            "projection_effective_rank_gt_1e-3max": eff_rank,
            "projection_max_possible_rank": min(free_dim, b),
            "ce_grad_norm_sup": gce_sup,
            "ce_grad_norm_free": gce_free,
            "ce_node_mean_sup": ce_node_sup,
            "ce_node_mean_free": ce_node_free,
            "x_free_metrics": decode_metrics(x_free, labels),
            "x_sup_metrics": decode_metrics(x_sup, labels),
            "linearized_spectral_radius_x_free": spec_free,
            "linearized_spectral_radius_x_sup": spec_sup,
        }
        print(json.dumps(out, indent=2))
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
