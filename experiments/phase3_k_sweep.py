"""Phase 3 Step 3 helper: local-gradient cosine vs K=2000 reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from adaptive_consensus.config import ModelConfig
import adaptive_consensus.local_learning as ll
from experiments.phase3_train import (
    _batches, _enc_input, _load_mnist, _make_model, _patches, _al_local_forward,
)


@torch.no_grad()
def _grad_vector(model, enc_in, y, K, eta, rho, alpha, prior_weight):
    out = _al_local_forward(model, enc_in, y, K, eta, rho, alpha, False, prior_weight)
    grads = ll.local_parameter_gradients(
        model, enc_in, out["enc_out"], out["x"], y, out["lam"], out["delta"],
        trivial_sheaf=False, prior_weight=prior_weight,
    )
    vec = torch.cat([grads[p].detach().reshape(-1) for p in
                     list(model.encoder.parameters()) + list(model.decoder.net.parameters())
                     + [model.restriction.F]])
    return vec, out["residual"], float(out["f_nodes"].mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-subset", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta", type=float, default=0.2)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--prior-weight", type=float, default=0.05)
    ap.add_argument("--ks", default="50,200,1000,2000")
    ap.add_argument("--out", default="experiments/outputs/phase3_k_cosine.json")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float32)
    cfg = ModelConfig()
    train_x, train_y, _, _ = _load_mnist(args.train_subset, 64, args.seed)
    model = _make_model(cfg, args.seed)
    images, labels = next(_batches(train_x, train_y, 64, args.seed, 1))
    patches = _patches(images, cfg)
    enc_in = _enc_input(model, patches)
    ks = [int(x) for x in args.ks.split(",")]
    vals = {}
    vecs = {}
    for K in ks:
        vec, res, f = _grad_vector(
            model, enc_in, labels, K, args.eta, args.rho, args.alpha, args.prior_weight
        )
        vecs[K] = vec
        vals[K] = {"residual": res, "settle_loss": f, "grad_norm": float(vec.norm().item())}
    ref = vecs[2000]
    for K in ks:
        if K == 2000:
            cos = 1.0
            rel = 0.0
        else:
            v = vecs[K]
            cos = float(torch.dot(v, ref).item() / (v.norm() * ref.norm() + 1e-30))
            rel = float((v - ref).norm().item() / (ref.norm().item() + 1e-30))
        vals[K]["cosine_vs_K2000"] = cos
        vals[K]["rel_grad_error_vs_K2000"] = rel
        print(f"K={K:4d} cos={cos:.8f} rel_grad_err={rel:.3e} "
              f"residual={vals[K]['residual']:.3e}")
    out = {
        "seed": args.seed, "train_subset": args.train_subset, "batch_size": 64,
        "eta": args.eta, "rho": args.rho, "alpha": args.alpha,
        "prior_weight": args.prior_weight, "reference_K": 2000, "results": vals,
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
