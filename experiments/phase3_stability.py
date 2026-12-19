"""F1: linearized stability of the actual Phase-3 joint sheaf-AL iteration.

Operator on stacked (x, lambda):
  x' = x - eta*(g(x) - delta^T (lambda + rho*r)),  r = -delta x
  lambda' = lambda + alpha*r
Linearization at a point x0:
  [I - eta*(H + rho*delta^T delta),   eta*delta^T]
  [-alpha*delta,                       I          ]
where H = Hessian_x of the actual raw local objective (decoder CE Hessian +
prior diagonal, including smooth-L1 curvature and Gaussian anchor constant is
independent of x).  Spectral radius estimated by batched power iteration,
checked by dense eigenvalues for selected settings.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from adaptive_consensus.config import ModelConfig
import adaptive_consensus.local_learning as ll
from experiments.phase3_train import _batches, _enc_input, _load_mnist, _make_model, _patches

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 4
PRIOR_WEIGHT = 0.2
KAPPA = 1e-3


def _build_H(model, enc, x_nodes):
    """Raw Hessian of local objective wrt x: (B, M, M)."""
    n, b, d = x_nodes.shape
    m = n * d
    hp, h, logits, xin = ll.decoder_forward_manual(model.decoder.net, x_nodes)
    probs = torch.softmax(logits, dim=-1)
    w0 = model.decoder.net[0].weight
    w2 = model.decoder.net[2].weight
    mask = (hp > 0).to(x_nodes.dtype).reshape(n, b, 32)
    A = torch.einsum("ch,nbh,hd->nbcd", w2, mask, w0)  # N,B,C,d
    Hlog = torch.diag_embed(probs) - probs.unsqueeze(-1) * probs.unsqueeze(-2)
    Hce = torch.einsum("nbcd,nbce,nbef->nbdf", A, Hlog, A)  # N,B,d,d
    hsec = (x_nodes.abs() <= KAPPA).to(x_nodes.dtype) / KAPPA
    pd = PRIOR_WEIGHT * (enc["qdiag"] + enc["l1"] * hsec)  # N,B,d
    H = torch.zeros(b, m, m, device=x_nodes.device, dtype=x_nodes.dtype)
    for i in range(n):
        H[:, i * d:(i + 1) * d, i * d:(i + 1) * d] = Hce[i]
    idx = torch.arange(m, device=x_nodes.device)
    H[:, idx, idx] += pd.permute(1, 0, 2).reshape(b, m)
    return H


def _apply(H, delta, eta, rho, alpha, vx, vl):
    # vx: M,B; vl: P,B
    Hv = torch.bmm(H, vx.T.unsqueeze(-1)).squeeze(-1).T
    dvx = delta @ vx
    yx = vx - eta * (Hv + rho * (delta.t() @ dvx)) + eta * (delta.t() @ vl)
    yl = vl - alpha * dvx
    return yx, yl


def _power_radius(H, delta, eta, rho, alpha, n_iter=120):
    m, b = H.shape[1], H.shape[0]
    p = delta.shape[0]
    g = torch.Generator(device=DEVICE).manual_seed(7)
    vx = torch.randn(m, b, generator=g, device=DEVICE)
    vl = torch.randn(p, b, generator=g, device=DEVICE)
    nrm = torch.sqrt((vx * vx).sum() + (vl * vl).sum())
    vx = vx / nrm
    vl = vl / nrm
    lam_last = 0.0
    for _ in range(n_iter):
        yx, yl = _apply(H, delta, eta, rho, alpha, vx, vl)
        nrm = torch.sqrt((yx * yx).sum() + (yl * yl).sum())
        lam_last = float(nrm.item())
        vx = yx / nrm
        vl = yl / nrm
    return lam_last


def _dense_radius(H, delta, eta, rho, alpha, batch_index=0):
    m, p = H.shape[1], delta.shape[0]
    K = torch.zeros(m + p, m + p, dtype=H.dtype, device=H.device)
    K[:m, :m] = torch.eye(m, dtype=H.dtype, device=H.device) - eta * (
        H[batch_index] + rho * (delta.t() @ delta)
    )
    K[:m, m:] = eta * delta.t()
    K[m:, :m] = -alpha * delta
    K[m:, m:] = torch.eye(p, dtype=H.dtype, device=H.device)
    eig = torch.linalg.eigvals(K)
    idx = torch.argmax(eig.abs())
    lead = eig[idx]
    return float(lead.abs().item()), float(lead.real.item()), float(lead.imag.item())


def main():
    torch.set_default_dtype(torch.float32)
    cfg = ModelConfig()
    train_x, train_y, _, _ = _load_mnist(64, 1, 0)
    model = _make_model(cfg, 0)
    images, labels = next(_batches(train_x, train_y, BATCH, 0, 1))
    enc_in = _enc_input(model, _patches(images, cfg))
    with torch.no_grad():
        enc = ll.encoder_forward_manual(model.encoder, enc_in, cfg.l1_weight)
        delta = ll.build_delta_from_f(model.restriction.F.detach(), model.edge_indices,
                                      model.n_agents, cfg.d)
        n, b, d = model.n_agents, BATCH, cfg.d
        # Linearize at the prior minimizer (no CE) and at x=0.
        q = enc["q"]
        qdiag = enc["qdiag"]
        x_prior_nodes = -q / qdiag  # (N,B,d)
        x_prior_flat = x_prior_nodes.permute(0, 2, 1).reshape(n * d, b)
        H0 = _build_H(model, enc, torch.zeros(n, b, d, device=DEVICE))
        Hf = _build_H(model, enc, x_prior_nodes)
        sv = torch.linalg.svdvals(delta)
        rank = int((sv > 1e-5).sum().item())

    grid = []
    for eta in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
        for rho in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
            for alpha in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
                r0 = _power_radius(H0, delta, eta, rho, alpha, n_iter=80)
                rf = _power_radius(Hf, delta, eta, rho, alpha, n_iter=80)
                grid.append({
                    "eta": eta, "rho": rho, "alpha": alpha,
                    "rho_spec_x0": r0, "rho_spec_xprior": rf,
                    "stable_x0": r0 < 1.0, "stable_xprior": rf < 1.0,
                })
    stable = [g for g in grid if g["stable_x0"] and g["stable_xprior"]]
    print(f"rank(delta)={rank}/{delta.shape[0]}; free dims={n*d-rank}")
    print(f"grid total={len(grid)} stable={len(stable)}")
    # Report slices at rho=1 and eta values.
    for eta in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        row = [g for g in grid if g["eta"] == eta and g["rho"] == 1.0]
        print("eta", eta, "rho=1:",
              " ".join(f"a{g['alpha']}:{g['rho_spec_xprior']:.3f}" for g in row))
    # Dense eigenvalue check at reference setting eta=0.2,rho=1,alpha=1 and a stable one.
    checks = []
    for eta, rho, alpha in ((0.2, 1.0, 1.0), (0.05, 1.0, 0.5), (0.02, 1.0, 0.2)):
        r, re, im = _dense_radius(Hf, delta, eta, rho, alpha)
        checks.append({"eta": eta, "rho": rho, "alpha": alpha,
                       "dense_spec_radius": r, "lead_real": re, "lead_imag": im,
                       "complex_leading": bool(abs(im) > 1e-6)})
        print("dense", eta, rho, alpha, "radius", r, "lead", re, im)
    out = {
        "prior_weight": PRIOR_WEIGHT, "batch": BATCH,
        "rank_delta": rank, "delta_rows": int(delta.shape[0]),
        "free_dims": int(n * d - rank),
        "grid": grid, "stable_count": len(stable),
        "dense_checks": checks,
    }
    p = Path("experiments/outputs/phase3_stability.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
