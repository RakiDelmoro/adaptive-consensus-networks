"""Explicit local sheaf augmented-Lagrangian learning rule.

No autograd graph is built here: all forward/backward algebra is written out
with detached parameters so local training can run under ``torch.no_grad()``.
The encoder's two-layer MLP still contains a small explicit local chain rule
(cached ReLU masks); the claim is *no global backward pass / no BPTT through
the unrolled solver*, not that the encoder MLP has no local backward pass.

Convention (matches experiments/phase3_step1_fd.py):
  delta x row for edge e=(u,v):  +F[e,0] x_u - F[e,1] x_v       (P x M)
  r = -delta x                                                   (P,B)
  sigma = lambda + rho * r
  primal step: x <- x - eta * (grad_f(x) - delta^T sigma)
  dual step:   lambda <- lambda + alpha * r
At r=0, grad_f = delta^T lambda (the positive credit convention).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SMOOTH_L1_DELTA = 1e-3


def smooth_l1_value_and_grad(x: torch.Tensor, delta: float = SMOOTH_L1_DELTA):
    absx = x.abs()
    val = torch.where(absx <= delta, 0.5 * x * x / delta, absx - 0.5 * delta)
    grad = torch.clamp(x, -delta, delta) / delta
    return val, grad


def build_delta_from_f(f_maps: torch.Tensor, edges: torch.Tensor,
                       n_nodes: int, d: int) -> torch.Tensor:
    k = f_maps.shape[2]
    n_edges = f_maps.shape[0]
    delta = torch.zeros(n_edges * k, n_nodes * d, dtype=f_maps.dtype, device=f_maps.device)
    for e, (u, v) in enumerate(edges.tolist()):
        row = slice(e * k, (e + 1) * k)
        delta[row, u * d:(u + 1) * d] = f_maps[e, 0]
        delta[row, v * d:(v + 1) * d] = -f_maps[e, 1]
    return delta


def encoder_forward_manual(encoder, enc_in: torch.Tensor, l1_init: float,
                           qdiag_floor: float = 1.0):
    """Manual forward for SharedEncoder (lasso mode). Works with or without grad."""
    w0 = encoder.trunk[0].weight
    b0 = encoder.trunk[0].bias
    w2 = encoder.trunk[2].weight
    b2 = encoder.trunk[2].bias
    h1_pre = enc_in @ w0.t() + b0
    h1 = torch.relu(h1_pre)
    h2_pre = h1 @ w2.t() + b2
    h2 = torch.relu(h2_pre)
    q = h2 @ encoder.p_head.weight.t() + encoder.p_head.bias
    qdiag_pre = h2 @ encoder.q_diag_head.weight.t() + encoder.q_diag_head.bias
    qdiag = F.softplus(qdiag_pre) + qdiag_floor
    l1_shift = float(torch.log(torch.expm1(torch.tensor(l1_init, dtype=enc_in.dtype))).item())
    l1_pre_shifted = h2 @ encoder.l1_head.weight.t() + encoder.l1_head.bias + l1_shift
    l1 = F.softplus(l1_pre_shifted)
    return {
        "h1_pre": h1_pre, "h1": h1, "h2_pre": h2_pre, "h2": h2,
        "q": q, "qdiag_pre": qdiag_pre, "qdiag": qdiag,
        "l1_pre_shifted": l1_pre_shifted, "l1": l1,
        "l1_init": l1_init,
    }


def _confidence_forward_manual(conf_head, xin: torch.Tensor):
    """Manual forward for SharedDecoder.conf_head (2-layer ReLU MLP)."""
    w0, b0 = conf_head[0].weight, conf_head[0].bias
    w2, b2 = conf_head[2].weight, conf_head[2].bias
    h_pre = xin @ w0.t() + b0
    h = torch.relu(h_pre)
    raw = h @ w2.t() + b2
    return h_pre, h, raw, torch.sigmoid(raw)


def pooled_ce_and_grad_x(decoder_net, conf_head, x_nodes: torch.Tensor,
                         y: torch.Tensor | None):
    """Repo confidence-weighted pooled CE and explicit dCE/dx_i.

    Uses the same fused vote as AdaptiveConsensusModel.forward:
      w_i = (conf_i + 1e-6) / sum_j (conf_j + 1e-6)
      fused = sum_i w_i softmax(logits_i),  loss = -log(fused_y)
    The returned gradient is per-example summed over the batch (the reported
    loss is the batch mean).
    """
    n, b, d = x_nodes.shape
    h_pre, h, logits, xin = decoder_forward_manual(decoder_net, x_nodes)
    conf_pre1, conf_h1, conf_raw, conf = _confidence_forward_manual(conf_head, xin)
    conf = conf.reshape(n, b, 1)
    probs = torch.softmax(logits, dim=-1)
    if y is None:
        losses = torch.zeros(b, dtype=x_nodes.dtype, device=x_nodes.device)
        grad_x = torch.zeros_like(x_nodes)
        return losses, grad_x, logits, conf
    eps = 1e-6
    a = conf.squeeze(-1) + eps                       # (N,B)
    w = a / a.sum(dim=0, keepdim=True)               # (N,B)
    fused = (probs * w.unsqueeze(-1)).sum(dim=0)     # (B,C)
    losses = -torch.log(fused.gather(-1, y[:, None]).squeeze(-1).clamp_min(1e-8))
    dL_df = torch.zeros_like(fused)                  # per-example derivative
    dL_df.scatter_(1, y[:, None], -1.0 / fused.gather(-1, y[:, None]).clamp_min(1e-8))
    # d loss / d probs_i = w_i * dL_df
    g_probs = w.unsqueeze(-1) * dL_df.unsqueeze(0)   # (N,B,C)
    g_w = (dL_df.unsqueeze(0) * probs).sum(dim=-1)   # (N,B)
    gw_dot_w = (w * g_w).sum(dim=0, keepdim=True)     # (1,B)
    g_conf = w * (g_w - gw_dot_w)                    # (N,B)
    g_conf_raw = (g_conf * (conf.squeeze(-1) * (1.0 - conf.squeeze(-1)))).reshape(-1, 1)
    wc0, wc2 = conf_head[0].weight, conf_head[2].weight
    g_conf_h = g_conf_raw @ wc2
    g_conf_pre = g_conf_h * (conf_pre1 > 0).to(xin.dtype)
    g_x_conf = (g_conf_pre @ wc0).reshape(n, b, d)
    # logits -> decoder MLP -> x
    dot = (g_probs * probs).sum(dim=-1, keepdim=True)
    g_logits = probs * (g_probs - dot)               # (N,B,C)
    g_h = g_logits.reshape(n * b, -1) @ decoder_net[2].weight
    g_h_pre = g_h * (h_pre > 0).to(xin.dtype)
    g_x_logits = (g_h_pre @ decoder_net[0].weight).reshape(n, b, d)
    return losses, g_x_logits + g_x_conf, logits, conf


def settle_pooled_sheaf_al(delta: torch.Tensor, decoder, enc_out, x_flat: torch.Tensor,
                           y: torch.Tensor | None, lam: torch.Tensor, *,
                           K: int, eta: float, rho: float, alpha: float,
                           n_nodes: int, d: int, prior_weight: float = 1.0,
                           ce_weight: float = 1.0):
    """Sheaf-AL settlement with pooled confidence-weighted CE supervision."""
    m = n_nodes * d
    b = x_flat.shape[1]
    if lam is None:
        lam = torch.zeros(delta.shape[0], b, dtype=x_flat.dtype, device=x_flat.device)
    qdiag = enc_out["qdiag"]
    q = enc_out["q"]
    l1 = enc_out["l1"]
    for _ in range(K):
        x_nodes = x_flat.reshape(n_nodes, d, b).permute(0, 2, 1)
        if ce_weight != 0.0 and y is not None:
            _losses, g_ce, _logits, _conf = pooled_ce_and_grad_x(
                decoder.net, decoder.conf_head, x_nodes, y)
            g_ce = ce_weight * g_ce
        else:
            g_ce = torch.zeros_like(x_nodes)
        _hval, hgrad = smooth_l1_value_and_grad(x_nodes)
        grad_x = g_ce + prior_weight * (qdiag * x_nodes + q + l1 * hgrad)
        grad_flat = grad_x.permute(0, 2, 1).reshape(m, b)
        r = -(delta @ x_flat)
        sigma = lam + rho * r
        credit = delta.t() @ sigma
        x_flat = x_flat - eta * (grad_flat - credit)
        lam = lam + alpha * r
    return x_flat, lam


def decoder_forward_manual(decoder_net, x_nodes: torch.Tensor):
    """Manual logits-MLP forward for SharedDecoder.net (ReLU MLP)."""
    n, b, d = x_nodes.shape
    xin = x_nodes.reshape(n * b, d)
    w1 = decoder_net[0].weight
    b1 = decoder_net[0].bias
    w2 = decoder_net[2].weight
    b2 = decoder_net[2].bias
    h_pre = xin @ w1.t() + b1
    h = torch.relu(h_pre)
    logits = h @ w2.t() + b2
    return h_pre, h, logits.reshape(n, b, -1), xin


def f_and_grad_x(decoder_net, enc_out, x_nodes: torch.Tensor, y: torch.Tensor | None,
                 prior_weight: float = 1.0, ce_weight: float = 1.0,
                 prior_qdiag: float | None = None, prior_l1: float = 0.0):
    """Per-node local objective f_i and explicit df_i/dx_i (raw, not /N)."""
    n, b, d = x_nodes.shape
    h_pre, h, logits, xin = decoder_forward_manual(decoder_net, x_nodes)
    if ce_weight != 0.0 and y is not None:
        logp = torch.log_softmax(logits, dim=-1)
        onehot = F.one_hot(y, logits.shape[-1]).to(x_nodes.dtype)
        ce = -(logp * onehot.unsqueeze(0)).sum(dim=-1)  # (N,B)
        probs = torch.softmax(logits, dim=-1)
        err = probs - onehot.unsqueeze(0)               # (N,B,C)
    else:
        ce = torch.zeros(logits.shape[:-1], dtype=x_nodes.dtype, device=x_nodes.device)
        probs = None
        err = None
    qdiag = enc_out["qdiag"] if prior_qdiag is None else torch.full_like(enc_out["qdiag"], prior_qdiag)
    q = enc_out["q"]
    l1 = enc_out["l1"] if prior_qdiag is None else torch.full_like(enc_out["l1"], prior_l1)
    hval, hgrad = smooth_l1_value_and_grad(x_nodes)
    anchor_const = 0.5 * q * q / qdiag
    prior = 0.5 * qdiag * x_nodes * x_nodes + q * x_nodes + l1 * hval + anchor_const
    f_nodes = ce + prior_weight * prior.sum(dim=-1)
    # ce gradient wrt x
    if ce_weight != 0.0 and y is not None:
        grad_logits = ce_weight * err.reshape(n * b, -1)
        grad_h = grad_logits @ decoder_net[2].weight
        grad_h_pre = grad_h * (h_pre > 0).to(h_pre.dtype)
        grad_x_ce = (grad_h_pre @ decoder_net[0].weight).reshape(n, b, d)
    else:
        grad_x_ce = torch.zeros_like(x_nodes)
    grad_x = grad_x_ce + prior_weight * (qdiag * x_nodes + q + l1 * hgrad)
    return f_nodes, grad_x


def settle_sheaf_al(delta: torch.Tensor, decoder_net, enc_out, x_flat: torch.Tensor,
                    y: torch.Tensor | None, lam: torch.Tensor, *, K: int, eta: float,
                    rho: float, alpha: float, n_nodes: int, d: int,
                    prior_weight: float = 1.0, ce_weight: float = 1.0,
                    prior_qdiag: float | None = None, prior_l1: float = 0.0):
    """Joint primal-dual sheaf-AL settlement (single primal + dual step)."""
    m = n_nodes * d
    b = x_flat.shape[1]
    if lam is None:
        lam = torch.zeros(delta.shape[0], b, dtype=x_flat.dtype, device=x_flat.device)
    for _ in range(K):
        x_nodes = x_flat.reshape(n_nodes, d, b).permute(0, 2, 1)
        _f, grad_x = f_and_grad_x(
            decoder_net, enc_out, x_nodes, y, prior_weight, ce_weight,
            prior_qdiag=prior_qdiag, prior_l1=prior_l1,
        )
        grad_flat = grad_x.permute(0, 2, 1).reshape(m, b)
        r = -(delta @ x_flat)
        sigma = lam + rho * r
        credit = delta.t() @ sigma
        grad = grad_flat - credit
        x_flat = x_flat - eta * grad
        lam = lam + alpha * r
    return x_flat, lam


def local_parameter_gradients(model, enc_in: torch.Tensor, enc_out: dict,
                              x_flat: torch.Tensor, y: torch.Tensor,
                              lam: torch.Tensor, delta: torch.Tensor,
                              *, trivial_sheaf: bool = False,
                              prior_weight: float = 1.0,
                              prior_qdiag: float | None = None,
                              prior_l1: float = 0.0) -> dict:
    """Envelope/three-factor gradients of J=(1/(N B)) sum f_i at settled x*."""
    enc = model.encoder
    dec = model.decoder.net
    n, b, d = x_flat.shape[0] // model.cfg.d, x_flat.shape[1], model.cfg.d
    if n != model.n_agents:
        raise ValueError("x_flat shape mismatch")
    scale = 1.0 / (n * b)
    x_nodes = x_flat.reshape(n, d, b).permute(0, 2, 1)
    hval, hgrad = smooth_l1_value_and_grad(x_nodes)

    grads = {}

    # ---------------- encoder explicit local chain rule ----------------
    qdiag = enc_out["qdiag"] if prior_qdiag is None else torch.full_like(enc_out["qdiag"], prior_qdiag)
    q = enc_out["q"]
    l1 = enc_out["l1"] if prior_qdiag is None else torch.full_like(enc_out["l1"], prior_l1)
    if prior_qdiag is None:
        g_qdiag = prior_weight * scale * (0.5 * x_nodes * x_nodes - 0.5 * q * q / (qdiag * qdiag))
        g_l1 = prior_weight * scale * hval
    else:
        g_qdiag = torch.zeros_like(x_nodes)
        g_l1 = torch.zeros_like(x_nodes)
    g_q = prior_weight * scale * (x_nodes + q / qdiag)
    g_qdiag_pre = g_qdiag * torch.sigmoid(enc_out["qdiag_pre"])
    g_l1_pre = g_l1 * torch.sigmoid(enc_out["l1_pre_shifted"])
    g_q_pre = g_q
    h1 = enc_out["h1"]
    h2 = enc_out["h2"]
    g_qdiag_w = torch.einsum("nbd,nbh->dh", g_qdiag_pre, h2)
    g_qdiag_b = g_qdiag_pre.sum(dim=(0, 1))
    g_l1_w = torch.einsum("nbd,nbh->dh", g_l1_pre, h2)
    g_l1_b = g_l1_pre.sum(dim=(0, 1))
    g_p_w = torch.einsum("nbd,nbh->dh", g_q_pre, h2)
    g_p_b = g_q_pre.sum(dim=(0, 1))
    g_h2 = (
        torch.einsum("nbd,dh->nbh", g_qdiag_pre, enc.q_diag_head.weight)
        + torch.einsum("nbd,dh->nbh", g_l1_pre, enc.l1_head.weight)
        + torch.einsum("nbd,dh->nbh", g_q_pre, enc.p_head.weight)
    )
    g_h2_pre = (g_h2 * (enc_out["h2_pre"] > 0).to(h2.dtype)).reshape(n * b, -1)
    h1_flat = h1.reshape(n * b, -1)
    g_trunk2_w = g_h2_pre.t() @ h1_flat
    g_trunk2_b = g_h2_pre.sum(dim=0)
    g_h1 = (g_h2_pre @ enc.trunk[2].weight).reshape(n, b, -1)
    g_h1_pre = (g_h1 * (enc_out["h1_pre"] > 0).to(h1.dtype)).reshape(n * b, -1)
    enc_in_flat = enc_in.reshape(n * b, -1)
    g_trunk0_w = g_h1_pre.t() @ enc_in_flat
    g_trunk0_b = g_h1_pre.sum(dim=0)

    grads[enc.trunk[0].weight] = g_trunk0_w
    grads[enc.trunk[0].bias] = g_trunk0_b
    grads[enc.trunk[2].weight] = g_trunk2_w
    grads[enc.trunk[2].bias] = g_trunk2_b
    grads[enc.p_head.weight] = g_p_w
    grads[enc.p_head.bias] = g_p_b
    grads[enc.q_diag_head.weight] = g_qdiag_w
    grads[enc.q_diag_head.bias] = g_qdiag_b
    grads[enc.l1_head.weight] = g_l1_w
    grads[enc.l1_head.bias] = g_l1_b

    # ---------------- decoder logits MLP explicit backward ----------------
    h_pre, h, logits, xin = decoder_forward_manual(dec, x_nodes)
    probs = torch.softmax(logits, dim=-1)
    onehot = F.one_hot(y, logits.shape[-1]).to(x_nodes.dtype)
    grad_logits = scale * (probs - onehot.unsqueeze(0))  # (N,B,C)
    grad_logits_flat = grad_logits.reshape(n * b, -1)
    h_flat = h
    g_dec2_w = grad_logits_flat.t() @ h_flat
    g_dec2_b = grad_logits_flat.sum(dim=0)
    g_h = grad_logits_flat @ dec[2].weight
    g_h_pre = g_h * (h_pre > 0).to(h_pre.dtype)
    g_dec0_w = g_h_pre.t() @ xin
    g_dec0_b = g_h_pre.sum(dim=0)
    grads[dec[0].weight] = g_dec0_w
    grads[dec[0].bias] = g_dec0_b
    grads[dec[2].weight] = g_dec2_w
    grads[dec[2].bias] = g_dec2_b

    # ---------------- restriction maps via dual multiplier ----------------
    if not trivial_sheaf:
        edges = model.edge_indices
        k = model.cfg.k
        lam_e = lam.reshape(edges.shape[0], k, b)
        xu = x_nodes[edges[:, 0]]
        xv = x_nodes[edges[:, 1]]
        g_f_u = -torch.einsum("ekb,ebd->ekd", lam_e, xu) / (n * b)
        g_f_v = torch.einsum("ekb,ebd->ekd", lam_e, xv) / (n * b)
        grads[model.restriction.F] = torch.stack([g_f_u, g_f_v], dim=1)

    return grads
