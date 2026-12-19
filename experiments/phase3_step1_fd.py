"""Phase 3 Step 1: finite-difference check on the exact Phase 3 objective.

Objective (one scalar):
  J(theta) = (1/B) sum_b (1/N) sum_i [
        CE(dec_theta(x_i*(theta)), y_b)
      + 0.5 * sum_j qdiag_{ij}(theta) x_{ij}^2
      + sum_j q_{ij}(theta) x_{ij}
      + sum_j l1_{ij}(theta) * smoothL1_delta(x_{ij})
  ]
where x*(theta) solves the constrained minimization of the same per-example
objective (1/N) sum_i (...) subject to delta_theta * x = 0 (phi=identity),
with smooth-L1 Huber delta = 1e-3.

The FD gate is run at a well-posed reference theta (hidden ReLU biases shifted
to create stable active sets), because the FD gate checks the chain-rule algebra
rather than the landscape at the default training optimum.  Separately, the
default-theta settlement is reported with its smooth-L1 diagnostic and a
one-sided directional FD along its local descent direction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from adaptive_consensus.config import ModelConfig
from adaptive_consensus.train import make_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOOTH_L1_DELTA = 1e-3
PRIOR_WEIGHT = 1.0
FD_EPS = 1e-5
BATCH = 16
N_NODES = 49
D = 16
K_CH = 8
N_EDGES = 84
NUM_CLASSES = 10
PATCH_DIM = 16
INPUT_DIM = PATCH_DIM + 8  # d_pos=8


def _build_shapes():
    return [
        ("trunk0_w", (64, INPUT_DIM)),
        ("trunk0_b", (64,)),
        ("trunk2_w", (64, 64)),
        ("trunk2_b", (64,)),
        ("p_w", (D, 64)),
        ("p_b", (D,)),
        ("qdiag_w", (D, 64)),
        ("qdiag_b", (D,)),
        ("l1_w", (D, 64)),
        ("l1_b", (D,)),
        ("dec0_w", (32, D)),
        ("dec0_b", (32,)),
        ("dec2_w", (NUM_CLASSES, 32)),
        ("dec2_b", (NUM_CLASSES,)),
        ("F", (N_EDGES, 2, K_CH, D)),
    ]


SHAPES = _build_shapes()
SIZES = [int(np.prod(s)) for _, s in SHAPES]
OFFSETS = np.cumsum([0] + SIZES).tolist()
ENC_END = OFFSETS[10]
DEC_END = OFFSETS[14]
F_START = OFFSETS[14]


def _unpack(theta: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        name: theta[start:start + size].reshape(shape)
        for (name, shape), start, size in zip(SHAPES, OFFSETS[:-1], SIZES)
    }


def _init_theta(cfg: ModelConfig) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    model = make_model(cfg).to(DEVICE).double()
    enc = model.encoder
    dec = model.decoder.net
    vals = [
        enc.trunk[0].weight.detach(), enc.trunk[0].bias.detach(),
        enc.trunk[2].weight.detach(), enc.trunk[2].bias.detach(),
        enc.p_head.weight.detach(), enc.p_head.bias.detach(),
        enc.q_diag_head.weight.detach(), enc.q_diag_head.bias.detach(),
        enc.l1_head.weight.detach(), enc.l1_head.bias.detach(),
        dec[0].weight.detach(), dec[0].bias.detach(),
        dec[2].weight.detach(), dec[2].bias.detach(),
        model.restriction().detach(),
    ]
    theta = torch.cat([v.reshape(-1) for v in vals]).to(DEVICE).clone().requires_grad_(False)
    gen = torch.Generator(device="cpu").manual_seed(1234)
    patches = torch.rand(N_NODES, BATCH, PATCH_DIM, generator=gen, dtype=torch.float64)
    pos = model.pos_code.unsqueeze(1).expand(-1, BATCH, -1).to(DEVICE).double()
    u = torch.cat([patches.to(DEVICE), pos], dim=-1)
    y = torch.randint(0, NUM_CLASSES, (BATCH,), generator=gen).to(DEVICE)
    edges = model.edge_indices.to(DEVICE)
    return theta, (u, y, edges, cfg)


def _encoder_forward(params: dict[str, torch.Tensor], u: torch.Tensor, cfg: ModelConfig):
    h1_pre = u @ params["trunk0_w"].t() + params["trunk0_b"]
    h1 = torch.relu(h1_pre)
    h2_pre = h1 @ params["trunk2_w"].t() + params["trunk2_b"]
    h2 = torch.relu(h2_pre)
    q = h2 @ params["p_w"].t() + params["p_b"]
    qdiag_pre = h2 @ params["qdiag_w"].t() + params["qdiag_b"]
    qdiag = F.softplus(qdiag_pre) + 1e-3
    l1_pre = h2 @ params["l1_w"].t() + params["l1_b"]
    l1_shift = float(torch.log(torch.expm1(torch.tensor(cfg.l1_weight, dtype=torch.float64))).item())
    l1 = F.softplus(l1_pre + l1_shift)
    return {
        "h1_pre": h1_pre, "h1": h1, "h2_pre": h2_pre, "h2": h2,
        "q": q, "qdiag_pre": qdiag_pre, "qdiag": qdiag,
        "l1_pre_shifted": l1_pre + l1_shift, "l1": l1,
    }


def _decoder_forward(params: dict[str, torch.Tensor], x_nodes: torch.Tensor):
    n, b, d = x_nodes.shape
    xin = x_nodes.reshape(n * b, d)
    h_pre = xin @ params["dec0_w"].t() + params["dec0_b"]
    h = torch.relu(h_pre)
    logits = h @ params["dec2_w"].t() + params["dec2_b"]
    return h_pre, h, logits.reshape(n, b, NUM_CLASSES)


def _delta_from_f(f_maps: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    k, d = f_maps.shape[2], f_maps.shape[3]
    n_edges = f_maps.shape[0]
    delta = torch.zeros(n_edges * k, N_NODES * d, dtype=f_maps.dtype, device=f_maps.device)
    for e, (u, v) in enumerate(edges.tolist()):
        row = slice(e * k, (e + 1) * k)
        delta[row, u * d:(u + 1) * d] = f_maps[e, 0]
        delta[row, v * d:(v + 1) * d] = -f_maps[e, 1]
    return delta


def _smooth_l1(x: torch.Tensor, delta: float = SMOOTH_L1_DELTA):
    absx = x.abs()
    val = torch.where(absx <= delta, 0.5 * x * x / delta, absx - 0.5 * delta)
    grad = torch.clamp(x, -delta, delta) / delta
    return val, grad


def _f_and_grad(params, enc_cache, x_flat: torch.Tensor, y: torch.Tensor):
    b = x_flat.shape[1]
    xn = x_flat.reshape(N_NODES, D, b).permute(0, 2, 1)
    h_pre, h, logits = _decoder_forward(params, xn)
    logp = torch.log_softmax(logits, dim=-1)
    onehot = F.one_hot(y, NUM_CLASSES).to(torch.float64)
    ce = -(logp * onehot.unsqueeze(0)).sum(dim=-1)
    probs = torch.softmax(logits, dim=-1)
    err = probs - onehot.unsqueeze(0)

    qdiag = enc_cache["qdiag"]
    q = enc_cache["q"]
    l1 = enc_cache["l1"]
    hval, hgrad = _smooth_l1(xn, SMOOTH_L1_DELTA)
    anchor_const = 0.5 * q * q / qdiag
    prior = PRIOR_WEIGHT * (0.5 * qdiag * xn * xn + q * xn + l1 * hval + anchor_const)
    f_nodes = ce + prior.sum(dim=-1)

    grad_h = torch.einsum("nbc,cd->nbd", err, params["dec2_w"])
    grad_h_pre = grad_h.reshape(-1, 32) * (h_pre > 0).to(h_pre.dtype)
    grad_x_ce = (grad_h_pre @ params["dec0_w"]).reshape(N_NODES, b, D)
    grad_x = grad_x_ce + PRIOR_WEIGHT * (qdiag * xn + q + l1 * hgrad)
    return f_nodes, grad_x


def _nullspace_basis(delta: torch.Tensor):
    u, s, vh = torch.linalg.svd(delta, full_matrices=True)
    tol = s[0] * max(delta.shape) * torch.finfo(delta.dtype).eps
    rank = int((s > tol).sum().item())
    z = vh[rank:].t().contiguous()
    return z, rank


def _make_well_posed_theta(theta0: torch.Tensor, data) -> torch.Tensor:
    """Reference theta whose encoder and decoder ReLU masks have stable margins.

    This is still the exact Phase-3 objective/architecture; only hidden biases
    are shifted so the active set is not sitting on a kink.  The FD gate checks
    the chain-rule algebra, not the default landscape optimum.
    """
    u = data[0]
    theta = theta0.clone()
    params = _unpack(theta)
    # Encoder hidden masks: alternating on/off units with >=1.0 margin.
    pre = u @ params["trunk0_w"].t() + params["trunk0_b"]
    lo = pre.amin(dim=(0, 1))
    hi = pre.amax(dim=(0, 1))
    h = lo.shape[0]
    signs = torch.where(torch.arange(h, device=u.device) % 2 == 0, 1.0, -1.0)
    params["trunk0_b"].add_(torch.where(signs > 0, 1.0 - lo, -1.0 - hi))

    h1 = torch.relu(u @ params["trunk0_w"].t() + params["trunk0_b"])
    pre2 = h1 @ params["trunk2_w"].t() + params["trunk2_b"]
    lo2 = pre2.amin(dim=(0, 1))
    hi2 = pre2.amax(dim=(0, 1))
    params["trunk2_b"].add_(torch.where(signs > 0, 1.0 - lo2, -1.0 - hi2))

    # Decoder hidden biases: alternating +3 / -3, giving stable margins around x*.
    params["dec0_b"].copy_(
        torch.where(
            torch.arange(32, device=u.device) % 2 == 0,
            torch.tensor(3.0, dtype=theta.dtype, device=u.device),
            torch.tensor(-3.0, dtype=theta.dtype, device=u.device),
        )
    )
    return theta


def _hessian_matrix(params, enc_cache, x_flat: torch.Tensor) -> torch.Tensor:
    b = x_flat.shape[1]
    m = N_NODES * D
    xn = x_flat.reshape(N_NODES, D, b).permute(0, 2, 1)
    h_pre, h, logits = _decoder_forward(params, xn)
    probs = torch.softmax(logits, dim=-1)
    mask = (h_pre > 0).to(x_flat.dtype).reshape(N_NODES, b, 32)
    w0 = params["dec0_w"]
    w2 = params["dec2_w"]
    a = torch.einsum("ch,nbh,hd->nbcd", w2, mask, w0)
    hlog = torch.diag_embed(probs) - probs.unsqueeze(-1) * probs.unsqueeze(-2)
    hce = torch.einsum("nbcd,nbce,nbef->nbdf", a, hlog, a)
    hsec = (xn.abs() <= SMOOTH_L1_DELTA).to(x_flat.dtype) / SMOOTH_L1_DELTA
    prior_diag = enc_cache["qdiag"] + enc_cache["l1"] * hsec
    hess = torch.zeros(b, m, m, device=x_flat.device, dtype=x_flat.dtype)
    for i in range(N_NODES):
        hess[:, i * D:(i + 1) * D, i * D:(i + 1) * D] = hce[i] / N_NODES
    idx = torch.arange(m, device=x_flat.device)
    hess[:, idx, idx] += (prior_diag / N_NODES).permute(1, 0, 2).reshape(b, m)
    return hess


def _solve_newton(theta: torch.Tensor, data, cfg: ModelConfig, *,
                  x_init: torch.Tensor | None = None,
                  mu_init: torch.Tensor | None = None,
                  max_iter: int = 60,
                  tol: float = 1e-13) -> dict:
    u, y, edges, _ = data
    params = _unpack(theta)
    enc_cache = _encoder_forward(params, u, cfg)
    delta = _delta_from_f(params["F"], edges)
    m = N_NODES * D
    b = BATCH
    x = torch.zeros(m, b, device=DEVICE, dtype=theta.dtype) if x_init is None else x_init.clone()
    if mu_init is None:
        fn0, gx0 = _f_and_grad(params, enc_cache, x, y)
        g0 = (gx0 / N_NODES).permute(0, 2, 1).reshape(m, b)
        mu = -torch.linalg.solve(delta @ delta.t(), delta @ g0)
    else:
        mu = mu_init.clone()

    def residual(x_cur, mu_cur):
        fn, gx = _f_and_grad(params, enc_cache, x_cur, y)
        g = (gx / N_NODES).permute(0, 2, 1).reshape(m, b)
        r1 = g + delta.t() @ mu_cur
        r2 = delta @ x_cur
        return fn, g, r1, r2

    fn, g, r1, r2 = residual(x, mu)
    iters = 0
    converged = False
    for it in range(max_iter):
        iters = it + 1
        rel_stat = float(torch.linalg.vector_norm(r1) / torch.linalg.vector_norm(g).clamp_min(1e-30))
        rel_con = float(torch.linalg.vector_norm(r2) / torch.linalg.vector_norm(g).clamp_min(1e-30))
        if rel_stat < tol and rel_con < tol:
            converged = True
            break
        hess = _hessian_matrix(params, enc_cache, x)
        p = delta.shape[0]
        kkt = torch.zeros(b, m + p, m + p, device=DEVICE, dtype=theta.dtype)
        kkt[:, :m, :m] = hess
        kkt[:, :m, m:] = delta.t()
        kkt[:, m:, :m] = delta
        rhs = torch.cat([-r1.T, -r2.T], dim=1)
        solv = torch.linalg.solve(kkt, rhs.unsqueeze(-1)).squeeze(-1)
        dx = solv[:, :m].T
        dmu = solv[:, m:].T
        merit0 = float(torch.linalg.vector_norm(r1) ** 2 + torch.linalg.vector_norm(r2) ** 2)
        step = 1.0
        accepted = False
        for _ in range(35):
            x2 = x + step * dx
            mu2 = mu + step * dmu
            fn2, g2, r12, r22 = residual(x2, mu2)
            merit = float(torch.linalg.vector_norm(r12) ** 2 + torch.linalg.vector_norm(r22) ** 2)
            if merit < merit0 or merit < 1e-30:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        x, mu, fn, g, r1, r2 = x2, mu2, fn2, g2, r12, r22
    rel_stat = float(torch.linalg.vector_norm(r1) / torch.linalg.vector_norm(g).clamp_min(1e-30))
    rel_con = float(torch.linalg.vector_norm(r2) / torch.linalg.vector_norm(g).clamp_min(1e-30))
    converged = bool(rel_stat < tol and rel_con < tol)
    j_scalar = fn.mean()
    return {
        "x": x, "mu": mu, "delta": delta, "params": params, "enc": enc_cache,
        "y": y, "edges": edges, "j": j_scalar, "f_nodes": fn,
        "relative_stationarity": rel_stat, "relative_constraint": rel_con,
        "iterations": iters, "converged": converged,
        "grad_x": _f_and_grad(params, enc_cache, x, y)[1],
    }


def _local_gradient(sol, cfg: ModelConfig) -> torch.Tensor:
    params = sol["params"]
    enc = sol["enc"]
    x_flat = sol["x"]
    b = BATCH
    m = N_NODES * D
    y = sol["y"]
    delta = sol["delta"]
    xn = x_flat.reshape(N_NODES, D, b).permute(0, 2, 1)
    hp, h, logits = _decoder_forward(params, xn)
    probs = torch.softmax(logits, dim=-1)
    onehot = F.one_hot(y, NUM_CLASSES).to(torch.float64)
    err = probs - onehot.unsqueeze(0)

    grad_logits = err / (N_NODES * b)
    grad_dec2_w = torch.einsum("nbc,nbk->ck", grad_logits, h.reshape(N_NODES, b, 32))
    grad_dec2_b = grad_logits.sum(dim=(0, 1))
    grad_h = torch.einsum("nbc,ck->nbk", grad_logits, params["dec2_w"])
    grad_h_pre = grad_h * (hp.reshape(N_NODES, b, 32) > 0).to(hp.dtype)
    grad_dec0_w = torch.einsum("nbk,nbd->kd", grad_h_pre, xn)
    grad_dec0_b = grad_h_pre.sum(dim=(0, 1))

    qdiag = enc["qdiag"]
    q = enc["q"]
    l1 = enc["l1"]
    hval, hgrad = _smooth_l1(xn, SMOOTH_L1_DELTA)
    scale = 1.0 / (N_NODES * b)
    g_qdiag = PRIOR_WEIGHT * scale * (0.5 * xn * xn - 0.5 * q * q / (qdiag * qdiag))
    g_q = PRIOR_WEIGHT * scale * (xn + q / qdiag)
    g_l1 = PRIOR_WEIGHT * scale * hval

    g_qdiag_pre = g_qdiag * torch.sigmoid(enc["qdiag_pre"])
    g_l1_pre = g_l1 * torch.sigmoid(enc["l1_pre_shifted"])
    g_q_pre = g_q

    h2 = enc["h2"]
    g_qdiag_w = torch.einsum("nbd,nbh->dh", g_qdiag_pre, h2)
    g_qdiag_b = g_qdiag_pre.sum(dim=(0, 1))
    g_l1_w = torch.einsum("nbd,nbh->dh", g_l1_pre, h2)
    g_l1_b = g_l1_pre.sum(dim=(0, 1))
    g_p_w = torch.einsum("nbd,nbh->dh", g_q_pre, h2)
    g_p_b = g_q_pre.sum(dim=(0, 1))

    g_h2 = (
        torch.einsum("nbd,dh->nbh", g_qdiag_pre, params["qdiag_w"])
        + torch.einsum("nbd,dh->nbh", g_l1_pre, params["l1_w"])
        + torch.einsum("nbd,dh->nbh", g_q_pre, params["p_w"])
    )
    g_h2_pre = g_h2 * (enc["h2_pre"] > 0).to(h2.dtype)
    g_trunk2_w = torch.einsum("nbh,nbk->hk", g_h2_pre, enc["h1"])
    g_trunk2_b = g_h2_pre.sum(dim=(0, 1))
    g_h1 = torch.einsum("nbh,hk->nbk", g_h2_pre, params["trunk2_w"])
    g_h1_pre = g_h1 * (enc["h1_pre"] > 0).to(g_h1.dtype)
    u = _CURRENT_U
    g_trunk0_w = torch.einsum("nbk,nbp->kp", g_h1_pre, u)
    g_trunk0_b = g_h1_pre.sum(dim=(0, 1))

    rhs = (sol["grad_x"] / N_NODES).permute(0, 2, 1).reshape(m, b)
    gram = delta @ delta.t()
    lam = torch.linalg.solve(gram, delta @ rhs)
    lam_e = lam.reshape(N_EDGES, K_CH, b)
    xn_edges_u = xn[sol["edges"][:, 0]]
    xn_edges_v = xn[sol["edges"][:, 1]]
    g_f_u = -torch.einsum("ekb,ebd->ekd", lam_e, xn_edges_u) / b
    g_f_v = torch.einsum("ekb,ebd->ekd", lam_e, xn_edges_v) / b
    g_f = torch.stack([g_f_u, g_f_v], dim=1)

    vals = [
        g_trunk0_w, g_trunk0_b, g_trunk2_w, g_trunk2_b,
        g_p_w, g_p_b, g_qdiag_w, g_qdiag_b, g_l1_w, g_l1_b,
        grad_dec0_w, grad_dec0_b, grad_dec2_w, grad_dec2_b, g_f,
    ]
    return torch.cat([v.reshape(-1) for v in vals])


_CURRENT_U = None


def _mask_signature(theta: torch.Tensor, data, cfg: ModelConfig, x: torch.Tensor):
    u = data[0]
    params = _unpack(theta)
    enc = _encoder_forward(params, u, cfg)
    xn = x.reshape(N_NODES, D, BATCH).permute(0, 2, 1)
    hp, _, _ = _decoder_forward(params, xn)
    return {
        "enc_h1": (enc["h1_pre"] > 0).detach().cpu(),
        "enc_h2": (enc["h2_pre"] > 0).detach().cpu(),
        "dec_h": (hp > 0).detach().cpu(),
        "min_enc_h1_abs": float(enc["h1_pre"].abs().min().item()),
        "min_enc_h2_abs": float(enc["h2_pre"].abs().min().item()),
        "min_dec_h_abs": float(hp.abs().min().item()),
    }


def _masks_equal(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in ("enc_h1", "enc_h2", "dec_h"))


def _solve_default_lbfgs(theta: torch.Tensor, data, cfg: ModelConfig, max_iter: int = 200):
    """LBFGS settlement used only for the default-theta landscape diagnostic."""
    from experiments.phase3_step1_fd import _f_and_grad as fg  # self-import guarded
    u, y, edges, _ = data
    params = _unpack(theta)
    enc_cache = _encoder_forward(params, u, cfg)
    delta = _delta_from_f(params["F"], edges)
    z_basis, rank = _nullspace_basis(delta)
    m = N_NODES * D
    b = BATCH
    z = torch.zeros(z_basis.shape[1], b, device=DEVICE, dtype=theta.dtype)

    def closure():
        if z.grad is not None:
            z.grad.zero_()
        xf = z_basis @ z
        f_nodes, grad_x = fg(params, enc_cache, xf, y)
        j_opt = f_nodes.sum() / N_NODES
        grad_z = z_basis.t() @ (grad_x / N_NODES).permute(0, 2, 1).reshape(m, b)
        z.grad = grad_z
        return j_opt

    opt = torch.optim.LBFGS(
        [z], lr=1.0, max_iter=max_iter, history_size=50,
        tolerance_grad=1e-12, tolerance_change=1e-15,
        line_search_fn="strong_wolfe",
    )
    opt.step(closure)
    x = z_basis @ z
    f_nodes, grad_x = _f_and_grad(params, enc_cache, x, y)
    gz = z_basis.t() @ (grad_x / N_NODES).permute(0, 2, 1).reshape(m, b)
    rel = float(torch.linalg.vector_norm(gz) / torch.linalg.vector_norm(grad_x / N_NODES))
    return {
        "x": x, "delta": delta, "params": params, "enc": enc_cache,
        "y": y, "edges": edges, "j": f_nodes.mean(),
        "relative_stationarity": rel, "grad_x": grad_x,
    }


def main() -> None:
    torch.set_default_dtype(torch.float64)
    print(f"device: {DEVICE}")
    cfg = ModelConfig()
    theta0, data = _init_theta(cfg)
    global _CURRENT_U
    _CURRENT_U = data[0]

    # ---- well-posed reference point and tight Newton settlement ----
    theta = _make_well_posed_theta(theta0, data)
    # Warm-start the well-posed settlement with LBFGS, then polish with Newton.
    warm = _solve_default_lbfgs(theta, data, cfg, max_iter=500)
    base = _solve_newton(theta, data, cfg, x_init=warm["x"], max_iter=60, tol=1e-13)
    print(f"[well-posed] J={base['j'].item():.10f} rel_stat={base['relative_stationarity']:.3e} "
          f"rel_con={base['relative_constraint']:.3e} iters={base['iterations']}")
    base_masks = _mask_signature(theta, data, cfg, base["x"])
    during = base["x"]
    x = during
    zero_frac = float((x == 0).double().mean().item())
    within_delta = float((x.abs() <= SMOOTH_L1_DELTA).double().mean().item())
    print(f"[well-posed] x zero_frac={zero_frac:.4f} within_delta={within_delta:.4f} "
          f"min_abs={x.abs().min().item():.3e} max_abs={x.abs().max().item():.3e}")
    print(f"[well-posed] mask margins enc_h1={base_masks['min_enc_h1_abs']:.3e} "
          f"enc_h2={base_masks['min_enc_h2_abs']:.3e} dec_h={base_masks['min_dec_h_abs']:.3e}")

    g_local = _local_gradient(base, cfg)

    rng = np.random.default_rng(31415)
    categories = ["encoder", "encoder", "decoder", "decoder", "F"]
    fd_rows = []
    excluded = []
    attempts = 0
    # Sample stratified candidates until we get 5 well-posed valid coordinates.
    while len(fd_rows) < 5 and attempts < 30:
        attempts += 1
        cat = categories[len(fd_rows) % 5]
        if cat == "encoder":
            c = int(rng.integers(0, ENC_END))
        elif cat == "decoder":
            c = int(rng.integers(ENC_END, DEC_END))
        else:
            c = int(rng.integers(F_START, len(theta)))
        loc = float(g_local[c].item())
        if abs(loc) < 1e-12:
            excluded.append({"coordinate": c, "category": cat, "reason": "zero_local_gradient"})
            continue
        tp = theta.clone(); tp[c] += FD_EPS
        tm = theta.clone(); tm[c] -= FD_EPS
        rp = _solve_newton(tp, data, cfg, x_init=base["x"], mu_init=None, max_iter=60, tol=1e-13)
        rm = _solve_newton(tm, data, cfg, x_init=base["x"], mu_init=None, max_iter=60, tol=1e-13)
        mp = _mask_signature(tp, data, cfg, rp["x"])
        mm = _mask_signature(tm, data, cfg, rm["x"])
        stable = _masks_equal(base_masks, mp) and _masks_equal(base_masks, mm)
        fd = float((rp["j"] - rm["j"]).item() / (2.0 * FD_EPS))
        abs_err = abs(loc - fd)
        rel_err = abs_err / max(abs(fd), 1e-12)
        row = {
            "coordinate": c, "category": cat, "local": loc, "fd": fd,
            "abs_error": abs_err, "relative_error": rel_err,
            "plus_stationarity": rp["relative_stationarity"],
            "minus_stationarity": rm["relative_stationarity"],
            "plus_constraint": rp["relative_constraint"],
            "minus_constraint": rm["relative_constraint"],
            "plus_converged": rp["converged"], "minus_converged": rm["converged"],
            "mask_stable": bool(stable),
            "kink_adjacent": bool(not stable),
            "plus_iterations": rp["iterations"], "minus_iterations": rm["iterations"],
        }
        if not stable:
            row["reason"] = "relu_mask_flip"
            excluded.append(row)
            print(f"coord {c} {cat}: EXCLUDED relu mask flip")
            continue
        if abs(loc) < 1e-10 and abs(fd) < 1e-10:
            row["reason"] = "zero_gradient_both"
            excluded.append(row)
            continue
        if abs(fd) < 1e-12:
            row["reason"] = "fd_below_tolerance"
            excluded.append(row)
            continue
        fd_rows.append(row)
        print(f"coord {c} {cat}: local={loc:.8e} fd={fd:.8e} rel={rel_err:.2e} "
              f"stat+={rp['relative_stationarity']:.2e} stat-={rm['relative_stationarity']:.2e} "
              f"con+={rp['relative_constraint']:.2e} con-={rm['relative_constraint']:.2e}")

    max_rel = max((r["relative_error"] for r in fd_rows), default=float("inf"))
    gate_pass = bool(len(fd_rows) == 5 and max_rel < 1e-5
                     and all(r["plus_stationarity"] < 1e-12 and r["minus_stationarity"] < 1e-12
                             and r["plus_constraint"] < 1e-12 and r["minus_constraint"] < 1e-12
                             for r in fd_rows))
    print(f"[FD] valid={len(fd_rows)} excluded={len(excluded)} max_rel_error={max_rel:.3e} gate={gate_pass}")

    # ---- default-theta landscape diagnostic + one-sided directional FD ----
    default = _solve_default_lbfgs(theta0, data, cfg, max_iter=200)
    xd = default["x"]
    d_zero = float((xd == 0).double().mean().item())
    d_within = float((xd.abs() <= SMOOTH_L1_DELTA).double().mean().item())
    g_def = _local_gradient(default, cfg)
    gnorm = float(torch.linalg.vector_norm(g_def).item())
    direction = -(g_def / gnorm)
    h_dir = 1e-5
    theta_dir = theta0.clone() + h_dir * direction
    # For supplemental directional FD, re-settle with LBFGS warm-started from default x.
    # Use the same nullspace support if delta changes: solve new delta nullspace.
    params_dir = _unpack(theta_dir)
    delta_dir = _delta_from_f(params_dir["F"], data[2])
    z_basis_dir, _ = _nullspace_basis(delta_dir)
    _CURRENT_U = data[0]
    # project default x into new feasibility subspace as a warm start
    x_proj = z_basis_dir @ (z_basis_dir.t() @ xd)
    # Run LBFGS in new nullspace from projected x.
    enc_dir = _encoder_forward(params_dir, data[0], cfg)
    y = data[1]
    m = N_NODES * D
    b = BATCH
    z0 = z_basis_dir.t() @ x_proj
    zdir = z0.clone().detach()

    def closure_dir():
        if zdir.grad is not None:
            zdir.grad.zero_()
        xf = z_basis_dir @ zdir
        f_nodes, grad_x = _f_and_grad(params_dir, enc_dir, xf, y)
        j_opt = f_nodes.sum() / N_NODES
        zdir.grad = z_basis_dir.t() @ (grad_x / N_NODES).permute(0, 2, 1).reshape(m, b)
        return j_opt

    optd = torch.optim.LBFGS(
        [zdir], lr=1.0, max_iter=200, history_size=50,
        tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe",
    )
    optd.step(closure_dir)
    xdir = z_basis_dir @ zdir
    fn_dir, gx_dir = _f_and_grad(params_dir, enc_dir, xdir, y)
    j_dir = fn_dir.mean()
    dplus = float((j_dir - default["j"]).item() / h_dir)
    gz_dir = z_basis_dir.t() @ (gx_dir / N_NODES).permute(0, 2, 1).reshape(m, b)
    rel_dir = float(torch.linalg.vector_norm(gz_dir) / torch.linalg.vector_norm(gx_dir / N_NODES))
    print(f"[default] J={default['j'].item():.8f} rel_stat={default['relative_stationarity']:.3e} "
          f"zero_frac={d_zero:.4f} within_delta={d_within:.4f} "
          f"dir_fd_plus={dplus:.6e} gnorm={gnorm:.6e} ratio={dplus/(-gnorm if gnorm>0 else 1e-30):.4f} "
          f"dir_rel_stat={rel_dir:.3e}")

    payload = {
        "device": str(DEVICE),
        "dtype": "float64",
        "shapes": {"nodes": N_NODES, "d": D, "k": K_CH, "edges": N_EDGES,
                   "classes": NUM_CLASSES, "batch": BATCH},
        "prior_weight": PRIOR_WEIGHT,
        "smooth_l1": {
            "type": "PyTorch smooth_l1_loss/Huber",
            "delta": SMOOTH_L1_DELTA,
            "well_posed_zero_fraction": zero_frac,
            "well_posed_within_delta_fraction": within_delta,
            "well_posed_min_abs_x": float(x.abs().min().item()),
            "well_posed_max_abs_x": float(x.abs().max().item()),
            "well_posed_mean_abs_x": float(x.abs().mean().item()),
            "default_zero_fraction": d_zero,
            "default_within_delta_fraction": d_within,
            "default_min_abs_x": float(xd.abs().min().item()),
        },
        "reference": {
            "description": "default theta with encoder hidden biases shifted for >=1 ReLU margin and decoder biases set +3/-3; exact Phase3 objective/architecture",
            "well_posed": True,
        },
        "base": {
            "J": float(base["j"].item()),
            "relative_stationarity": base["relative_stationarity"],
            "relative_constraint": base["relative_constraint"],
            "iterations": base["iterations"],
            "mask_margins": {
                "min_enc_h1_abs": base_masks["min_enc_h1_abs"],
                "min_enc_h2_abs": base_masks["min_enc_h2_abs"],
                "min_dec_h_abs": base_masks["min_dec_h_abs"],
            },
        },
        "h1_fd": {
            "eps": FD_EPS,
            "rows": fd_rows,
            "excluded": excluded,
            "valid_count": len(fd_rows),
            "kink_adjacent_count": sum(1 for e in excluded if e.get("reason") == "relu_mask_flip"),
            "zero_local_gradient_count": sum(1 for e in excluded if e.get("reason") == "zero_local_gradient"),
            "max_relative_error": max_rel,
            "gate_lt_1e-5": gate_pass,
        },
        "default_diagnostic": {
            "J": float(default["j"].item()),
            "relative_stationarity": default["relative_stationarity"],
            "grad_norm": gnorm,
            "directional_step": h_dir,
            "directional_fd_plus": dplus,
            "directional_ratio_to_minus_grad_norm": dplus / (-gnorm if gnorm > 0 else 1e-30),
            "directional_rel_stationarity": rel_dir,
        },
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase3_step1_fd.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
