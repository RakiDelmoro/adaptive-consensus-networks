"""Phase 2.85 Task H: finite-difference and autograd correctness checks.

Scalar objective checked (one scalar J):
    J(theta) = (1 / (B N)) * sum_{b=1..B} sum_{i=1..N}
               [ alpha/2 * ||x_i*(theta) - t_i(theta)||^2
                 + beta * CE(W x_i*(theta) + b_c, y_b) ]
where x*(theta) is the exact constrained minimizer of the same bracket
subject to delta_theta * tanh(x) = 0, and theta = (encoder MLP, readout
W,b, restriction maps F).

Local theta-gradient rule (envelope theorem):
  * readout: partial derivative of the CE term at fixed x*
  * encoder: partial derivative through the anchor term (t-x), chain-ruled
    explicitly through the 2-layer MLP with cached ReLU masks
  * F: Lagrange multiplier sensitivity of the constraint:
       dJ/dF_{u,e} = -(1/B) sum_b lambda_{e,b} phi(x_{u,b})^T
       dJ/dF_{v,e} = +(1/B) sum_b lambda_{e,b} phi(x_{v,b})^T
with lambda = -mu from the standard KKT multiplier sign convention.

Settlement for this check: unrolled Newton KKT solve on a fixed 4x4 / d=8 /
k=4 / tanh / 3-class / batch-16 float64 batch, to relative residual < 1e-12.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from adaptive_consensus.graph import build_grid
from experiments.toy_sheaf import generic_sheaf_maps

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_NODES = 16
D = 8
K_CH = 4
NUM_CLASSES = 3
INPUT_DIM = 4
HIDDEN = 16
BATCH = 16
ALPHA_ANCHOR = 0.5
BETA_CLASS = 1.0
ETA = 0.2
RHO = 1.0
ALPHA_DUAL = 1.0
TOL = 1e-12
FD_EPS = 1e-5


def _grid_edges():
    edges, _npos, _gh, _gw, n = build_grid(16, 4, 4, 4)
    assert n == N_NODES
    return edges.to(DEVICE)


def _delta_from_f(f_maps: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    # f_maps: (E,2,k,d); differentiable w.r.t. f_maps.
    n_edges = f_maps.shape[0]
    k, d = f_maps.shape[2], f_maps.shape[3]
    delta = torch.zeros(n_edges * k, N_NODES * d, dtype=f_maps.dtype, device=f_maps.device)
    for e, (u, v) in enumerate(edges.tolist()):
        row = slice(e * k, (e + 1) * k)
        delta[row, u * d:(u + 1) * d] = f_maps[e, 0]
        delta[row, v * d:(v + 1) * d] = -f_maps[e, 1]
    return delta


SHAPES = [
    ("W1", (HIDDEN, INPUT_DIM)),
    ("b1", (HIDDEN,)),
    ("W2", (D, HIDDEN)),
    ("b2", (D,)),
    ("Wr", (NUM_CLASSES, D)),
    ("br", (NUM_CLASSES,)),
    ("F", (len(_grid_edges()), 2, K_CH, D)),
]
SIZES = [int(np.prod(s)) for _, s in SHAPES]
OFFSETS = np.cumsum([0] + SIZES).tolist()


def _init_theta(seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w1 = torch.randn(HIDDEN, INPUT_DIM, generator=gen) / math.sqrt(INPUT_DIM)
    b1 = torch.zeros(HIDDEN)
    w2 = torch.randn(D, HIDDEN, generator=gen) / math.sqrt(HIDDEN)
    b2 = torch.zeros(D)
    wr = torch.randn(NUM_CLASSES, D, generator=gen) * 0.2
    br = torch.zeros(NUM_CLASSES)
    edges = _grid_edges()
    f_maps = generic_sheaf_maps(len(edges), K_CH, D, seed=7, device="cpu")
    return torch.cat([x.reshape(-1) for x in (w1, b1, w2, b2, wr, br, f_maps)]).to(DEVICE)


def _unpack(theta: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {}
    for (name, shape), start, size in zip(SHAPES, OFFSETS[:-1], SIZES):
        out[name] = theta[start:start + size].reshape(shape)
    return out


def _fixed_batch():
    gen = torch.Generator(device="cpu").manual_seed(555)
    u = torch.randn(BATCH, N_NODES, INPUT_DIM, generator=gen, dtype=torch.float64) * 0.5
    y = torch.randint(0, NUM_CLASSES, (BATCH,), generator=gen)
    return u.to(DEVICE).permute(1, 0, 2), y.to(DEVICE)


U_FIXED, Y_FIXED = _fixed_batch()
OH_FIXED = torch.nn.functional.one_hot(Y_FIXED, NUM_CLASSES).to(torch.float64)
EDGES = _grid_edges()


def _encode(params: dict[str, torch.Tensor], u: torch.Tensor):
    h_pre = torch.einsum("nbp,hp->nbh", u, params["W1"]) + params["b1"]
    h = torch.relu(h_pre)
    t = torch.einsum("nbh,dh->nbd", h, params["W2"]) + params["b2"]
    return h_pre, h, t


def _eval_kkt(theta: torch.Tensor, x: torch.Tensor, mu: torch.Tensor):
    params = _unpack(theta)
    _hp, _h, t = _encode(params, U_FIXED)
    delta = _delta_from_f(params["F"], EDGES)
    b = U_FIXED.shape[1]
    m = N_NODES * D
    d = D

    xn = x.reshape(N_NODES, d, b).permute(0, 2, 1)
    th = torch.tanh(x)
    deriv = 1.0 - th * th
    c = delta @ th  # (P, B)
    logits = torch.einsum("nbd,cd->nbc", xn, params["Wr"]) + params["br"]
    probs = torch.softmax(logits, dim=-1)
    err = probs - OH_FIXED.unsqueeze(0)
    grad_local = (
        ALPHA_ANCHOR * (xn - t)
        + BETA_CLASS * torch.einsum("nbc,cd->nbd", err, params["Wr"])
    ) / N_NODES
    g_flat = grad_local.permute(0, 2, 1).reshape(m, b)
    jc = (delta.unsqueeze(1) * deriv.t().unsqueeze(0)).permute(1, 0, 2)  # (B,P,M)
    stat = g_flat.t() + torch.bmm(jc.transpose(1, 2), mu.t().unsqueeze(-1)).squeeze(-1)
    return {
        "params": params, "delta": delta, "t": t, "xn": xn, "th": th, "deriv": deriv,
        "c": c, "probs": probs, "g_flat": g_flat, "jc": jc, "stat": stat,
    }


def _kkt_matrix(st: dict, x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    b = U_FIXED.shape[1]
    m = N_NODES * D
    p = st["delta"].shape[0]
    d = D
    probs = st["probs"]
    wr = st["params"]["Wr"]
    eye_m = torch.eye(m, dtype=x.dtype, device=x.device)
    h_mat = torch.zeros(b, m, m, dtype=x.dtype, device=x.device) + (ALPHA_ANCHOR / N_NODES) * eye_m

    # CE Hessian per node block.
    t1 = torch.einsum("nbc,cd,ce->nbde", probs, wr, wr)
    u_vec = torch.einsum("nbc,cd->nbd", probs, wr)
    t2 = torch.einsum("nbd,nbe->nbde", u_vec, u_vec)
    h_node = (t1 - t2) * (BETA_CLASS / N_NODES)
    for i in range(N_NODES):
        h_mat[:, i * d:(i + 1) * d, i * d:(i + 1) * d] += h_node[i]

    # Constraint-Lagrangian Hessian diagonal.
    th = st["th"]
    phi_pp = -2.0 * th * (1.0 - th * th)
    w = st["delta"].t() @ mu  # (M,B)
    h_mat = h_mat + torch.diag_embed((phi_pp * w).t())

    kkt = torch.zeros(b, m + p, m + p, dtype=x.dtype, device=x.device)
    kkt[:, :m, :m] = h_mat
    kkt[:, :m, m:] = st["jc"].transpose(1, 2)
    kkt[:, m:, :m] = st["jc"]
    return kkt


def _scalar_j(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    params = _unpack(theta)
    _hp, _h, t = _encode(params, U_FIXED)
    b = U_FIXED.shape[1]
    xn = x.reshape(N_NODES, D, b).permute(0, 2, 1)
    logits = torch.einsum("nbd,cd->nbc", xn, params["Wr"]) + params["br"]
    logp = torch.log_softmax(logits, dim=-1)
    ce = -(logp * OH_FIXED.unsqueeze(0)).sum(dim=-1).mean()
    target = 0.5 * (xn - t).pow(2).sum(dim=-1).mean()
    return ALPHA_ANCHOR * target + BETA_CLASS * ce


def newton_settle(theta: torch.Tensor, *, x_init: torch.Tensor | None = None,
                  mu_init: torch.Tensor | None = None, steps: int = 10,
                  tol: float | None = None, max_steps: int | None = None):
    """Unrolled KKT Newton solve; optionally stop at tol (for FD)."""
    b = U_FIXED.shape[1]
    m = N_NODES * D
    p = (len(EDGES) * K_CH)
    x = torch.zeros(m, b, dtype=theta.dtype, device=theta.device) if x_init is None else x_init.clone()
    mu = torch.zeros(p, b, dtype=theta.dtype, device=theta.device) if mu_init is None else mu_init.clone()
    t_norm = torch.linalg.vector_norm(_encode(_unpack(theta), U_FIXED)[2]).clamp_min(1e-300)
    iterations = 0
    limit = max_steps if max_steps is not None else steps
    while iterations < limit:
        st = _eval_kkt(theta, x, mu)
        c_b = st["c"].t()
        res_c = float(torch.linalg.vector_norm(st["c"]) / t_norm)
        res_s = float(torch.linalg.vector_norm(st["stat"]) / t_norm)
        if tol is not None and res_c < tol and res_s < tol:
            break
        kkt = _kkt_matrix(st, x, mu)
        rhs = torch.cat([-st["stat"], -c_b], dim=1).unsqueeze(-1)
        sol = torch.linalg.solve(kkt, rhs).squeeze(-1)
        x = x + sol[:, :m].t()
        mu = mu + sol[:, m:].t()
        iterations += 1
    st = _eval_kkt(theta, x, mu)
    res_c = float(torch.linalg.vector_norm(st["c"]) / t_norm)
    res_s = float(torch.linalg.vector_norm(st["stat"]) / t_norm)
    return {
        "x": x, "mu": mu, "iterations": iterations,
        "relative_residual": max(res_c, res_s),
        "relative_constraint_residual": res_c,
        "relative_stationarity": res_s,
        "j": _scalar_j(theta, x),
    }


def local_gradient(theta: torch.Tensor, x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Explicit envelope/local theta-gradient for the scalar J."""
    params = _unpack(theta)
    hp, h, t = _encode(params, U_FIXED)
    b = U_FIXED.shape[1]
    m_nodes = N_NODES
    st = _eval_kkt(theta, x, mu)
    xn = st["xn"]
    probs = st["probs"]
    err = probs - OH_FIXED.unsqueeze(0)
    scale = 1.0 / (m_nodes * b)

    # Readout
    grad_wr = BETA_CLASS * scale * torch.einsum("nbc,nbd->cd", err, xn)
    grad_br = BETA_CLASS * scale * err.sum(dim=(0, 1))

    # Encoder via target anchor term (envelope: dJ/dt = -dJ/dx_anchor)
    grad_t = ALPHA_ANCHOR * scale * (t - xn)
    grad_w2 = torch.einsum("nbd,nbh->dh", grad_t, h)
    grad_b2 = grad_t.sum(dim=(0, 1))
    grad_h = torch.einsum("nbd,dh->nbh", grad_t, params["W2"])
    grad_h_pre = grad_h * (hp > 0).to(hp.dtype)
    grad_w1 = torch.einsum("nbh,nbp->hp", grad_h_pre, U_FIXED)
    grad_b1 = grad_h_pre.sum(dim=(0, 1))

    # Restriction maps F via Lagrange multiplier sensitivity.
    lam = -mu  # AL multiplier convention: stationarity g - Jc^T lambda = 0
    n_edges = len(EDGES)
    lam_e = lam.reshape(n_edges, K_CH, b)
    phi_nodes = torch.tanh(xn)  # (N,B,d)
    phi_u = phi_nodes[EDGES[:, 0]]  # (E,B,d)
    phi_v = phi_nodes[EDGES[:, 1]]
    grad_f_u = -torch.einsum("ekb,ebd->ekd", lam_e, phi_u) / b
    grad_f_v = torch.einsum("ekb,ebd->ekd", lam_e, phi_v) / b
    grad_f = torch.stack([grad_f_u, grad_f_v], dim=1)

    parts = [grad_w1, grad_b1, grad_w2, grad_b2, grad_wr, grad_br, grad_f]
    return torch.cat([p.reshape(-1) for p in parts])


def run_check(*, n_coords: int = 5, eps: float = FD_EPS) -> dict:
    theta0 = _init_theta(seed=0)
    base = newton_settle(theta0, steps=20, tol=TOL / 10, max_steps=40)
    if base["relative_residual"] >= TOL:
        raise RuntimeError(f"H settlement not tight: {base['relative_residual']}")
    g_local = local_gradient(theta0, base["x"], base["mu"])

    # Choose 2 encoder, 2 readout, 1 F coordinate (total 5) deterministically.
    rng = np.random.default_rng(2026)
    enc_hi = OFFSETS[5]  # W1..b2
    dec_lo, dec_hi = OFFSETS[5], OFFSETS[6]
    f_lo = OFFSETS[6]
    coord_indices = [
        int(rng.integers(0, enc_hi)),
        int(rng.integers(0, enc_hi)),
        int(rng.integers(dec_lo, dec_hi)),
        int(rng.integers(dec_lo, dec_hi)),
        int(rng.integers(f_lo, len(theta0))),
    ][:n_coords]

    fd_rows = []
    for coord in coord_indices:
        tp = theta0.clone()
        tm = theta0.clone()
        tp[coord] += eps
        tm[coord] -= eps
        res_p = newton_settle(tp, x_init=base["x"], mu_init=base["mu"],
                              steps=20, tol=TOL / 10, max_steps=40)
        res_m = newton_settle(tm, x_init=base["x"], mu_init=base["mu"],
                              steps=20, tol=TOL / 10, max_steps=40)
        fd = float((res_p["j"] - res_m["j"]).item() / (2.0 * eps))
        local_v = float(g_local[coord].item())
        rel_err = abs(local_v - fd) / max(abs(fd), 1e-12)
        fd_rows.append({
            "coordinate": coord,
            "category": ("encoder" if coord < enc_hi else
                         "readout" if coord < f_lo else "F"),
            "local_gradient": local_v,
            "finite_difference": fd,
            "absolute_error": abs(local_v - fd),
            "relative_error": rel_err,
            "plus_residual": res_p["relative_residual"],
            "minus_residual": res_m["relative_residual"],
            "plus_iterations": res_p["iterations"],
            "minus_iterations": res_m["iterations"],
        })

    # H2: autograd through K-step unrolled Newton settlement from zero.
    k_unroll = 8
    theta_leaf = theta0.detach().clone().requires_grad_(True)
    unrolled = newton_settle(theta_leaf, steps=k_unroll)
    j_unrolled = unrolled["j"]
    (g_auto,) = torch.autograd.grad(j_unrolled, theta_leaf)
    cos = float(
        (g_local @ g_auto) / (torch.linalg.vector_norm(g_local) * torch.linalg.vector_norm(g_auto))
    )
    rel_vec_err = float(torch.linalg.vector_norm(g_local - g_auto) / torch.linalg.vector_norm(g_auto))

    return {
        "scalar_J_definition": (
            "J(theta) = (1/(B*N)) sum_{b,i} [alpha/2||x*_i - t_i(theta)||^2 "
            "+ beta*CE(W x*_i + b, y_b)], x* constrained minimizer of same "
            "bracket s.t. delta_theta*tanh(x)=0"
        ),
        "parameters": {
            "batch": BATCH, "n_nodes": N_NODES, "d": D, "k": K_CH,
            "classes": NUM_CLASSES, "alpha_anchor": ALPHA_ANCHOR,
            "beta_class": BETA_CLASS, "fd_eps": eps, "tol": TOL,
            "base_settlement_iterations": base["iterations"],
            "base_relative_residual": base["relative_residual"],
            "base_relative_constraint_residual": base["relative_constraint_residual"],
            "base_relative_stationarity": base["relative_stationarity"],
        },
        "h1_finite_difference": {
            "coordinates": fd_rows,
            "max_relative_error": max(r["relative_error"] for r in fd_rows),
            "gate_lt_1e-5": bool(all(r["relative_error"] < 1e-5 for r in fd_rows)),
        },
        "h2_autograd_converged": {
            "unrolled_newton_steps": k_unroll,
            "unrolled_relative_residual": unrolled["relative_residual"],
            "cosine_local_vs_autograd": cos,
            "relative_vector_error": rel_vec_err,
            "gate_cos_gt_0.999": bool(cos > 0.999),
        },
    }


def main() -> None:
    torch.set_default_dtype(torch.float64)
    print(f"device: {DEVICE}")
    report = run_check(n_coords=5)
    print(json.dumps(report, indent=2))
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "h_gradient_check.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
