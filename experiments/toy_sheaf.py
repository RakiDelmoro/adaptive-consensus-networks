"""Pure-linear float64 sheaf toy for E0/E1.

Conventions (positive-credit form):

* Edge ``e = (i, j)`` stores ``F[e, 0] = F_{i->e}`` and
  ``F[e, 1] = F_{j->e}``.
* Coboundary: ``(delta x)_e = F_{i->e} x_i - F_{j->e} x_j``.
* Constraint residual: ``r_e = -(delta x)_e = F_{j->e} x_j - F_{i->e} x_i``.
* Dual ascent: ``lambda_e <- lambda_e + alpha * r_e``.
* Local objective: ``f_i(x_i) = 0.5 * ||x_i - t_i||^2``.
* Augmented Lagrangian:
  ``f(x) + <lambda, r> + (rho / 2) ||r||^2``.
* Exact primal minimisation for fixed ``lambda`` solves
  ``(I + rho * delta^T delta) x = t + delta^T lambda``.

At a feasible fixed point ``r = 0`` and
``credit := delta^T lambda = x - t = nabla f``, matching the autograd adjoint
in sign.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ExactALMResult:
    x: torch.Tensor
    lam: torch.Tensor
    iterations: int
    residual_norm: float
    relative_residual: float
    converged: bool


def default_dtype() -> torch.dtype:
    return torch.float64


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Return the requested device, or CPU when unspecified."""
    if device is None:
        return torch.device("cpu")
    return torch.device(device)


def frozen_projection(k: int, d: int, *, dtype: torch.dtype = torch.float64,
                      device: torch.device | str | None = None) -> torch.Tensor:
    """Return ``P = [I_k, 0]`` with shape ``(k, d)``; requires ``k <= d``."""
    if k > d:
        raise ValueError(f"frozen projection requires k <= d, got k={k}, d={d}")
    dev = resolve_device(device)
    p = torch.zeros(k, d, dtype=dtype, device=dev)
    p[:, :k] = torch.eye(k, dtype=dtype, device=dev)
    return p


def trivial_sheaf_maps(num_edges: int, k: int, d: int, *,
                       dtype: torch.dtype = torch.float64,
                       device: torch.device | str | None = None) -> torch.Tensor:
    """Frozen trivial sheaf maps ``F[e, :] = P = [I_k, 0]`` for every edge."""
    p = frozen_projection(k, d, dtype=dtype, device=device)
    return p.unsqueeze(0).unsqueeze(0).expand(num_edges, 2, k, d).clone()


def generic_sheaf_maps(num_edges: int, k: int, d: int, *, seed: int = 0,
                       dtype: torch.dtype = torch.float64,
                       device: torch.device | str | None = None) -> torch.Tensor:
    """Deterministic generic random restrictions ``(E, 2, k, d)``.

    Entries are iid normal with scale ``1/sqrt(d)`` so row norms are O(1) and
    the coboundary is generically full row rank when ``E*k <= N*d``.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    f = torch.randn(num_edges, 2, k, d, generator=gen, dtype=dtype)
    return (f / (d ** 0.5)).to(resolve_device(device))


def build_coboundary(edge_indices: torch.Tensor, f_maps: torch.Tensor,
                     n_nodes: int) -> torch.Tensor:
    """Build dense ``delta`` of shape ``(E*k, N*d)``.

    Each edge block row contains ``+F_{i->e}`` on node ``i`` and
    ``-F_{j->e}`` on node ``j``.
    """
    edge_indices = edge_indices.to(dtype=torch.long)
    num_edges, _two, k, d = f_maps.shape
    dtype = f_maps.dtype
    delta = torch.zeros(num_edges * k, n_nodes * d, dtype=dtype, device=f_maps.device)
    for e, (i, j) in enumerate(edge_indices.tolist()):
        row = slice(e * k, (e + 1) * k)
        delta[row, i * d:(i + 1) * d] = f_maps[e, 0]
        delta[row, j * d:(j + 1) * d] = -f_maps[e, 1]
    return delta


def flatten_node_state(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1)


def unflatten_node_state(x_flat: torch.Tensor, n_nodes: int, d: int) -> torch.Tensor:
    return x_flat.reshape(n_nodes, d)


def factor_primal_operator(delta: torch.Tensor, rho: float) -> torch.Tensor:
    """Cholesky factor of ``I + rho * delta^T delta``."""
    n_nodes_d = delta.shape[1]
    eye = torch.eye(n_nodes_d, dtype=delta.dtype, device=delta.device)
    a = eye + rho * (delta.transpose(0, 1) @ delta)
    return torch.linalg.cholesky(a)


def exact_primal_step(chol: torch.Tensor, delta: torch.Tensor,
                      targets_flat: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Solve the exact x-subproblem for fixed ``lambda``."""
    rhs = targets_flat + delta.transpose(0, 1) @ lam
    return torch.cholesky_solve(rhs.unsqueeze(1), chol).squeeze(1)


def run_exact_alm(edge_indices: torch.Tensor, f_maps: torch.Tensor,
                  targets: torch.Tensor, *, rho: float = 1.0, alpha: float = 1.0,
                  tol: float = 1e-12, max_iter: int = 20000) -> ExactALMResult:
    """Run exact-primal ALM with one dual ascent step per outer iteration.

    Starts at ``lambda = 0``, so every iterate lies in ``im(delta)``.  This is
    deliberate: it matches the gauge-free subspace selected by the dual update.
    """
    n_nodes, d = targets.shape
    delta = build_coboundary(edge_indices, f_maps, n_nodes)
    targets_flat = flatten_node_state(
        targets.to(device=delta.device, dtype=delta.dtype)
    )
    chol = factor_primal_operator(delta, rho)

    lam = torch.zeros(delta.shape[0], dtype=delta.dtype, device=delta.device)
    x_flat = exact_primal_step(chol, delta, targets_flat, lam)
    residual = -(delta @ x_flat)
    t_norm = torch.linalg.vector_norm(targets_flat).clamp_min(1e-300)
    relative_residual = float(torch.linalg.vector_norm(residual) / t_norm)

    iterations = 0
    converged = relative_residual <= tol
    while not converged and iterations < max_iter:
        lam = lam + alpha * residual
        x_flat = exact_primal_step(chol, delta, targets_flat, lam)
        residual = -(delta @ x_flat)
        iterations += 1
        relative_residual = float(torch.linalg.vector_norm(residual) / t_norm)
        converged = relative_residual <= tol

    return ExactALMResult(
        x=unflatten_node_state(x_flat, n_nodes, d),
        lam=lam,
        iterations=iterations,
        residual_norm=float(torch.linalg.vector_norm(residual)),
        relative_residual=relative_residual,
        converged=converged,
    )


def svd_delta(delta: torch.Tensor) -> dict:
    """Thin SVD plus numerical rank using PyTorch's standard tolerance."""
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    if s.numel() == 0:
        rank = 0
        tol = 0.0
    else:
        tol = float(s[0] * max(delta.shape) * torch.finfo(delta.dtype).eps)
        rank = int((s > tol).sum().item())
    return {"u": u, "s": s, "vh": vh, "rank": rank, "tol": tol}


def min_norm_dual_from_svd(svd: dict, g: torch.Tensor) -> torch.Tensor:
    """Minimum-norm solution of ``delta^T lambda = g``.

    With ``delta = U S V^T``, the solution is
    ``lambda = U S^{-1} V^T g`` restricted to the nonzero singular modes,
    which is ``delta^{+T} g``.
    """
    rank = svd["rank"]
    if rank == 0:
        return torch.zeros(svd["u"].shape[0], dtype=svd["u"].dtype, device=svd["u"].device)
    u = svd["u"][:, :rank]
    s = svd["s"][:rank]
    vh = svd["vh"][:rank, :]
    g_flat = flatten_node_state(g)
    return u @ ((vh @ g_flat) / s)


def credit_error(lam: torch.Tensor, g: torch.Tensor, delta: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Return relative error and the assembled node credit ``delta^T lambda``."""
    credit = delta.transpose(0, 1) @ lam
    g_flat = flatten_node_state(g)
    denom = torch.linalg.vector_norm(g_flat).clamp_min(1e-300)
    rel = float(torch.linalg.vector_norm(credit - g_flat) / denom)
    return rel, credit


def topology_bases(full_edges: torch.Tensor, n_nodes: int) -> tuple[list[int], list[int]]:
    """Return deterministic BFS spanning-tree indices and remaining edge indices."""
    from collections import deque

    edge_list = full_edges.tolist()
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for idx, (u, v) in enumerate(edge_list):
        adjacency[u].append((v, idx))
        adjacency[v].append((u, idx))

    for entries in adjacency:
        entries.sort(key=lambda item: (item[0], item[1]))

    visited = [False] * n_nodes
    visited[0] = True
    queue = deque([0])
    tree_indices: list[int] = []
    while queue:
        u = queue.popleft()
        for v, edge_idx in adjacency[u]:
            if not visited[v]:
                visited[v] = True
                tree_indices.append(edge_idx)
                queue.append(v)

    if len(tree_indices) != n_nodes - 1:
        raise RuntimeError(
            f"graph is not connected: BFS tree has {len(tree_indices)} edges, "
            f"expected {n_nodes - 1}")
    tree_set = set(tree_indices)
    extra_indices = [idx for idx in range(len(edge_list)) if idx not in tree_set]
    return tree_indices, extra_indices


def joint_operator_matrix(delta: torch.Tensor, *, eta: float, rho: float,
                          alpha: float) -> torch.Tensor:
    """Dense stacked ``(x, lambda)`` primal-dual linear map.

    For deviations about the fixed point:
    ``x' = (I - eta (I + rho L_s)) x + eta delta^T lambda``
    ``lambda' = -alpha delta x + lambda``
    """
    n_state = delta.shape[1]
    n_edge = delta.shape[0]
    dtype = delta.dtype
    device = delta.device
    eye_x = torch.eye(n_state, dtype=dtype, device=device)
    eye_l = torch.eye(n_edge, dtype=dtype, device=device)
    l_s = delta.transpose(0, 1) @ delta
    top_left = eye_x - eta * (eye_x + rho * l_s)
    top_right = eta * delta.transpose(0, 1)
    bottom_left = -alpha * delta
    return torch.cat([
        torch.cat([top_left, top_right], dim=1),
        torch.cat([bottom_left, eye_l], dim=1),
    ], dim=0)


def joint_spectrum_from_singular_values(singular_values: torch.Tensor, delta_shape: tuple[int, int],
                                        *, eta: float, rho: float, alpha: float) -> dict:
    """Exact active spectrum of the stacked operator via singular-value blocks.

    The operator decouples into one 2x2 block per nonzero singular value of
    ``delta``, plus eigenvalue ``1 - eta`` on ``ker(delta)``.  Modes with
    ``lambda in ker(delta^T)`` are neutral gauge modes (eigenvalue 1) and are
    reported separately rather than counted in the active spectral radius.
    """
    n_edge, n_state = delta_shape
    s = singular_values
    rank = int(s.numel())
    device = s.device

    eigs = []
    if rank > 0:
        s2 = s.pow(2)
        a = 1.0 - eta * (1.0 + rho * s2)
        d = torch.ones_like(s2)
        trace = a + d
        det = a * d + eta * alpha * s2
        disc = (trace * trace - 4.0 * det).to(torch.complex128)
        root = torch.sqrt(disc)
        e1 = 0.5 * (trace.to(torch.complex128) + root)
        e2 = 0.5 * (trace.to(torch.complex128) - root)
        eigs.append(torch.cat([e1, e2]))
    if n_state - rank > 0:
        eigs.append(torch.tensor([complex(1.0 - eta, 0.0)], dtype=torch.complex128,
                                 device=device))
    if eigs:
        active = torch.cat(eigs)
        abs_active = active.abs()
        idx = int(torch.argmax(abs_active).item())
        leading = active[idx]
        spectral_radius_active = float(abs_active[idx].item())
        max_imag = float(active.imag.abs().max().item())
    else:
        leading = complex(float("nan"), float("nan"))
        spectral_radius_active = float("nan")
        max_imag = 0.0

    neutral_gauge_dim = n_edge - rank
    spectral_radius_including_gauge = max(
        spectral_radius_active, 1.0 if neutral_gauge_dim > 0 else 0.0
    )
    return {
        "spectral_radius_active": spectral_radius_active,
        "spectral_radius_including_gauge": spectral_radius_including_gauge,
        "leading_real": float(leading.real),
        "leading_imag": float(leading.imag),
        "leading_is_complex": bool(abs(leading.imag) > 1e-12),
        "max_imag_abs": max_imag,
        "neutral_gauge_dim": int(neutral_gauge_dim),
        "consensus_mode_count": int(n_state - rank),
    }


def exact_alm_spectrum_from_singular_values(singular_values: torch.Tensor,
                                            delta_shape: tuple[int, int],
                                            *, rho: float, alpha: float) -> dict:
    """Active spectrum of the exact-inner-solve dual update."""
    n_edge, _n_state = delta_shape
    s2 = singular_values.pow(2)
    if s2.numel() > 0:
        g = s2 / (1.0 + rho * s2)
        eigs = 1.0 - alpha * g
        abs_eigs = eigs.abs()
        idx = int(torch.argmax(abs_eigs).item())
        spectral_radius_active = float(abs_eigs[idx].item())
        leading = float(eigs[idx].item())
        smallest_g = float(g.min().item())
        largest_g = float(g.max().item())
    else:
        spectral_radius_active = 0.0
        leading = 1.0
        smallest_g = float("nan")
        largest_g = float("nan")
    return {
        "exact_alm_spectral_radius_active": spectral_radius_active,
        "exact_alm_leading_real": leading,
        "smallest_nonzero_eig_G": smallest_g,
        "largest_eig_G": largest_g,
        "exact_alm_neutral_gauge_dim": int(n_edge - singular_values.numel()),
    }


def joint_stability_alpha_window(singular_values: torch.Tensor, *, eta: float,
                                 rho: float) -> dict:
    """Analytic alpha window for the active 2x2 joint modes (Schur stability).

    Requires ``0 < eta < 2`` for consensus modes when ``ker(delta)`` is
    nonempty.  For every nonzero singular value ``s``:
      ``alpha > 0``,
      ``alpha < rho + 1/s^2``,
      ``alpha > 2*rho - (4 - 2*eta)/(eta*s^2)``.
    """
    if singular_values.numel() == 0:
        return {"eta_required_in_0_2": True, "alpha_min": 0.0, "alpha_max": float("inf"),
                "alpha_window_nonempty": True}
    s2_max = float(singular_values.max().pow(2).item())
    if not (0.0 < eta < 2.0):
        return {"eta_required_in_0_2": False, "alpha_min": None, "alpha_max": None,
                "alpha_window_nonempty": False}
    alpha_min = max(0.0, 2.0 * rho - (4.0 - 2.0 * eta) / (eta * s2_max))
    alpha_max = rho + 1.0 / s2_max
    return {
        "eta_required_in_0_2": True,
        "alpha_min": float(alpha_min),
        "alpha_max": float(alpha_max),
        "alpha_window_nonempty": bool(alpha_min < alpha_max),
    }
