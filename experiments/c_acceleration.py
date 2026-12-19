"""Phase 2.5 Task C: acceleration on generic b1=36 grid.

C1. Anderson acceleration (m=5, 10) on the exact-inner-ALM dual fixed-point map.
C2. Over-relaxation:
    - exact-inner ALM: optimize alpha from the spectrum for a sweep of rho;
    - joint single-primal-step dynamics: alpha inside the analytic stability
      window, sweep rho, find best spectral radius and actual iteration count.
C3. Simple diagonal preconditioner on the dual step (D = diag(G)), with alpha
    optimized from the spectrum of D^{-1} G.

All methods must preserve the same fixed point; report fixed-point deltas,
residual norm, and credit error at the same relative-residual tolerance 1e-10.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from scipy import optimize

from adaptive_consensus.graph import build_grid
from experiments.oracle import true_adjoint_quadratic
from experiments.toy_sheaf import (
    build_coboundary,
    credit_error,
    exact_alm_spectrum_from_singular_values,
    factor_primal_operator,
    exact_primal_step,
    flatten_node_state,
    generic_sheaf_maps,
    joint_spectrum_from_singular_values,
    joint_stability_alpha_window,
    run_exact_alm,
    svd_delta,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOL = 1e-10
MAX_ITER = 20000


def _fixed_point_check(name: str, x: torch.Tensor, lam: torch.Tensor,
                       x_base: torch.Tensor, lam_base: torch.Tensor,
                       delta: torch.Tensor, targets: torch.Tensor) -> dict:
    g = true_adjoint_quadratic(x, targets)
    rel_credit_err, _credit = credit_error(lam, g, delta)
    x_rel_diff = float(
        (torch.linalg.vector_norm(x - x_base) /
         torch.linalg.vector_norm(x_base).clamp_min(1e-300)).item()
    )
    lam_rel_diff = float(
        (torch.linalg.vector_norm(lam - lam_base) /
         torch.linalg.vector_norm(lam_base).clamp_min(1e-300)).item()
    )
    return {
        "name": name,
        "x_relative_diff_vs_baseline": x_rel_diff,
        "lambda_relative_diff_vs_baseline": lam_rel_diff,
        "credit_relative_error_vs_autograd": rel_credit_err,
    }


def _run_anderson(delta: torch.Tensor, targets: torch.Tensor, *, rho: float,
                  alpha: float, tol: float, max_iter: int, m: int,
                  reg: float = 1e-12) -> dict:
    """Anderson acceleration of T(lam) = lam + alpha * r(lam), exact primal solve."""
    n_nodes, d = targets.shape
    t_flat = flatten_node_state(targets)
    t_norm = torch.linalg.vector_norm(t_flat).clamp_min(1e-300)
    chol = factor_primal_operator(delta, rho)

    lam = torch.zeros(delta.shape[0], dtype=delta.dtype, device=delta.device)
    x_flat = exact_primal_step(chol, delta, t_flat, lam)
    r = -(delta @ x_flat)
    rel_res = float(torch.linalg.vector_norm(r) / t_norm)
    g = lam + alpha * r
    hist_lam = [lam.detach().clone()]
    hist_g = [g.detach().clone()]
    hist_f = [(g - lam).detach().clone()]

    iterations = 0
    converged = rel_res <= tol
    while not converged and iterations < max_iter:
        iterations += 1
        use = min(len(hist_lam), m + 1)
        recent_g = hist_g[-use:]
        recent_f = hist_f[-use:]
        g_last = recent_g[-1]
        f_last = recent_f[-1]
        if use > 1:
            diffs_f = torch.stack([f - f_last for f in recent_f[:-1]], dim=1)
            diffs_g = torch.stack([gg - g_last for gg in recent_g[:-1]], dim=1)
            a_t_a = diffs_f.transpose(0, 1) @ diffs_f
            eye = torch.eye(a_t_a.shape[0], dtype=delta.dtype, device=delta.device)
            a_t_a = a_t_a + reg * eye
            rhs = -(diffs_f.transpose(0, 1) @ f_last)
            gamma = torch.linalg.solve(a_t_a, rhs)
            lam_next = g_last + diffs_g @ gamma
        else:
            lam_next = g_last

        x_flat = exact_primal_step(chol, delta, t_flat, lam_next)
        r = -(delta @ x_flat)
        rel_res = float(torch.linalg.vector_norm(r) / t_norm)
        g_next = lam_next + alpha * r
        hist_lam.append(lam_next.detach().clone())
        hist_g.append(g_next.detach().clone())
        hist_f.append((g_next - lam_next).detach().clone())
        # Trim old history beyond m+1 entries.
        if len(hist_lam) > m + 1:
            hist_lam.pop(0)
            hist_g.pop(0)
            hist_f.pop(0)
        lam = lam_next
        converged = rel_res <= tol

    x = x_flat.reshape(n_nodes, d)
    residual_norm = float(torch.linalg.vector_norm(r).item())
    return {
        "x": x,
        "lam": lam,
        "iterations": iterations,
        "converged": converged,
        "relative_residual": rel_res,
        "residual_norm": residual_norm,
        "m": m,
        "rho": rho,
        "alpha": alpha,
        "tol": tol,
    }


def _run_preconditioned_exact_alm(delta: torch.Tensor, targets: torch.Tensor, *,
                                  rho: float, diag_g: torch.Tensor, alpha: float,
                                  tol: float, max_iter: int) -> dict:
    n_nodes, d = targets.shape
    t_flat = flatten_node_state(targets)
    t_norm = torch.linalg.vector_norm(t_flat).clamp_min(1e-300)
    chol = factor_primal_operator(delta, rho)
    lam = torch.zeros(delta.shape[0], dtype=delta.dtype, device=delta.device)
    x_flat = exact_primal_step(chol, delta, t_flat, lam)
    r = -(delta @ x_flat)
    rel_res = float(torch.linalg.vector_norm(r) / t_norm)
    iterations = 0
    converged = rel_res <= tol
    inv_diag = 1.0 / diag_g
    while not converged and iterations < max_iter:
        lam = lam + alpha * inv_diag * r
        x_flat = exact_primal_step(chol, delta, t_flat, lam)
        r = -(delta @ x_flat)
        iterations += 1
        rel_res = float(torch.linalg.vector_norm(r) / t_norm)
        converged = rel_res <= tol
    x = x_flat.reshape(n_nodes, d)
    return {
        "x": x,
        "lam": lam,
        "iterations": iterations,
        "converged": converged,
        "relative_residual": rel_res,
        "residual_norm": float(torch.linalg.vector_norm(r).item()),
        "rho": rho,
        "alpha": alpha,
        "tol": tol,
    }


def _run_joint_linear(delta: torch.Tensor, targets: torch.Tensor, *, eta: float,
                      rho: float, alpha: float, tol: float, max_iter: int) -> dict:
    n_nodes, d = targets.shape
    t_flat = flatten_node_state(targets)
    t_norm = torch.linalg.vector_norm(t_flat).clamp_min(1e-300)
    dt = delta.transpose(0, 1)
    x = torch.zeros_like(t_flat)
    lam = torch.zeros(delta.shape[0], dtype=delta.dtype, device=delta.device)
    iterations = 0
    rel_res = float("inf")
    converged = False
    while iterations < max_iter:
        r = -(delta @ x)
        sigma = lam + rho * r
        credit = dt @ sigma
        grad_x = (x - t_flat) - credit
        x = x - eta * grad_x
        # Simultaneous primal-dual map: dual update uses the residual from the
        # current x, matching the stacked operator whose stability window is
        # reported by joint_stability_alpha_window().
        lam = lam + alpha * r
        r_new = -(delta @ x)
        iterations += 1
        rel_res = float(
            torch.maximum(torch.linalg.vector_norm(r), torch.linalg.vector_norm(r_new))
            / t_norm
        )
        if rel_res <= tol:
            converged = True
            break
    x_flat = x
    return {
        "x": x_flat.reshape(n_nodes, d),
        "lam": lam,
        "iterations": iterations,
        "converged": converged,
        "relative_residual": rel_res,
        "residual_norm": float(torch.linalg.vector_norm(r_new).item()) if iterations else float("nan"),
        "eta": eta,
        "rho": rho,
        "alpha": alpha,
        "tol": tol,
    }


def _best_joint_alpha(singular_values: torch.Tensor, *, eta: float, rho: float) -> dict:
    window = joint_stability_alpha_window(singular_values, eta=eta, rho=rho)
    if not window["alpha_window_nonempty"]:
        return {"window": window, "alpha": None, "spectral_radius": None}
    lo, hi = float(window["alpha_min"]), float(window["alpha_max"])
    eps = (hi - lo) * 1e-6
    a_lo, a_hi = lo + eps, hi - eps
    if a_hi <= a_lo:
        return {"window": window, "alpha": 0.5 * (lo + hi), "spectral_radius": None}

    def objective(alpha: float) -> float:
        # Direct active 2x2 eigenvalue formula; gauge modes are alpha-independent.
        s = singular_values
        s2 = s * s
        a = 1.0 - eta * (1.0 + rho * s2)
        tr = a + 1.0
        det = a + eta * alpha * s2
        disc = (tr * tr - 4.0 * det).to(torch.complex128)
        root = torch.sqrt(disc)
        e1 = 0.5 * (tr.to(torch.complex128) + root)
        e2 = 0.5 * (tr.to(torch.complex128) - root)
        return float(torch.max(torch.maximum(e1.abs(), e2.abs())).item())
    res = optimize.minimize_scalar(objective, bounds=(a_lo, a_hi), method="bounded",
                                   options={"xatol": 1e-10})
    alpha = float(res.x)
    return {"window": window, "alpha": alpha, "spectral_radius": float(res.fun)}


def main() -> None:
    torch.set_default_dtype(torch.float64)
    print(f"device: {DEVICE}")
    full_edges, _npos, gh, gw, n_nodes = build_grid(28, 4, 4, 4)
    full_edges = full_edges.to(DEVICE)
    d, k = 16, 8
    gen = torch.Generator(device="cpu").manual_seed(11)
    targets = torch.randn(n_nodes, d, generator=gen, dtype=torch.float64).to(DEVICE)
    f_maps = generic_sheaf_maps(len(full_edges), k, d, seed=42, device=DEVICE)
    delta = build_coboundary(full_edges, f_maps, n_nodes)
    svd = svd_delta(delta)
    s = svd["s"][:svd["rank"]]
    rank = int(svd["rank"])

    # Baseline: rho=1, alpha=1 exact-inner ALM.
    rho_base, alpha_base = 1.0, 1.0
    base = run_exact_alm(full_edges, f_maps, targets, rho=rho_base,
                         alpha=alpha_base, tol=TOL, max_iter=MAX_ITER)
    base_x, base_lam = base.x, base.lam
    base_spec = exact_alm_spectrum_from_singular_values(
        s, delta.shape, rho=rho_base, alpha=alpha_base
    )
    base_report = {
        "iterations": base.iterations,
        "converged": base.converged,
        "relative_residual": base.relative_residual,
        "residual_norm": base.residual_norm,
        "rho": rho_base,
        "alpha": alpha_base,
        "tol": TOL,
        "credit_relative_error": credit_error(
            base.lam, true_adjoint_quadratic(base.x, targets), delta
        )[0],
        "x_relative_diff_vs_baseline": 0.0,
        "lambda_relative_diff_vs_baseline": 0.0,
        "exact_alm_spectral_radius_active": base_spec["exact_alm_spectral_radius_active"],
        "smallest_nonzero_eig_G": base_spec["smallest_nonzero_eig_G"],
    }
    print(f"[C baseline] iterations={base.iterations}")

    # C1: Anderson acceleration on the dual fixed-point map.
    c1 = []
    for m in (5, 10):
        res = _run_anderson(delta, targets, rho=rho_base, alpha=alpha_base,
                            tol=TOL, max_iter=MAX_ITER, m=m)
        check = _fixed_point_check(f"anderson_m{m}", res["x"], res["lam"],
                                   base_x, base_lam, delta, targets)
        row = {**res, **check}
        row.pop("x")
        row.pop("lam")
        c1.append(row)
        print(f"[C1 Anderson m={m}] iterations={row['iterations']} "
              f"res={row['relative_residual']:.2e} "
              f"x_diff={row['x_relative_diff_vs_baseline']:.2e}")

    # C2a: exact-inner ALM over-relaxation over rho with optimal alpha from spectrum.
    rho_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
    c2_exact = []
    best_exact_row = None
    for rho in rho_values:
        s2 = s * s
        g_vals = s2 / (1.0 + rho * s2)
        g_min = float(g_vals.min().item())
        g_max = float(g_vals.max().item())
        alpha_opt = 2.0 / (g_min + g_max)
        spec_radius = float(max(abs(1.0 - alpha_opt * g_min),
                                abs(1.0 - alpha_opt * g_max)))
        res = run_exact_alm(full_edges, f_maps, targets, rho=rho,
                            alpha=alpha_opt, tol=TOL, max_iter=MAX_ITER)
        check = _fixed_point_check(f"exact_alm_rho{rho}", res.x, res.lam,
                                   base_x, base_lam, delta, targets)
        row = {
            "rho": rho,
            "alpha_opt": alpha_opt,
            "predicted_spectral_radius": spec_radius,
            "iterations": res.iterations,
            "converged": res.converged,
            "relative_residual": res.relative_residual,
            "residual_norm": res.residual_norm,
            **check,
        }
        c2_exact.append(row)
        print(f"[C2 exact rho={rho:g}] alpha={alpha_opt:.3g} spec={spec_radius:.3g} "
              f"iters={row['iterations']} res={row['relative_residual']:.2e}")
        if best_exact_row is None or row["iterations"] < best_exact_row["iterations"]:
            best_exact_row = row

    # C2b: joint single-primal-step iteration over rho, alpha inside stability window.
    eta_joint = 0.5
    rho_joint_values = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    c2_joint = []
    best_joint_row = None
    for rho in rho_joint_values:
        alpha_info = _best_joint_alpha(s, eta=eta_joint, rho=rho)
        window = alpha_info["window"]
        if alpha_info["alpha"] is None:
            row = {"rho": rho, "eta": eta_joint, "window": window,
                   "alpha": None, "converged": False, "iterations": None}
            c2_joint.append(row)
            continue
        alpha = alpha_info["alpha"]
        joint_spec = joint_spectrum_from_singular_values(
            s, delta.shape, eta=eta_joint, rho=rho, alpha=alpha
        )
        res = _run_joint_linear(delta, targets, eta=eta_joint, rho=rho,
                                alpha=alpha, tol=TOL, max_iter=MAX_ITER)
        check = _fixed_point_check(f"joint_rho{rho}", res["x"], res["lam"],
                                   base_x, base_lam, delta, targets)
        row = {
            "rho": rho,
            "eta": eta_joint,
            "window_alpha_min": window["alpha_min"],
            "window_alpha_max": window["alpha_max"],
            "alpha": alpha,
            "joint_spectral_radius_active": joint_spec["spectral_radius_active"],
            "joint_leading_real": joint_spec["leading_real"],
            "joint_leading_imag": joint_spec["leading_imag"],
            "joint_leading_is_complex": joint_spec["leading_is_complex"],
            "iterations": res["iterations"],
            "converged": res["converged"],
            "relative_residual": res["relative_residual"],
            "residual_norm": res["residual_norm"],
            **check,
        }
        c2_joint.append(row)
        print(f"[C2 joint rho={rho:g}] window=({window['alpha_min']:.3f},"
              f"{window['alpha_max']:.3f}) alpha={alpha:.3f} "
              f"spec={joint_spec['spectral_radius_active']:.4f} "
              f"iters={row['iterations']} res={row['relative_residual']:.2e}")
        if row["converged"] and (
            best_joint_row is None or row["iterations"] < best_joint_row["iterations"]
        ):
            best_joint_row = row

    # C3: diagonal preconditioner D = diag(G).  Generic full-row-rank => U square.
    rho_pre = 1.0
    g_vals = (s * s) / (1.0 + rho_pre * s * s)
    u = svd["u"][:, :rank]
    diag_g = (u.pow(2) @ g_vals).clamp_min(1e-30)
    # Spectrum of D^{-1} G, via symmetric similar S = D^{-1/2} G D^{-1/2}.
    w_scaled = u * torch.sqrt(g_vals).unsqueeze(0)
    s_mat = w_scaled @ w_scaled.transpose(0, 1) / torch.sqrt(diag_g).unsqueeze(0) \
        / torch.sqrt(diag_g).unsqueeze(1)
    pos_eigs = torch.linalg.eigvalsh(s_mat)
    lam_min = float(pos_eigs.min().item())
    lam_max = float(pos_eigs.max().item())
    alpha_pre = 2.0 / (lam_min + lam_max)
    spec_pre = float(max(abs(1.0 - alpha_pre * lam_min),
                         abs(1.0 - alpha_pre * lam_max)))
    pre_res = _run_preconditioned_exact_alm(
        delta, targets, rho=rho_pre, diag_g=diag_g, alpha=alpha_pre,
        tol=TOL, max_iter=MAX_ITER
    )
    pre_check = _fixed_point_check("diag_preconditioner", pre_res["x"], pre_res["lam"],
                                   base_x, base_lam, delta, targets)
    c3_report = {
        "rho": rho_pre,
        "diag_G_min": float(diag_g.min().item()),
        "diag_G_max": float(diag_g.max().item()),
        "Dinv_G_eig_min": lam_min,
        "Dinv_G_eig_max": lam_max,
        "alpha_opt": alpha_pre,
        "predicted_spectral_radius": spec_pre,
        "iterations": pre_res["iterations"],
        "converged": pre_res["converged"],
        "relative_residual": pre_res["relative_residual"],
        "residual_norm": pre_res["residual_norm"],
        **pre_check,
    }
    print(f"[C3 diagonal preconditioner] alpha={alpha_pre:.3g} spec={spec_pre:.3g} "
          f"iters={c3_report['iterations']} res={c3_report['relative_residual']:.2e}")

    payload = {
        "device": str(DEVICE),
        "dtype": "float64",
        "grid": {"n_nodes": n_nodes, "edges": len(full_edges), "b1": 36, "d": d, "k": k},
        "rank_delta": rank,
        "max_rank": int(delta.shape[0]),
        "tol": TOL,
        "max_iter": MAX_ITER,
        "baseline": base_report,
        "c1_anderson": c1,
        "c2_exact_alm_over_relaxation": {
            "rows": c2_exact,
            "best": best_exact_row,
        },
        "c2_joint_over_relaxation": {
            "eta": eta_joint,
            "rows": c2_joint,
            "best": best_joint_row,
        },
        "c3_diagonal_preconditioner": c3_report,
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "c_acceleration.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
