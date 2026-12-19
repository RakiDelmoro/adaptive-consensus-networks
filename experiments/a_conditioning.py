"""Phase 2.5 Task A: isolate conditioning from cycle count.

A1. Regression of E1 iterations on 1/(alpha * sigma_min(G)), then refit with
    b1 as a second regressor.
A2. Fixed (N, |E|, b1) topology control: 7x7 grid vs a random connected
    degree-3-ish graph, both 49 nodes, 84 edges, b1=36.
A3. Fixed-topology conditioning control: rescale a subset of restriction maps
    on the b1=36 grid and report iterations vs sigma_min(G).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from adaptive_consensus.graph import build_grid
from experiments.oracle import true_adjoint_quadratic
from experiments.toy_sheaf import (
    build_coboundary,
    credit_error,
    exact_alm_spectrum_from_singular_values,
    generic_sheaf_maps,
    run_exact_alm,
    svd_delta,
    topology_bases,
    trivial_sheaf_maps,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _run_case(edges: torch.Tensor, f_maps: torch.Tensor, targets: torch.Tensor,
              *, rho: float = 1.0, alpha: float = 1.0, tol: float = 1e-10,
              max_iter: int = 100000) -> dict:
    n_nodes, d = targets.shape
    delta = build_coboundary(edges, f_maps, n_nodes)
    svd = svd_delta(delta)
    s = svd["s"][:svd["rank"]]
    exact_spec = exact_alm_spectrum_from_singular_values(
        s, delta.shape, rho=rho, alpha=alpha
    )
    result = run_exact_alm(edges, f_maps, targets, rho=rho, alpha=alpha,
                           tol=tol, max_iter=max_iter)
    g = true_adjoint_quadratic(result.x, targets)
    credit_rel_err, _credit = credit_error(result.lam, g, delta)
    residual_norm = float(torch.linalg.vector_norm(delta @ result.x.reshape(-1)).item())
    return {
        "edges": int(edges.shape[0]),
        "b1": int(edges.shape[0] - n_nodes + 1),
        "rank_delta": int(svd["rank"]),
        "max_rank": int(delta.shape[0]),
        "dim_ker_delta_T": int(delta.shape[0] - svd["rank"]),
        "iterations": result.iterations,
        "converged": result.converged,
        "relative_residual": result.relative_residual,
        "residual_norm": residual_norm,
        "credit_relative_error": credit_rel_err,
        "sigma_min_nonzero_eig_G": exact_spec["smallest_nonzero_eig_G"],
        "sigma_max_eig_G": exact_spec["largest_eig_G"],
        "exact_alm_spectral_radius_active": exact_spec["exact_alm_spectral_radius_active"],
        "rho": rho,
        "alpha": alpha,
        "tol": tol,
    }


def random_connected_graph(n_nodes: int, n_edges: int, *, seed: int = 123) -> torch.Tensor:
    """Connected graph with n_nodes nodes and n_edges edges, degree-3-ish.

    Start from a random Hamiltonian cycle (degree 2, connected) and add edges
    among lowest-degree node pairs until n_edges is reached.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_nodes)
    edges: set[tuple[int, int]] = set()
    for i in range(n_nodes):
        u, v = int(perm[i]), int(perm[(i + 1) % n_nodes])
        edges.add((min(u, v), max(u, v)))

    degree = np.zeros(n_nodes, dtype=int)
    for u, v in edges:
        degree[u] += 1
        degree[v] += 1

    while len(edges) < n_edges:
        nonedges = []
        for u in range(n_nodes):
            for v in range(u + 1, n_nodes):
                if (u, v) not in edges:
                    nonedges.append((degree[u] + degree[v], int(rng.integers(0, 1 << 30)), u, v))
        if not nonedges:
            break
        nonedges.sort()
        # Pick randomly among the best 15% of degree-sum candidates.
        k = max(1, min(30, len(nonedges) // 6))
        _score, _tie, u, v = nonedges[int(rng.integers(0, k))]
        edges.add((min(u, v), max(u, v)))
        degree[u] += 1
        degree[v] += 1

    edge_list = sorted(edges)
    if len(edge_list) != n_edges:
        raise RuntimeError(f"could not construct graph with {n_edges} edges")
    # Basic connectivity check (cycle guarantees it, but verify).
    adj = [[] for _ in range(n_nodes)]
    for u, v in edge_list:
        adj[u].append(v)
        adj[v].append(u)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    if len(seen) != n_nodes:
        raise RuntimeError("random graph disconnected")
    return torch.tensor(edge_list, dtype=torch.long)


def _ols(y: np.ndarray, xmat: np.ndarray) -> dict:
    beta, *_ = np.linalg.lstsq(xmat, y, rcond=None)
    pred = xmat @ beta
    sse = float(((y - pred) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    return {"beta": beta.tolist(), "sse": sse, "r2": r2}


def a1_regression(e1_json: Path) -> dict:
    payload = json.loads(e1_json.read_text())
    rows = payload["rows"]
    y = np.array([r["iterations"] for r in rows], dtype=float)
    inv_g = np.array(
        [1.0 / (r["alpha"] * r["smallest_nonzero_eig_G"]) for r in rows], dtype=float
    )
    b1 = np.array([r["b1"] for r in rows], dtype=float)
    n = len(y)

    # Literal no-intercept model, then with b1 as second regressor.
    x1 = inv_g[:, None]
    x2 = np.column_stack([inv_g, b1])
    fit1 = _ols(y, x1)
    fit2 = _ols(y, x2)

    # Also fit with intercept, to check that b1 adds nothing even with a constant.
    xi1 = np.column_stack([np.ones(n), inv_g])
    xi2 = np.column_stack([np.ones(n), inv_g, b1])
    fiti1 = _ols(y, xi1)
    fiti2 = _ols(y, xi2)

    # Nested F-test for adding b1 (no-intercept and with-intercept models).
    def f_test(fit_small, fit_big, k_big, df_den):
        f_stat = ((fit_small["sse"] - fit_big["sse"]) / 1.0) / (fit_big["sse"] / df_den)
        p_value = float(stats.f.sf(f_stat, 1, df_den))
        return float(f_stat), p_value

    f_no, p_no = f_test(fit1, fit2, x2.shape[1], n - x2.shape[1])
    f_int, p_int = f_test(fiti1, fiti2, xi2.shape[1], n - xi2.shape[1])

    # Supplementary per-arm regressions.
    per_arm = {}
    for arm in sorted({r["arm"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["arm"] == arm]
        yy = y[idx]
        xx = inv_g[idx]
        bb = b1[idx]
        arm1 = _ols(yy, xx[:, None])
        arm2 = _ols(yy, np.column_stack([xx, bb]))
        # Correlations with y.
        per_arm[arm] = {
            "n": len(idx),
            "r2_inv_g_no_intercept": arm1["r2"],
            "r2_inv_g_plus_b1_no_intercept": arm2["r2"],
            "corr_y_inv_g": float(np.corrcoef(yy, xx)[0, 1]),
            "corr_y_b1": float(np.corrcoef(yy, bb)[0, 1]),
        }

    return {
        "n_rows": n,
        "formula": "iterations ~ a / (alpha * sigma_min_nonzero_eig_G)",
        "no_intercept": {
            "inv_g_only": fit1,
            "inv_g_plus_b1": fit2,
            "b1_coefficient": fit2["beta"][1],
            "delta_r2": fit2["r2"] - fit1["r2"],
            "nested_F": f_no,
            "nested_p": p_no,
        },
        "with_intercept": {
            "inv_g_only": fiti1,
            "inv_g_plus_b1": fiti2,
            "b1_coefficient": fiti2["beta"][2],
            "delta_r2": fiti2["r2"] - fiti1["r2"],
            "nested_F": f_int,
            "nested_p": p_int,
        },
        "per_arm": per_arm,
    }


def main() -> None:
    torch.set_default_dtype(torch.float64)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    e1_json = out_dir / "e1_betti_sweep.json"
    reg = a1_regression(e1_json)
    print("[A1 regression]")
    print(json.dumps(reg, indent=2))

    # Shared setup for A2/A3.
    print(f"device: {DEVICE}")
    full_edges, _npos, gh, gw, n_nodes = build_grid(28, 4, 4, 4)
    full_edges = full_edges.to(DEVICE)
    tree_indices, extra_indices = topology_bases(full_edges, n_nodes)
    d, k = 16, 8
    gen = torch.Generator(device="cpu").manual_seed(11)
    targets = torch.randn(n_nodes, d, generator=gen, dtype=torch.float64).to(DEVICE)

    # A2: topology control at fixed N=49, E=84, b1=36.
    rand_edges = random_connected_graph(n_nodes, len(full_edges), seed=123).to(DEVICE)
    arms_full = {
        "generic": generic_sheaf_maps(len(full_edges), k, d, seed=42, device=DEVICE),
        "trivial_P": trivial_sheaf_maps(len(full_edges), k, d, device=DEVICE),
    }
    a2 = {}
    for arm, f_full in arms_full.items():
        a2[arm] = {
            "grid_7x7": _run_case(full_edges, f_full, targets),
            "random_connected_84": _run_case(rand_edges, f_full, targets),
        }
    print("[A2 topology control]")
    print(json.dumps(a2, indent=2))

    # A3: fixed topology grid b1=36, generic F, rescale a subset of restriction maps.
    base_f = arms_full["generic"].clone()
    subset = torch.tensor([0, 20, 40, 60], dtype=torch.long, device=DEVICE)
    factors = [0.25, 0.4, 0.6, 0.8, 1.0, 1.5, 2.5, 4.0, 8.0, 16.0]
    a3_rows = []
    for factor in factors:
        f_mod = base_f.clone()
        f_mod[subset] = f_mod[subset] * factor
        case = _run_case(full_edges, f_mod, targets, max_iter=30000)
        case["factor"] = factor
        case["subset_edges"] = subset.tolist()
        a3_rows.append(case)
        print(
            f"[A3 factor={factor:g}] iterations={case['iterations']} "
            f"sigma_min_G={case['sigma_min_nonzero_eig_G']:.3e} "
            f"rank={case['rank_delta']}/{case['max_rank']} "
            f"res={case['relative_residual']:.2e}"
        )

    # Fit A3 iterations ~ a / (alpha * sigma_min_G), with alpha=1.
    y3 = np.array([r["iterations"] for r in a3_rows], dtype=float)
    x3 = np.array([1.0 / r["sigma_min_nonzero_eig_G"] for r in a3_rows], dtype=float)
    a3_fit = _ols(y3, x3[:, None])
    a3_fit_int = _ols(y3, np.column_stack([np.ones(len(y3)), x3]))
    a3_summary = {
        "subset_edges": subset.tolist(),
        "n": len(a3_rows),
        "fit_no_intercept": a3_fit,
        "fit_with_intercept": a3_fit_int,
        "spearman_rho_iters_vs_inv_sigma_min": float(
            stats.spearmanr(y3, x3).statistic
        ),
        "monotone_increasing_iters_with_inv_sigma_min": bool(
            np.all(np.diff(y3[np.argsort(x3)]) >= 0)
        ),
        "rows": a3_rows,
    }

    payload = {
        "dtype": "float64",
        "exact_inner_solver": "Cholesky on I + rho*delta^T delta",
        "a1": reg,
        "a2": a2,
        "a3": a3_summary,
    }
    out_path = out_dir / "a_conditioning.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
