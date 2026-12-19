"""Phase 2.85 Task I: measured wall-clock cost of the local sheaf-AL update.

Measures on the repo-model shape:
  N=49 nodes, d=16, k=8, E=84 edges, batch 64, K_inf=200 primal-dual steps,
  including a full SharedDecoder (logits + confidence MLP) forward and
  explicit backward to x at every settlement step, plus a linear anchor prior.

Dtype is float32 to match the repo model's MNIST training path.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from adaptive_consensus.config import ModelConfig
from adaptive_consensus.train import make_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K_INF = 200
BATCH = 64
N_UPDATES_EPOCH = 1875  # as specified by the Phase 3 cost request
ETA = 0.2
RHO = 1.0
ALPHA = 1.0
ANCHOR_WEIGHT = 0.5


def _build_delta(model, n_nodes, d):
    edges = model.edge_indices
    f = model.restriction().detach().float()
    e_count, _two, k, d_ = f.shape
    p = e_count * k
    delta = torch.zeros(p, n_nodes * d, dtype=torch.float32, device=DEVICE)
    for e, (u, v) in enumerate(edges.tolist()):
        delta[e * k:(e + 1) * k, u * d:(u + 1) * d] = f[e, 0]
        delta[e * k:(e + 1) * k, v * d:(v + 1) * d] = -f[e, 1]
    return delta


def _decoder_forward_backward(decoder, x_nodes: torch.Tensor, onehot: torch.Tensor):
    """Full SharedDecoder forward + explicit backward gradient wrt x_nodes."""
    n, b, d = x_nodes.shape
    xin = x_nodes.reshape(n * b, d)
    # Logits branch
    w1 = decoder.net[0].weight
    b1 = decoder.net[0].bias
    w2 = decoder.net[2].weight
    b2 = decoder.net[2].bias
    h_pre = xin @ w1.t() + b1
    h = torch.relu(h_pre)
    logits = h @ w2.t() + b2
    probs = torch.softmax(logits, dim=-1)
    target = onehot.unsqueeze(0).expand(n, -1, -1).reshape(n * b, -1)
    grad_logits = (probs - target) / float(n * b)
    grad_h = grad_logits @ w2
    grad_h_pre = grad_h * (h_pre > 0)
    grad_x = grad_h_pre @ w1

    # Confidence branch (conservative: include its forward+backward too)
    cw1 = decoder.conf_head[0].weight
    cb1 = decoder.conf_head[0].bias
    cw2 = decoder.conf_head[2].weight
    cb2 = decoder.conf_head[2].bias
    ch_pre = xin @ cw1.t() + cb1
    ch = torch.relu(ch_pre)
    conf = torch.sigmoid(ch @ cw2.t() + cb2)
    grad_conf = 2.0 * (conf - 1.0) / float(n * b)
    grad_c_logit = grad_conf * conf * (1.0 - conf)
    grad_ch = grad_c_logit @ cw2
    grad_ch_pre = grad_ch * (ch_pre > 0)
    grad_x = grad_x + grad_ch_pre @ cw1
    return grad_x.reshape(n, b, d)


def _run_settlement(delta, decoder, targets_flat, x, lam, onehot, n_nodes, d):
    """One settlement of K_INF steps with full decoder forward/backward each step."""
    batch = x.shape[1]
    m = n_nodes * d
    for _ in range(K_INF):
        # phi = identity in the repo linear-state candidate; deriv = 1
        r = -(delta @ x)
        sigma = lam + RHO * r
        credit = delta.transpose(0, 1) @ sigma
        x_nodes = x.reshape(n_nodes, d, batch).permute(0, 2, 1)
        grad_dec = _decoder_forward_backward(decoder, x_nodes, onehot)
        grad_dec_flat = grad_dec.permute(0, 2, 1).reshape(m, batch)
        grad_local = grad_dec_flat + ANCHOR_WEIGHT * (x - targets_flat)
        grad = grad_local - credit
        x = x - ETA * grad
        lam = lam + ALPHA * r
    return x, lam


def _time_settlement(batch: int, dtype: torch.dtype, repeats: int = 5):
    torch.manual_seed(0)
    cfg = ModelConfig()
    model = make_model(cfg).to(DEVICE).to(dtype=dtype)
    model.eval()
    n_nodes = model.n_agents
    d = cfg.d
    e_count = model.num_edges
    k = cfg.k
    delta = _build_delta(model, n_nodes, d).to(dtype=dtype)
    m = n_nodes * d
    targets = torch.randn(n_nodes, batch, d, dtype=dtype, device=DEVICE) * 0.5
    y = torch.randint(0, cfg.num_classes, (batch,), device=DEVICE)
    onehot = F.one_hot(y, cfg.num_classes).to(dtype=dtype)
    # decoder weights to requested dtype
    decoder = model.decoder
    for name, param in list(decoder.named_parameters()):
        parent = decoder
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], torch.nn.Parameter(param.detach().to(dtype=dtype)))
    # a small anchor prior t_i
    prior = torch.randn(n_nodes, batch, d, dtype=dtype, device=DEVICE) * 0.5
    prior_flat = prior.permute(0, 2, 1).reshape(m, batch)

    def run_once():
        x = torch.zeros(m, batch, dtype=dtype, device=DEVICE)
        lam = torch.zeros(e_count * k, batch, dtype=dtype, device=DEVICE)
        return _run_settlement(delta, decoder, prior_flat, x, lam, onehot, n_nodes, d)

    # Warmup
    with torch.no_grad():
        run_once()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    times = []
    with torch.no_grad():
        for _ in range(repeats):
            start = time.perf_counter()
            run_once()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    mean_s = sum(times) / len(times)
    min_s = min(times)
    max_s = max(times)
    std_s = (sum((t - mean_s) ** 2 for t in times) / len(times)) ** 0.5
    return {
        "batch": batch,
        "dtype": str(dtype),
        "k_inf": K_INF,
        "repeats": repeats,
        "seconds_per_settlement_mean": mean_s,
        "seconds_per_settlement_min": min_s,
        "seconds_per_settlement_max": max_s,
        "seconds_per_settlement_std": std_s,
        "seconds_per_step_mean": mean_s / K_INF,
    }


def main() -> None:
    torch.set_default_dtype(torch.float32)
    print(f"device: {DEVICE}")
    timings = {}
    for batch in (64, 32):
        t = _time_settlement(batch, torch.float32, repeats=5)
        timings[str(batch)] = t
        print(
            f"batch={batch} float32: {t['seconds_per_settlement_mean']:.4f}s / settlement "
            f"({t['seconds_per_step_mean']*1e3:.2f} ms/step)"
        )

    t64 = timings["64"]["seconds_per_settlement_mean"]
    t32 = timings["32"]["seconds_per_settlement_mean"]
    # Apply the requested 1875-update projection.  For batch64 an actual
    # 60k-sample epoch has ~938 updates; report both interpretations.
    n_upd = N_UPDATES_EPOCH
    proj = {
        "n_updates_per_epoch_requested": n_upd,
        "per_update_seconds_batch64": t64,
        "seconds_per_epoch_1875_updates_batch64": t64 * n_upd,
        "hours_per_epoch_1875_updates_batch64": t64 * n_upd / 3600.0,
        "hours_20_epochs_1_seed_1875_updates_batch64": t64 * n_upd * 20 / 3600.0,
        "hours_20_epochs_3_seeds_1875_updates_batch64": t64 * n_upd * 60 / 3600.0,
        "per_update_seconds_batch32": t32,
        "hours_20_epochs_3_seeds_1875_updates_batch32": t32 * n_upd * 60 / 3600.0,
        "batch64_actual_updates_if_60000_samples": 60000 // 64,
        "hours_20_epochs_3_seeds_actual_batch64_60000_samples": (
            t64 * (60000 // 64) * 60 / 3600.0
        ),
    }
    print(json.dumps(proj, indent=2))

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(DEVICE),
        "repo_shape": {"nodes": 49, "d": 16, "k": 8, "edges": 84},
        "settlement_includes": (
            "K_inf=200 primal-dual steps with identity state map, dense sheaf "
            "delta matvecs, plus full SharedDecoder logits+confidence MLP "
            "forward and explicit backward to x each step, plus anchor prior term"
        ),
        "timings": timings,
        "projection": proj,
    }
    out_path = out_dir / "i_cost_model.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
