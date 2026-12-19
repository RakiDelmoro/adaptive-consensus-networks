"""Phase 2.75 Task F: tiny tanh sheaf training smoke test.

Tiny problem: 4x4 grid (16 nodes), d=8, k=4, 3 classes, 300 train + 100 test
synthetic examples. A shared 2-layer MLP encoder maps node input features
(p=4) to local targets t_i in R^8. The AL settlement minimizes

  target_weight * 0.5 * mean_i ||x_i - t_i||^2
  + class_weight * mean_i CE(W x_i + b, y)

subject to delta * tanh(x) = 0, using single-primal-step joint dynamics.

Readout: shared linear map W,b from node states to class logits; pooled
logits are W * mean_i(x_i) + b = mean_i(W x_i + b), so it is a linear readout
from the pooled settled state.

Arms:
* backprop_control: autograd/BPTT through the K-step settlement (CONTROL ONLY)
* local_exact: explicit local three-factor updates at K_exact=2000
* local_trunc: explicit local updates at K_trunc=200 (Task E >0.99 crossing)
* local_trunc_frozen_encoder: same as local_trunc, encoder frozen at init
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from adaptive_consensus.graph import build_grid
from experiments.oracle import true_adjoint_quadratic  # noqa: F401  (oracle import kept explicit)
from experiments.toy_sheaf import build_coboundary, generic_sheaf_maps

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_NODES = 16
D = 8
K_CH = 4
NUM_CLASSES = 3
INPUT_DIM = 4
HIDDEN = 16
N_TRAIN = 300
N_TEST = 100
BATCH_SIZE = 50
N_UPDATES = 20
LR = 0.03
TARGET_WEIGHT = 0.5
CLASS_WEIGHT = 1.0
ETA = 0.2
RHO = 1.0
ALPHA = 1.0
K_EXACT = 2000
K_TRUNC = 200
NUISANCE = 0.4


class TinySheafNet(nn.Module):
    def __init__(self, *, seed: int = 0):
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale1 = 1.0 / math.sqrt(INPUT_DIM)
        scale2 = 1.0 / math.sqrt(HIDDEN)
        self.W1 = nn.Parameter(torch.randn(HIDDEN, INPUT_DIM, generator=gen) * scale1)
        self.b1 = nn.Parameter(torch.zeros(HIDDEN))
        self.W2 = nn.Parameter(torch.randn(D, HIDDEN, generator=gen) * scale2)
        self.b2 = nn.Parameter(torch.zeros(D))
        self.Wr = nn.Parameter(torch.randn(NUM_CLASSES, D, generator=gen) * 0.2)
        self.br = nn.Parameter(torch.zeros(NUM_CLASSES))

    def encode(self, u: torch.Tensor):
        # u: (N, B, p)
        h_pre = torch.einsum("nbp,hp->nbh", u, self.W1) + self.b1
        h = torch.relu(h_pre)
        t = torch.einsum("nbh,dh->nbd", h, self.W2) + self.b2
        return h_pre, h, t

    def readout(self, x: torch.Tensor):
        # x: (N, B, d)
        logits = torch.einsum("nbd,cd->nbc", x, self.Wr) + self.br
        pooled = torch.einsum("bd,cd->bc", x.mean(dim=0), self.Wr) + self.br
        return logits, pooled


def make_data(seed: int = 0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    proto = torch.zeros(NUM_CLASSES, INPUT_DIM, dtype=torch.float64)
    proto[:, :NUM_CLASSES] = torch.eye(NUM_CLASSES, dtype=torch.float64)

    def sample(n: int):
        y = torch.randint(0, NUM_CLASSES, (n,), generator=gen)
        nuisance = torch.randn(n, INPUT_DIM, generator=gen, dtype=torch.float64) * NUISANCE
        noise = torch.randn(n, N_NODES, INPUT_DIM, generator=gen, dtype=torch.float64) * 0.55
        u = proto[y][:, None, :] + nuisance[:, None, :] + noise
        return u, y

    train_u, train_y = sample(N_TRAIN)
    test_u, test_y = sample(N_TEST)
    return {
        "train_u": train_u.to(DEVICE),
        "train_y": train_y.to(DEVICE),
        "test_u": test_u.to(DEVICE),
        "test_y": test_y.to(DEVICE),
    }


def _flat(x_nodes: torch.Tensor) -> torch.Tensor:
    # (N,B,d) -> (N*d, B), node-major
    return x_nodes.permute(0, 2, 1).reshape(N_NODES * D, x_nodes.shape[1])


def _unflat(x_flat: torch.Tensor, batch: int) -> torch.Tensor:
    return x_flat.reshape(N_NODES, D, batch).permute(0, 2, 1)


def _one_hot(y: torch.Tensor) -> torch.Tensor:
    return F.one_hot(y, NUM_CLASSES).to(torch.float64)


def _settle(delta: torch.Tensor, t_nodes: torch.Tensor, y: torch.Tensor,
            Wr: torch.Tensor, br: torch.Tensor, *, K: int,
            requires_graph: bool = False,
            class_weight: float = CLASS_WEIGHT) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run K joint single-primal-step tanh AL updates.

    Returns (x_nodes, lam, settle_loss).  When requires_graph is False this is
    called under torch.no_grad by the local arms.
    """
    n_nodes, batch, _d = t_nodes.shape
    t_flat = _flat(t_nodes)
    x = torch.zeros_like(t_flat)
    lam = torch.zeros(delta.shape[0], batch, dtype=delta.dtype, device=delta.device)
    onehot = _one_hot(y)
    for _ in range(K):
        th = torch.tanh(x)
        deriv = 1.0 - th * th
        r = -(delta @ th)
        sigma = lam + RHO * r
        xn = _unflat(x, batch)
        logits = torch.einsum("nbd,cd->nbc", xn, Wr) + br
        probs = torch.softmax(logits, dim=-1)
        err = probs - onehot.unsqueeze(0)
        grad_local = (
            TARGET_WEIGHT * (xn - t_nodes)
            + class_weight * torch.einsum("nbc,cd->nbd", err, Wr)
        ) / n_nodes
        grad = _flat(grad_local) - deriv * (delta.transpose(0, 1) @ sigma)
        x = x - ETA * grad
        lam = lam + ALPHA * r

    xn = _unflat(x, batch)
    logits = torch.einsum("nbd,cd->nbc", xn, Wr) + br
    logp = torch.log_softmax(logits, dim=-1)
    ce_node = -(logp * onehot.unsqueeze(0)).sum(dim=-1).mean()
    # Mean over nodes and batch, sum over the d state coordinates.  This is
    # the scalar whose gradient wrt x is exactly the primal gradient used in
    # the loop above (mean over nodes, not mean over d).
    target_term = 0.5 * (xn - t_nodes).pow(2).sum(dim=-1).mean()
    settle_loss = TARGET_WEIGHT * target_term + class_weight * ce_node
    return xn, lam, settle_loss


def _pooled_metrics(x_nodes: torch.Tensor, net: TinySheafNet, y: torch.Tensor):
    _, pooled = net.readout(x_nodes)
    logp = torch.log_softmax(pooled, dim=-1)
    ce = -(logp.gather(1, y.unsqueeze(1)).squeeze(1)).mean()
    acc = (pooled.argmax(dim=1) == y).to(torch.float64).mean()
    return float(ce.item()), float(acc.item())


def _manual_local_grads(u: torch.Tensor, h_pre: torch.Tensor, h: torch.Tensor,
                        t_nodes: torch.Tensor, x_nodes: torch.Tensor,
                        net: TinySheafNet, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """Explicit local delta/three-factor gradients for encoder and readout."""
    n_nodes, batch, _ = t_nodes.shape
    onehot = _one_hot(y)
    logits = torch.einsum("nbd,cd->nbc", x_nodes, net.Wr) + net.br
    probs = torch.softmax(logits, dim=-1)
    err = probs - onehot.unsqueeze(0)
    scale = 1.0 / (n_nodes * batch)

    grad_Wr = CLASS_WEIGHT * scale * torch.einsum("nbc,nbd->cd", err, x_nodes)
    grad_br = CLASS_WEIGHT * scale * err.sum(dim=(0, 1))

    grad_t = TARGET_WEIGHT * scale * (t_nodes - x_nodes)
    grad_W2 = torch.einsum("nbd,nbh->dh", grad_t, h)
    grad_b2 = grad_t.sum(dim=(0, 1))
    grad_h = torch.einsum("nbd,dh->nbh", grad_t, net.W2)
    grad_h_pre = grad_h * (h_pre > 0).to(h_pre.dtype)
    grad_W1 = torch.einsum("nbh,nbp->hp", grad_h_pre, u)
    grad_b1 = grad_h_pre.sum(dim=(0, 1))
    return {
        "W1": grad_W1, "b1": grad_b1, "W2": grad_W2, "b2": grad_b2,
        "Wr": grad_Wr, "br": grad_br,
    }


def _zero_grads(net: TinySheafNet) -> None:
    for p in net.parameters():
        p.grad = None


def _set_grads(net: TinySheafNet, grads: dict[str, torch.Tensor]) -> None:
    _zero_grads(net)
    for name, g in grads.items():
        getattr(net, name).grad = g.detach().clone()


def _grad_vector(net: TinySheafNet) -> torch.Tensor:
    return torch.cat([p.grad.detach().reshape(-1) for p in net.parameters() if p.grad is not None])


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if denom == 0:
        return 0.0
    return float((a @ b / denom).item())


def _run_backprop_step(net: TinySheafNet, delta: torch.Tensor, u: torch.Tensor,
                       y: torch.Tensor, K: int):
    h_pre, h, t = net.encode(u)
    x_nodes, lam, loss = _settle(delta, t, y, net.Wr, net.br, K=K, requires_graph=True)
    _zero_grads(net)
    loss.backward()
    return loss.detach(), _grad_vector(net), x_nodes.detach(), t.detach()


def _label_free_eval(net: TinySheafNet, data: dict, delta: torch.Tensor, K: int,
                     split: str = "test") -> dict:
    """Evaluate with labels used only for scoring, not inside settlement."""
    with torch.no_grad():
        u = data[f"{split}_u"].permute(1, 0, 2)
        y = data[f"{split}_y"]
        _h_pre, _h, t = net.encode(u)
        x, _lam, _loss = _settle(
            delta, t, y, net.Wr, net.br, K=K, requires_graph=False, class_weight=0.0
        )
        pce, acc = _pooled_metrics(x, net, y)
        _, pooled_fwd = net.readout(t)
        fwd_ce = float(F.cross_entropy(pooled_fwd, y).item())
    return {
        "settled_pooled_ce": pce,
        "accuracy": acc,
        "forward_pooled_ce": fwd_ce,
        "settled_better_ce_than_forward": bool(pce < fwd_ce),
    }


def _local_step(net: TinySheafNet, delta: torch.Tensor, u: torch.Tensor,
                y: torch.Tensor, K: int, *, freeze_encoder: bool = False):
    with torch.no_grad():
        h_pre, h, t = net.encode(u)
        x_nodes, lam, loss = _settle(delta, t, y, net.Wr, net.br, K=K)
        grads = _manual_local_grads(u, h_pre, h, t, x_nodes, net, y)
        if freeze_encoder:
            for name in ("W1", "b1", "W2", "b2"):
                grads[name] = torch.zeros_like(grads[name])
        _set_grads(net, grads)
        gvec = _grad_vector(net)
    return loss.detach(), gvec, x_nodes.detach(), t.detach()


def _train_arm(arm: str, data: dict, delta: torch.Tensor) -> dict:
    seed = 0
    net = TinySheafNet(seed=seed).to(DEVICE)
    frozen = arm == "local_trunc_frozen_encoder"
    params = [net.Wr, net.br] if frozen else list(net.parameters())
    optimizer = torch.optim.Adam(params, lr=LR)

    order_gen = torch.Generator(device="cpu").manual_seed(123)
    n_train = data["train_u"].shape[0]
    if arm == "local_exact":
        K = K_EXACT
    else:
        K = K_TRUNC
    if arm == "backprop_control":
        K = K_TRUNC  # BPTT through the same truncated solve budget

    initial_eval = _label_free_eval(net, data, delta, K=K, split="test")

    # Early-training gradient cosine on a small fixed diagnostic batch (B=16)
    # against a backprop gradient through the same settlement budget.
    diag_gen = torch.Generator(device="cpu").manual_seed(999)
    diag_idx = torch.randperm(n_train, generator=diag_gen)[:16].to(DEVICE)
    u_diag = data["train_u"][diag_idx].permute(1, 0, 2)
    y_diag = data["train_y"][diag_idx]
    early_cosine = 1.0
    if arm != "backprop_control":
        _, local_gvec, _, _ = _local_step(
            net, delta, u_diag, y_diag, K=K, freeze_encoder=frozen
        )
        bp_net = copy.deepcopy(net).to(DEVICE)
        _zero_grads(bp_net)
        _, _, t_bp = bp_net.encode(u_diag)
        _, _, loss_bp = _settle(delta, t_bp, y_diag, bp_net.Wr, bp_net.br,
                                K=K, requires_graph=True)
        loss_bp.backward()
        bp_gvec = _grad_vector(bp_net)
        early_cosine = _cosine(local_gvec, bp_gvec)
        _zero_grads(net)

    history = []
    eval_updates = {1, 10, N_UPDATES}
    for update in range(1, N_UPDATES + 1):
        idx = torch.randperm(n_train, generator=order_gen)[:BATCH_SIZE].to(DEVICE)
        u = data["train_u"][idx].permute(1, 0, 2)
        y = data["train_y"][idx]

        if arm == "backprop_control":
            loss_val, gvec, _x_nodes, _t_nodes = _run_backprop_step(
                net, delta, u, y, K=K
            )
            optimizer.step()
            extra = {"grad_norm": float(torch.linalg.vector_norm(gvec).item())}
        else:
            loss_val, gvec, _x_nodes, _t_nodes = _local_step(
                net, delta, u, y, K=K, freeze_encoder=frozen
            )
            optimizer.step()
            extra = {"grad_norm": float(torch.linalg.vector_norm(gvec).item())}

        row = {
            "update": update,
            "batch_settle_loss": float(loss_val.item()),
            **extra,
        }
        if update in eval_updates:
            ev = _label_free_eval(net, data, delta, K=K, split="test")
            row.update({
                "test_accuracy": ev["accuracy"],
                "test_settled_pooled_ce": ev["settled_pooled_ce"],
                "test_forward_pooled_ce": ev["forward_pooled_ce"],
                "test_settled_better_than_forward": ev["settled_better_ce_than_forward"],
            })
            print(
                f"[{arm}] upd={update:2d} batch_loss={row['batch_settle_loss']:.4f} "
                f"test_acc={ev['accuracy']:.3f} test_ce={ev['settled_pooled_ce']:.4f} "
                f"fwd_ce={ev['forward_pooled_ce']:.4f}"
            )
        history.append(row)

    final_eval = _label_free_eval(net, data, delta, K=K, split="test")
    first_losses = [h["batch_settle_loss"] for h in history[:5]]
    last_losses = [h["batch_settle_loss"] for h in history[-5:]]
    first_mean = sum(first_losses) / len(first_losses)
    last_mean = sum(last_losses) / len(last_losses)

    return {
        "arm": arm,
        "K": K,
        "frozen_encoder": frozen,
        "early_gradient_cosine_vs_backprop_same_budget": early_cosine,
        "initial_label_free_eval": initial_eval,
        "history": history,
        "final": {
            **final_eval,
            "test_accuracy": final_eval["accuracy"],
            "test_settled_pooled_ce": final_eval["settled_pooled_ce"],
            "test_forward_pooled_ce": final_eval["forward_pooled_ce"],
            "chance_accuracy": 1.0 / NUM_CLASSES,
            "learned": bool(final_eval["accuracy"] > 1.0 / NUM_CLASSES),
            "first5_mean_batch_settle_loss": first_mean,
            "last5_mean_batch_settle_loss": last_mean,
            "batch_loss_decreased": bool(last_mean < first_mean),
            "final_test_ce_decreased_vs_initial": bool(
                final_eval["settled_pooled_ce"] < initial_eval["settled_pooled_ce"]
            ),
        },
    }


def main() -> None:
    torch.set_default_dtype(torch.float64)
    print(f"device: {DEVICE}")
    data = make_data(seed=0)
    edges, _npos, gh, gw, n = build_grid(16, 4, 4, 4)
    edges = edges.to(DEVICE)
    assert n == N_NODES
    f_maps = generic_sheaf_maps(len(edges), K_CH, D, seed=7, device=DEVICE)
    delta = build_coboundary(edges, f_maps, N_NODES)
    print(f"tiny grid: N={N_NODES}, E={len(edges)}, rank(delta)={torch.linalg.matrix_rank(delta).item()}/"
          f"{delta.shape[0]}, d={D}, k={K_CH}")

    arms = ["backprop_control", "local_exact", "local_trunc", "local_trunc_frozen_encoder"]
    reports = [_train_arm(arm, data, delta) for arm in arms]

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": str(DEVICE),
        "dtype": "float64",
        "problem": {
            "n_nodes": N_NODES, "edges": len(edges), "d": D, "k": K_CH,
            "classes": NUM_CLASSES, "input_dim": INPUT_DIM, "hidden": HIDDEN,
            "n_train": N_TRAIN, "n_test": N_TEST, "batch_size": BATCH_SIZE,
            "updates": N_UPDATES, "lr": LR,
            "target_weight": TARGET_WEIGHT, "class_weight": CLASS_WEIGHT,
            "eta": ETA, "rho": RHO, "alpha": ALPHA,
        },
        "settlement_K": {"exact": K_EXACT, "truncated": K_TRUNC},
        "forward_reference_definition": (
            "no-settlement forward pass: encoder targets t_i read out directly "
            "by the pooled linear readout W*mean(t)+b"
        ),
        "arms": reports,
    }
    out_path = out_dir / "f_tiny_train.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_path}")
    for rep in reports:
        print(
            f"SUMMARY {rep['arm']}: K={rep['K']} final_test_acc={rep['final']['test_accuracy']:.3f} "
            f"test_pce={rep['final']['test_settled_pooled_ce']:.4f} "
            f"forward_pce={rep['final']['test_forward_pooled_ce']:.4f} "
            f"early_cos={rep['early_gradient_cosine_vs_backprop_same_budget']}"
        )


if __name__ == "__main__":
    main()
