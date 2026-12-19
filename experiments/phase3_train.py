"""Phase 3 four-arm training/smoke script.

Arms:
  A: existing backprop + ADMM (repo model, K=20 train / K_eval=100 eval)
  B: backprop through K_inf-step unrolled sheaf-AL settlement
  C: explicit local sheaf-AL learning with learned F
  D: explicit local sheaf-AL learning with frozen trivial P=[I_k,0]

Local arms C/D run under ``torch.no_grad()`` and a monkeypatched
``Tensor.backward`` guard that raises if called.  Arm B is an allowed control
and uses one ``J.backward()`` through the unrolled settlement.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from adaptive_consensus.config import ModelConfig
from adaptive_consensus.graph import patchify
from adaptive_consensus.train import compute_loss, make_model
import adaptive_consensus.local_learning as ll

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SMOOTH_L1_DELTA = 1e-3


@contextmanager
def forbid_backward():
    orig = torch.Tensor.backward

    def _raise(self, *args, **kwargs):
        raise RuntimeError("Tensor.backward() called inside local learning path")

    torch.Tensor.backward = _raise
    try:
        yield
    finally:
        torch.Tensor.backward = orig


def _load_mnist(train_subset: int, test_subset: int, seed: int):
    tr = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())
    te = datasets.MNIST(root="./data", train=False, download=True, transform=transforms.ToTensor())
    gen = torch.Generator().manual_seed(seed)
    tr_idx = torch.randperm(len(tr.data), generator=gen)[:train_subset]
    te_idx = torch.randperm(len(te.data), generator=gen)[:test_subset]
    tr_x = tr.data[tr_idx].float() / 255.0
    tr_y = tr.targets[tr_idx].clone()
    te_x = te.data[te_idx].float() / 255.0
    te_y = te.targets[te_idx].clone()
    return tr_x.unsqueeze(1), tr_y, te_x.unsqueeze(1), te_y


def _batches(x, y, batch_size, seed, epoch):
    gen = torch.Generator().manual_seed(seed + epoch)
    perm = torch.randperm(x.shape[0], generator=gen)
    for start in range(0, x.shape[0], batch_size):
        idx = perm[start:start + batch_size]
        yield x[idx].to(DEVICE), y[idx].to(DEVICE)


def _patches(images, cfg):
    return patchify(images, cfg.patch_size, cfg.stride).permute(1, 0, 2)


def _enc_input(model, patches):
    pos = model.pos_code.unsqueeze(1).expand(-1, patches.shape[1], -1)
    return torch.cat([patches, pos], dim=-1)


def _make_model(cfg, seed, trivial=False):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = make_model(cfg).to(DEVICE)
    if trivial:
        n_edges = int(model.edge_indices.shape[0])
        k, d = cfg.k, cfg.d
        p = torch.zeros(k, d, dtype=model.restriction.F.dtype, device=DEVICE)
        p[:k, :k] = torch.eye(k, dtype=p.dtype, device=DEVICE)
        with torch.no_grad():
            model.restriction.F.copy_(p.unsqueeze(0).unsqueeze(0).expand(n_edges, 2, k, d))
        model.restriction.F.requires_grad_(False)
    return model


def _al_params(model, trivial: bool):
    ps = list(model.encoder.parameters()) + list(model.decoder.net.parameters())
    if not trivial:
        ps.append(model.restriction.F)
    return ps


def _al_optimizer(model, trivial: bool, *, lr_dec: float, lr_enc: float, lr_f: float):
    groups = [
        {"params": list(model.decoder.net.parameters()), "lr": lr_dec},
        {"params": list(model.encoder.parameters()), "lr": lr_enc},
    ]
    if not trivial:
        groups.append({"params": [model.restriction.F], "lr": lr_f})
    return torch.optim.Adam(groups, weight_decay=1e-5)


def _al_local_forward(model, enc_in, y, K, eta, rho, alpha, trivial=False, prior_weight=1.0,
                      ce_weight=1.0, prior_qdiag=None, prior_l1=0.0):
    """No-grad local AL settlement; manual gradients only."""
    cfg = model.cfg
    n = model.n_agents
    d = cfg.d
    b = enc_in.shape[1]
    enc_out = ll.encoder_forward_manual(model.encoder, enc_in, cfg.l1_weight)
    delta = ll.build_delta_from_f(model.restriction.F.detach(), model.edge_indices, n, d)
    x = torch.zeros(n * d, b, dtype=enc_in.dtype, device=DEVICE)
    lam = torch.zeros(delta.shape[0], b, dtype=enc_in.dtype, device=DEVICE)
    x, lam = ll.settle_sheaf_al(
        delta, model.decoder.net, enc_out, x, y, lam,
        K=K, eta=eta, rho=rho, alpha=alpha, n_nodes=n, d=d,
        prior_weight=prior_weight, ce_weight=ce_weight,
        prior_qdiag=prior_qdiag, prior_l1=prior_l1,
    )
    xn = x.reshape(n, d, b).permute(0, 2, 1)
    f_nodes, _ = ll.f_and_grad_x(
        model.decoder.net, enc_out, xn, y, prior_weight, ce_weight,
        prior_qdiag=prior_qdiag, prior_l1=prior_l1,
    )
    _hp, _h, logits, _xin = ll.decoder_forward_manual(model.decoder.net, xn)
    pooled = logits.mean(0)
    residual = torch.linalg.vector_norm(delta @ x)
    return {
        "x": x, "lam": lam, "delta": delta, "enc_out": enc_out,
        "f_nodes": f_nodes, "logits": pooled, "residual": float(residual.item()),
    }


def _al_autograd_loss(model, enc_in, y, K, eta, rho, alpha, prior_weight=1.0, ce_weight=1.0,
                      prior_qdiag=None, prior_l1=0.0):
    cfg = model.cfg
    n = model.n_agents
    d = cfg.d
    b = enc_in.shape[1]
    enc_out = ll.encoder_forward_manual(model.encoder, enc_in, cfg.l1_weight)
    delta = ll.build_delta_from_f(model.restriction.F, model.edge_indices, n, d)
    x = torch.zeros(n * d, b, dtype=enc_in.dtype, device=DEVICE)
    lam = torch.zeros(delta.shape[0], b, dtype=enc_in.dtype, device=DEVICE)
    for _ in range(K):
        xn = x.reshape(n, d, b).permute(0, 2, 1)
        _f, grad_x = ll.f_and_grad_x(
            model.decoder.net, enc_out, xn, y, prior_weight, ce_weight,
            prior_qdiag=prior_qdiag, prior_l1=prior_l1,
        )
        grad_flat = grad_x.permute(0, 2, 1).reshape(n * d, b)
        r = -(delta @ x)
        sigma = lam + rho * r
        credit = delta.t() @ sigma
        x = x - eta * (grad_flat - credit)
        lam = lam + alpha * r
    xn = x.reshape(n, d, b).permute(0, 2, 1)
    f_nodes, _ = ll.f_and_grad_x(
        model.decoder.net, enc_out, xn, y, prior_weight, ce_weight,
        prior_qdiag=prior_qdiag, prior_l1=prior_l1,
    )
    loss = f_nodes.mean()
    _hp, _h, logits, _xin = ll.decoder_forward_manual(model.decoder.net, xn)
    pooled = logits.mean(0)
    residual = torch.linalg.vector_norm(delta @ x)
    return loss, pooled, residual


@torch.no_grad()
def _eval_local(model, test_x, test_y, K, eta, rho, alpha, trivial, prior_weight=1.0,
                prior_qdiag=None, prior_l1=0.0):
    total, correct, ce_sum, res_last = 0, 0, 0.0, 0.0
    for images, labels in _batches(test_x, test_y, 128, 999, 0):
        patches = _patches(images, model.cfg)
        enc_in = _enc_input(model, patches)
        out = _al_local_forward(
            model, enc_in, None, K, eta, rho, alpha, trivial, prior_weight,
            ce_weight=0.0, prior_qdiag=prior_qdiag, prior_l1=prior_l1,
        )
        pooled = out["logits"]
        ce = F.cross_entropy(pooled, labels)
        ce_sum += float(ce.item()) * labels.shape[0]
        correct += int((pooled.argmax(1) == labels).sum().item())
        total += labels.shape[0]
        res_last = out["residual"]
    return correct / max(total, 1), ce_sum / max(total, 1), res_last


@torch.no_grad()
def _eval_autograd_al(model, test_x, test_y, K, eta, rho, alpha, prior_weight=1.0,
                      prior_qdiag=None, prior_l1=0.0):
    total, correct, ce_sum, res_last = 0, 0, 0.0, 0.0
    for images, labels in _batches(test_x, test_y, 64, 999, 0):
        patches = _patches(images, model.cfg)
        enc_in = _enc_input(model, patches)
        loss, pooled, residual = _al_autograd_loss(
            model, enc_in, None, K, eta, rho, alpha, prior_weight, ce_weight=0.0,
            prior_qdiag=prior_qdiag, prior_l1=prior_l1,
        )
        ce = F.cross_entropy(pooled, labels)
        ce_sum += float(ce.item()) * labels.shape[0]
        correct += int((pooled.argmax(1) == labels).sum().item())
        total += labels.shape[0]
        res_last = float(residual.item())
    return correct / max(total, 1), ce_sum / max(total, 1), res_last


def _train_A(cfg, epochs, train_x, train_y, test_x, test_y, seed):
    model = _make_model(cfg, seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, correct, total = 0.0, 0, 0
        for images, labels in _batches(train_x, train_y, 64, seed, ep):
            patches = _patches(images, cfg)
            opt.zero_grad()
            logits, aux = model(patches)
            loss, _diag = compute_loss(model, logits, aux, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += float(loss.item()) * labels.shape[0]
            correct += int((logits.argmax(1) == labels).sum().item())
            total += labels.shape[0]
        test_acc, test_ce, _ = _eval_A(model, test_x, test_y, cfg)
        history.append({
            "epoch": ep, "train_loss": loss_sum / max(total, 1),
            "train_acc": correct / max(total, 1), "test_acc": test_acc,
            "test_ce": test_ce, "time": time.time() - t0,
        })
        print(f"A ep{ep} train_loss={loss_sum/max(total,1):.4f} train_acc={correct/max(total,1):.4f} "
              f"test_acc={test_acc:.4f} [{time.time()-t0:.1f}s]")
    return model, history, {"peak_cuda_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0}


@torch.no_grad()
def _eval_A(model, test_x, test_y, cfg):
    model.eval()
    total, correct, ce_sum = 0, 0, 0.0
    for images, labels in _batches(test_x, test_y, 128, 999, 0):
        patches = _patches(images, cfg)
        logits, _aux = model(patches, K=cfg.K_eval)
        ce = F.cross_entropy(logits, labels)
        ce_sum += float(ce.item()) * labels.shape[0]
        correct += int((logits.argmax(1) == labels).sum().item())
        total += labels.shape[0]
    return correct / max(total, 1), ce_sum / max(total, 1), 0.0


def _train_B(cfg, epochs, train_x, train_y, test_x, test_y, seed, K, eta, rho, alpha,
             prior_weight=1.0, lr_dec=1e-3, lr_enc=1e-4, lr_f=1e-4,
             prior_qdiag=None, prior_l1=0.0):
    model = _make_model(cfg, seed)
    params = _al_params(model, trivial=False)
    opt = _al_optimizer(model, trivial=False, lr_dec=lr_dec, lr_enc=lr_enc, lr_f=lr_f)
    history = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, correct, total, res_last = 0.0, 0, 0, 0.0
        for images, labels in _batches(train_x, train_y, 64, seed, ep):
            patches = _patches(images, cfg)
            enc_in = _enc_input(model, patches)
            opt.zero_grad()
            loss, pooled, residual = _al_autograd_loss(
                model, enc_in, labels, K, eta, rho, alpha, prior_weight,
                prior_qdiag=prior_qdiag, prior_l1=prior_l1,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            loss_sum += float(loss.item()) * labels.shape[0]
            correct += int((pooled.argmax(1) == labels).sum().item())
            total += labels.shape[0]
            res_last = float(residual.item())
        test_acc, test_ce, _ = _eval_autograd_al(
            model, test_x, test_y, K, eta, rho, alpha, prior_weight,
            prior_qdiag=prior_qdiag, prior_l1=prior_l1,
        )
        history.append({
            "epoch": ep, "train_loss": loss_sum / max(total, 1),
            "train_acc": correct / max(total, 1), "test_acc": test_acc,
            "test_ce": test_ce, "last_residual": res_last,
            "time": time.time() - t0,
        })
        print(f"B ep{ep} train_loss={loss_sum/max(total,1):.4f} train_acc={correct/max(total,1):.4f} "
              f"test_acc={test_acc:.4f} res={res_last:.3e} [{time.time()-t0:.1f}s]")
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return model, history, {"peak_cuda_gb": peak}


def _train_local(cfg, epochs, train_x, train_y, test_x, test_y, seed,
                 K, eta, rho, alpha, trivial, prior_weight=1.0,
                 lr_dec=1e-3, lr_enc=1e-4, lr_f=1e-4,
                 prior_qdiag=None, prior_l1=0.0):
    model = _make_model(cfg, seed, trivial=trivial)
    params = _al_params(model, trivial)
    opt = _al_optimizer(model, trivial, lr_dec=lr_dec, lr_enc=lr_enc, lr_f=lr_f)
    history = []
    arm_name = "D" if trivial else "C"
    with forbid_backward():
        for ep in range(1, epochs + 1):
            model.train()
            t0 = time.time()
            loss_sum, correct, total, res_last = 0.0, 0, 0, 0.0
            with torch.no_grad():
                for images, labels in _batches(train_x, train_y, 64, seed, ep):
                    patches = _patches(images, cfg)
                    enc_in = _enc_input(model, patches)
                    out = _al_local_forward(
                        model, enc_in, labels, K, eta, rho, alpha, trivial, prior_weight,
                        prior_qdiag=prior_qdiag, prior_l1=prior_l1,
                    )
                    pooled = out["logits"]
                    grads = ll.local_parameter_gradients(
                        model, enc_in, out["enc_out"], out["x"], labels, out["lam"],
                        out["delta"], trivial_sheaf=trivial, prior_weight=prior_weight,
                        prior_qdiag=prior_qdiag, prior_l1=prior_l1,
                    )
                    for p in params:
                        p.grad = grads.get(p)
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    loss_sum += float(out["f_nodes"].mean().item()) * labels.shape[0]
                    correct += int((pooled.argmax(1) == labels).sum().item())
                    total += labels.shape[0]
                    res_last = out["residual"]
            test_acc, test_ce, test_res = _eval_local(
                model, test_x, test_y, K, eta, rho, alpha, trivial, prior_weight,
                prior_qdiag=prior_qdiag, prior_l1=prior_l1,
            )
            history.append({
                "epoch": ep, "train_loss": loss_sum / max(total, 1),
                "train_acc": correct / max(total, 1), "test_acc": test_acc,
                "test_ce": test_ce, "last_residual": res_last,
                "test_last_residual": test_res, "time": time.time() - t0,
            })
            print(f"{arm_name} ep{ep} train_loss={loss_sum/max(total,1):.4f} "
                  f"train_acc={correct/max(total,1):.4f} test_acc={test_acc:.4f} "
                  f"res={res_last:.3e} [{time.time()-t0:.1f}s]")
    return model, history, {"peak_cuda_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A", "B", "C", "D"])
    ap.add_argument("--K", type=int, default=200, help="K_inf for B/C/D")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--train-subset", type=int, default=10000)
    ap.add_argument("--test-subset", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta", type=float, default=0.2)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--prior-weight", type=float, default=0.05)
    ap.add_argument("--lr-dec", type=float, default=1e-3)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--lr-f", type=float, default=1e-4)
    ap.add_argument("--prior-qdiag", type=float, default=None)
    ap.add_argument("--prior-l1", type=float, default=0.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_default_dtype(torch.float32)
    cfg = ModelConfig()
    train_x, train_y, test_x, test_y = _load_mnist(args.train_subset, args.test_subset, args.seed)
    t_all = time.time()
    if args.arm == "A":
        model, history, diag = _train_A(cfg, args.epochs, train_x, train_y, test_x, test_y, args.seed)
    elif args.arm == "B":
        model, history, diag = _train_B(cfg, args.epochs, train_x, train_y, test_x, test_y,
                                        args.seed, args.K, args.eta, args.rho, args.alpha,
                                        args.prior_weight, args.lr_dec, args.lr_enc, args.lr_f,
                                        args.prior_qdiag, args.prior_l1)
    else:
        model, history, diag = _train_local(cfg, args.epochs, train_x, train_y, test_x, test_y,
                                            args.seed, args.K, args.eta, args.rho, args.alpha,
                                            trivial=(args.arm == "D"), prior_weight=args.prior_weight,
                                            lr_dec=args.lr_dec, lr_enc=args.lr_enc, lr_f=args.lr_f,
                                            prior_qdiag=args.prior_qdiag, prior_l1=args.prior_l1)
    result = {
        "arm": args.arm, "K": args.K if args.arm != "A" else cfg.K,
        "epochs": args.epochs, "train_subset": args.train_subset,
        "test_subset": args.test_subset, "seed": args.seed,
        "batch_size": 64, "eta": args.eta, "rho": args.rho, "alpha": args.alpha,
        "prior_weight": args.prior_weight,
        "lr_dec": args.lr_dec, "lr_enc": args.lr_enc, "lr_f": args.lr_f,
        "prior_qdiag": args.prior_qdiag, "prior_l1": args.prior_l1,
        "history": history, "total_time": time.time() - t_all,
        "diag": diag,
        "final_test_acc": history[-1]["test_acc"] if history else None,
        "final_test_ce": history[-1].get("test_ce") if history else None,
    }
    out_path = Path(args.out) if args.out else Path(f"experiments/outputs/phase3_{args.arm}_smoke.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".pt")
    torch.save(model.state_dict(), ckpt_path)
    result["checkpoint"] = str(ckpt_path)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out_path} and {ckpt_path} total={result['total_time']:.1f}s")


if __name__ == "__main__":
    main()
