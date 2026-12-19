"""Phase 2.75 Task G: repo-model architecture diagnostic (read-only).

Checks the default repo model on random initialization (no model changes):
* the constrained state x is linear; ReLU lives only in encoder/decoder MLPs;
* lasso diagonal-prox hard-thresholding: fraction of x entries exactly at 0
  after the x-update, recorded over K rounds up to K_eval=100.
Uses synthetic uniform patches because no MNIST data directory is present.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from adaptive_consensus.config import ModelConfig
from adaptive_consensus.train import make_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [0, 1, 2]
BATCH = 32
K_RECORD = [1, 2, 5, 10, 20, 50, 100]


def main() -> None:
    torch.set_default_dtype(torch.float32)
    print(f"device: {DEVICE}")
    cfg = ModelConfig()
    d = cfg.d
    per_seed = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = make_model(cfg).to(DEVICE)
        model.eval()
        n = model.n_agents
        patch_dim = model.patch_dim
        patches = torch.rand(n, BATCH, patch_dim, device=DEVICE)
        pos = model.pos_code.unsqueeze(1).expand(-1, BATCH, -1).to(DEVICE)
        enc_in = torch.cat([patches, pos], dim=-1) if model.d_pos > 0 else patches

        x = torch.zeros(n, BATCH, d, device=DEVICE)
        z = torch.zeros_like(x)
        u = torch.zeros_like(x)
        with torch.no_grad():
            enc_out = model.encoder(enc_in)
            records = {}
            for k in range(1, max(K_RECORD) + 1):
                x, z, u, _avg, _energy, _t = model._run_round(x, z, u, enc_out)
                if k in K_RECORD:
                    n_entries = x.numel()
                    zero_frac = float((x == 0).double().mean().item())
                    near_zero_frac = float((x.abs() < 1e-12).double().mean().item())
                    records[str(k)] = {
                        "zero_fraction_exact": zero_frac,
                        "near_zero_fraction_lt_1e-12": near_zero_frac,
                        "zero_entries": int((x == 0).sum().item()),
                        "near_zero_entries": int((x.abs() < 1e-12).sum().item()),
                        "total_entries": int(n_entries),
                        "min_nonzero_abs": (
                            float(x[x != 0].abs().min().item())
                            if (x != 0).any() else 0.0
                        ),
                        "mean_abs_x": float(x.abs().mean().item()),
                    }
        per_seed.append({"seed": seed, "records": records})
        print(
            f"seed={seed} zero_frac(K=20)={records['20']['zero_fraction_exact']:.4f} "
            f"zero_frac(K=100)={records['100']['zero_fraction_exact']:.4f}"
        )

    # Mean / std across initializations per K.
    summary = {}
    for k in K_RECORD:
        vals = [s["records"][str(k)]["zero_fraction_exact"] for s in per_seed]
        near = [s["records"][str(k)]["near_zero_fraction_lt_1e-12"] for s in per_seed]
        summary[str(k)] = {
            "zero_fraction_mean": sum(vals) / len(vals),
            "zero_fraction_std": (
                sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)
            ) ** 0.5,
            "near_zero_fraction_mean": sum(near) / len(near),
        }
    print("[summary]")
    for k in K_RECORD:
        s = summary[str(k)]
        print(f"K={k:3d}: zero_frac={s['zero_fraction_mean']:.4f} "
              f"± {s['zero_fraction_std']:.4f}")

    payload = {
        "device": str(DEVICE),
        "config": {
            "K": cfg.K, "K_eval": cfg.K_eval, "T": cfg.T,
            "objective_mode": cfg.objective_mode, "l1_weight": cfg.l1_weight,
            "d": cfg.d, "k": cfg.k, "batch": BATCH, "seeds": SEEDS,
        },
        "input": "synthetic uniform [0,1] patches (no MNIST data directory present)",
        "per_seed": per_seed,
        "summary_by_K": summary,
        "architecture_note": (
            "Repo constrained state x is linear; ReLU is only inside encoder/decoder "
            "MLPs. ReLU degeneracy for delta*ReLU(x)=0 therefore does not apply to "
            "the repo model unless ReLU is placed on the constrained state."
        ),
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "g_architecture_diag.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
