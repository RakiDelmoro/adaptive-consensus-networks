"""Single frozen entry point for the Sheaf-PC-ALM experiment record.

Usage:
  python -m experiments.run_all --freeze   # rebuild one JSON per phase
  python -m experiments.run_all --run phase2_5  # rerun a phase module group

The frozen artifacts are one consolidated JSON per phase under
``experiments/outputs/phases/`` plus ``experiments/outputs/phase_index.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "outputs"
FROZEN = OUT / "phases"

PHASES = {
    "phase0_inventory": {
        "modules": [],
        "artifacts": {
            "inventory": {
                "grid": "7x7 = 49 agents, 84 undirected 4-connected edges",
                "params": 31837,
                "shape_x_z_u": "(49, B, 16) per-node; u is node consensus dual",
                "restriction_maps_F": "(84, 2, 8, 16)",
                "checkpoint_in_repo": False,
                "claimed_accuracy_96_52_verified_in_repo": False,
            }
        },
    },
    "phase1_e0": {
        "modules": ["experiments.e0_linear"],
        "artifacts": {"e0": "e0_report.json"},
    },
    "phase2_e1": {
        "modules": ["experiments.e1_betti_sweep"],
        "artifacts": {"e1": "e1_betti_sweep.json"},
    },
    "phase2_5_controls": {
        "modules": [
            "experiments.a_conditioning",
            "experiments.b_nonlinear",
            "experiments.c_acceleration",
        ],
        "artifacts": {
            "conditioning": "a_conditioning.json",
            "nonlinear": "b_nonlinear.json",
            "acceleration": "c_acceleration.json",
        },
    },
    "phase2_75_truncation_toy": {
        "modules": [
            "experiments.e_truncation",
            "experiments.f_tiny_train",
            "experiments.g_architecture_diag",
            "experiments.h_gradient_check",
            "experiments.i_cost_model",
        ],
        "artifacts": {
            "truncation": "e_truncation.json",
            "tiny_train": "f_tiny_train.json",
            "architecture": "g_architecture_diag.json",
            "gradient_check": "h_gradient_check.json",
            "cost_model": "i_cost_model.json",
        },
    },
    "phase3_local_alm": {
        "modules": [
            "experiments.phase3_step1_fd",
            "experiments.phase3_stability",
            "experiments.phase3_absorption",
            "experiments.phase3_train",
            "experiments.final_anchor_check",
        ],
        "artifacts": {
            "step1_fd": "phase3_step1_fd.json",
            "stability": "phase3_stability.json",
            "absorption": "phase3_absorption.json",
            "absorption_Btrained": "phase3_absorption_Btrained.json",
            "smoke_A": "phase3_A_smoke.json",
            "smoke_B": "phase3_B_smoke.json",
            "smoke_C": "phase3_C_smoke.json",
            "final_anchor_check": "final_anchor_check.json",
        },
    },
}


def freeze() -> None:
    FROZEN.mkdir(parents=True, exist_ok=True)
    index = {"entry_point": "python -m experiments.run_all --freeze", "phases": {}}
    for phase, spec in PHASES.items():
        consolidated = {"phase": phase}
        for key, rel in spec["artifacts"].items():
            if isinstance(rel, str):
                src = OUT / rel
                consolidated[key] = json.loads(src.read_text()) if src.exists() else None
            else:
                consolidated[key] = rel  # phase0 inline inventory
        dest = FROZEN / f"{phase}.json"
        dest.write_text(json.dumps(consolidated, indent=2) + "\n")
        index["phases"][phase] = {
            "output": str(dest.relative_to(ROOT)),
            "modules": spec["modules"],
            "sources": list(spec["artifacts"].values()),
        }
    (OUT / "phase_index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"wrote {len(PHASES)} frozen phase JSONs to {FROZEN}")


def run_phase(name: str) -> None:
    if name not in PHASES:
        raise SystemExit(f"unknown phase {name}; choose from {', '.join(PHASES)}")
    for module in PHASES[name]["modules"]:
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", choices=list(PHASES))
    args = ap.parse_args()
    if args.run:
        run_phase(args.run)
    if args.freeze or not args.run:
        freeze()


if __name__ == "__main__":
    main()
