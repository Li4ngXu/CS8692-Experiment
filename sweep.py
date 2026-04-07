"""Parameter sweep runner.

Orchestrates multiple run_md17.py experiments from a JSON config file,
collects results into a summary table, and generates comparison plots.

Usage:
    python sweep.py --config sweep_configs/lr_sweep.json --gpu 0
    python sweep.py --config sweep_configs/ablation_sweep.json --dry_run
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import pearsonr


# Boolean flags that use store_true (presence = True, absence = False)
STORE_TRUE_FLAGS = {
    "no_entropy_weight", "no_ps_loss", "no_per_band_zscore",
    "no_zscore", "eval_only", "case_study",
}


def load_config(path):
    """Load and validate sweep config JSON."""
    with open(path) as f:
        cfg = json.load(f)
    assert "name" in cfg, "Config must have 'name'"
    assert "base_args" in cfg, "Config must have 'base_args'"
    assert "variations" in cfg, "Config must have 'variations'"
    for v in cfg["variations"]:
        assert "label" in v, f"Each variation must have 'label': {v}"
    return cfg


def build_cmd(base_args, variation, gpu, eval_only=False):
    """Build CLI argument list for a single variation.

    Args:
        base_args: dict of default args (merged into every variation)
        variation: dict with 'label' + override args
        gpu: CUDA device index

    Returns:
        (cmd_list, label_string)
    """
    cmd = ["python", "run_md17.py"]
    label = variation["label"]

    # Merge base + variation (variation overrides base)
    merged = {**base_args}
    for k, v in variation.items():
        if k == "label":
            continue
        merged[k] = v

    for key, val in merged.items():
        if key in STORE_TRUE_FLAGS:
            if val:
                cmd.append(f"--{key}")
        elif isinstance(val, list):
            cmd.extend([f"--{key}"] + [str(v) for v in val])
        else:
            cmd.extend([f"--{key}", str(val)])

    # Sweep-specific: unique run name and checkpoint to avoid collisions
    cmd.extend([
        "--run_name", f"sweep_{label}",
        "--checkpoint", f"checkpoints/sweep_{label}.pt",
        "--gpu", str(gpu),
    ])

    if eval_only:
        cmd.append("--eval_only")

    return cmd, label


def find_eval_pt(label, checkpoint_dir="checkpoints"):
    """Locate the eval .pt file for a sweep variation."""
    # Try checkpoint-derived path first
    eval_path = os.path.join(checkpoint_dir, f"sweep_{label}_eval.pt")
    if os.path.exists(eval_path):
        return eval_path
    # Fallback: check current directory
    if os.path.exists(f"sweep_{label}_eval.pt"):
        return f"sweep_{label}_eval.pt"
    return None


def run_one(label, cmd, out_dir, log_dir):
    """Run a single variation via subprocess."""
    log_path = os.path.join(log_dir, f"{label}.log")
    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"Command: {' '.join(cmd)}")
    print(f"Log:     {log_path}")
    print(f"{'='*60}")

    t0 = time.time()
    with open(log_path, "w") as log_f:
        result = subprocess.run(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"FAILED ({elapsed:.0f}s) — see {log_path}")
        return False
    else:
        print(f"OK ({elapsed:.0f}s)")
        return True


def collect_results(labels, checkpoint_dir="checkpoints"):
    """Load eval .pt files and extract metrics for all variations.

    Returns list of dicts with label, status, and metric values.
    """
    rows = []
    for label in labels:
        eval_path = find_eval_pt(label, checkpoint_dir)
        if eval_path is None:
            rows.append({"label": label, "status": "FAILED",
                         "spectral_mse": float("nan"),
                         "entropy_mae": float("nan"),
                         "free_energy_mae": float("nan"),
                         "heat_cap_mae": float("nan"),
                         "entropy_rel": float("nan"),
                         "free_energy_rel": float("nan"),
                         "heat_cap_rel": float("nan"),
                         "median_r": float("nan")})
            continue

        try:
            results = torch.load(eval_path, map_location="cpu")
            avg = results.get("_average", {})

            # Compute median Pearson r across all windows
            r_values = []
            for mol, mol_data in results.items():
                if mol == "_average":
                    continue
                ps_pred = mol_data.get("ps_pred_bands", [])
                ps_gt   = mol_data.get("ps_gt_bands", [])
                for i in range(min(len(ps_pred), len(ps_gt))):
                    pp = np.array(ps_pred[i])
                    pg = np.array(ps_gt[i])
                    pp_n = (pp - pp.min()) / (pp.max() - pp.min() + 1e-10)
                    pg_n = (pg - pg.min()) / (pg.max() - pg.min() + 1e-10)
                    r_values.append(pearsonr(pp_n, pg_n)[0])
            median_r = float(np.median(r_values)) if r_values else float("nan")

            rows.append({
                "label": label,
                "status": "OK",
                "spectral_mse": avg.get("spectral_mse", float("nan")),
                "entropy_mae": avg.get("entropy_mae", float("nan")),
                "free_energy_mae": avg.get("free_energy_mae", float("nan")),
                "heat_cap_mae": avg.get("heat_cap_mae", float("nan")),
                "entropy_rel": avg.get("entropy_rel", float("nan")),
                "free_energy_rel": avg.get("free_energy_rel", float("nan")),
                "heat_cap_rel": avg.get("heat_cap_rel", float("nan")),
                "median_r": median_r,
                "_raw": results,
            })
        except Exception as e:
            print(f"  Warning: could not load {eval_path}: {e}")
            rows.append({"label": label, "status": "ERROR",
                         "spectral_mse": float("nan"),
                         "entropy_mae": float("nan"),
                         "free_energy_mae": float("nan"),
                         "heat_cap_mae": float("nan"),
                         "entropy_rel": float("nan"),
                         "free_energy_rel": float("nan"),
                         "heat_cap_rel": float("nan"),
                         "median_r": float("nan")})
    return rows


def print_r_distribution(rows):
    """Print per-window band-level Pearson r histogram for each variation."""
    bins = np.arange(-1.0, 1.05, 0.1)

    for r in rows:
        if r["status"] != "OK" or "_raw" not in r:
            continue
        raw = r["_raw"]
        label = r["label"]

        r_values = []
        for mol, mol_data in raw.items():
            if mol == "_average":
                continue
            ps_pred = mol_data.get("ps_pred_bands", [])
            ps_gt   = mol_data.get("ps_gt_bands", [])
            for i in range(min(len(ps_pred), len(ps_gt))):
                pp = np.array(ps_pred[i])
                pg = np.array(ps_gt[i])
                pp_n = (pp - pp.min()) / (pp.max() - pp.min() + 1e-10)
                pg_n = (pg - pg.min()) / (pg.max() - pg.min() + 1e-10)
                r_values.append(pearsonr(pp_n, pg_n)[0])

        if not r_values:
            continue

        hist, _ = np.histogram(r_values, bins=bins)
        print(f"\n  [{label}] Per-window band-level Pearson r distribution ({len(r_values)} windows):")
        for i in range(len(hist)):
            lo, hi = bins[i], bins[i + 1]
            bar = "#" * (hist[i] // 5)
            print(f"  [{lo:+5.1f}, {hi:+5.1f}): {hist[i]:>5}  {bar}")
        r_arr = np.array(r_values)
        print(f"  mean={r_arr.mean():+.3f}, median={np.median(r_arr):+.3f}, "
              f"r<0: {sum(r_arr < 0)}/{len(r_arr)}")


def print_summary_table(rows, csv_path=None):
    """Pretty-print results table and optionally save as CSV."""
    hdr = f"{'Label':<25} {'Status':<8} {'r_med':>7}"
    print(f"\n{'='*len(hdr)}")
    print(hdr)
    print(f"{'='*len(hdr)}")

    for r in rows:
        mr = r["median_r"]
        r_str = f" {mr:>+6.3f}" if not np.isnan(mr) else f" {'N/A':>7}"
        print(f"{r['label']:<25} {r['status']:<8}{r_str}")

    print(f"{'='*len(hdr)}")

    # Save CSV
    if csv_path:
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        fieldnames = ["label", "status", "median_r"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in fieldnames})
        print(f"\nSaved summary: {csv_path}")


def plot_comparison(rows, out_path):
    """Generate grouped bar chart comparing variations across metrics."""
    mae_metrics = [
        ("spectral_mse", "Spectral MSE", ""),
        ("entropy_mae", "Entropy MAE", "J/(mol*K)"),
        ("free_energy_mae", "Free Energy MAE", "kJ/mol"),
    ]
    rel_metrics = [
        ("entropy_rel", "Entropy Rel. Error (%)", True),
        ("free_energy_rel", "Free Energy Rel. Error (%)", True),
        ("heat_cap_rel", "Heat Cap Rel. Error (%)", True),
    ]

    ok_rows = [r for r in rows if r["status"] == "OK"]
    if len(ok_rows) < 2:
        print("  Skipping comparison plot: fewer than 2 successful runs")
        return

    labels = [r["label"] for r in ok_rows]
    x = np.arange(len(labels))
    width = 0.2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Top row: absolute MAE
    for ax, (key, title, unit) in zip(axes[0], mae_metrics):
        vals = [r[key] for r in ok_rows]
        bars = ax.bar(x, vals, width, color="steelblue", edgecolor="black", alpha=0.8)
        ax.set_xlabel("Variation")
        ax.set_ylabel(unit if unit else title)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{v:.4f}", ha="center", va="bottom", fontsize=7)

    # Bottom row: relative error (%)
    for ax, (key, title, is_pct) in zip(axes[1], rel_metrics):
        vals = [r[key] * 100 for r in ok_rows]  # convert to %
        bars = ax.bar(x, vals, width, color="tomato", edgecolor="black", alpha=0.8)
        ax.set_xlabel("Variation")
        ax.set_ylabel("%")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{v:.1f}%", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Parameter sweep runner")
    parser.add_argument("--config", required=True, help="Path to sweep config JSON")
    parser.add_argument("--out_dir", default="sweep_results",
                        help="Directory for results (default: sweep_results)")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip variations that already have _eval.pt")
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip training, evaluate from existing checkpoints")
    parser.add_argument("--plot", action="store_true",
                        help="Generate comparison plot (disabled by default)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sweep_name = cfg["name"]
    base_args = cfg["base_args"]
    variations = cfg["variations"]

    out_dir = os.path.join(args.out_dir, sweep_name)
    log_dir = os.path.join(out_dir, "logs")

    print(f"Sweep: {sweep_name}")
    print(f"Variations: {len(variations)}")
    print(f"Output: {out_dir}")

    # Build all commands
    cmds = []
    for var in variations:
        cmd, label = build_cmd(base_args, var, args.gpu, eval_only=args.eval_only)
        cmds.append((label, cmd))

    if args.dry_run:
        print(f"\n{'='*60}")
        print("DRY RUN — commands that would be executed:")
        print(f"{'='*60}")
        for label, cmd in cmds:
            print(f"\n  [{label}]")
            print(f"  {' '.join(cmd)}")
        return

    # Execute
    os.makedirs(log_dir, exist_ok=True)
    labels = []

    for label, cmd in cmds:
        # Skip if eval already exists
        if args.skip_existing:
            eval_path = find_eval_pt(label)
            if eval_path is not None:
                print(f"\nSkipping {label}: _eval.pt already exists")
                labels.append(label)
                continue

        success = run_one(label, cmd, out_dir, log_dir)
        labels.append(label)

    # Collect and report results
    rows = collect_results(labels)
    csv_path = os.path.join(out_dir, "summary.csv")
    print_summary_table(rows, csv_path=csv_path)
    print_r_distribution(rows)
    if args.plot:
        plot_comparison(rows, os.path.join(out_dir, "comparison.png"))


if __name__ == "__main__":
    main()
