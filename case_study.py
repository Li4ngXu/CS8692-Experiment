"""Per-molecule deep-dive case study analysis.

Reads eval _eval.pt files and generates comprehensive per-molecule diagnostics:
- Summary table with MAE, Pearson r, error statistics
- Frequency band analysis (power spectrum comparison)
- Error distribution histograms
- Best/worst sample identification
- Spectral overlay plots

Usage:
    python case_study.py path/to/multi_eval.pt --out_dir case_study
    python case_study.py run1_eval.pt run2_eval.pt --out_dir comparison
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import pearsonr


METRICS = [
    ("s_pred", "s_gt", "Entropy", "J/(mol*K)"),
    ("f_pred", "f_gt", "Free Energy", "kJ/mol"),
    ("cv_pred", "cv_gt", "Heat Capacity", "J/(mol*K)"),
]


def load_eval(path):
    """Load eval .pt file and return (results_dict, source_label)."""
    results = torch.load(path, map_location="cpu")
    label = os.path.basename(path).replace("_eval.pt", "")
    return results, label


# ---------------------------------------------------------------------------
# 1. Summary Table
# ---------------------------------------------------------------------------

def summary_table(all_results):
    """Print enhanced per-molecule summary table."""
    for label, results in all_results:
        mol_keys = [k for k in results if k != "_average"]
        avg = results.get("_average", {})

        print(f"\n{'='*70}")
        print(f"CASE STUDY: {label}")
        print(f"Molecules: {', '.join(mol_keys)}")
        print(f"{'='*70}")

        print(f"\n{'Molecule':<16} {'S_MAE':>10} {'S%':>7} {'F_MAE':>10} {'F%':>7} "
              f"{'Cv_MAE':>10} {'Cv%':>7} {'S_r':>8} {'N':>6}")
        print(f"{'-'*95}")

        for mol in mol_keys:
            m = results[mol]
            n = len(m.get("s_pred", []))
            s_pred = np.array(m["s_pred"])
            s_gt = np.array(m["s_gt"])

            r = float("nan")
            if n > 1:
                r, _ = pearsonr(s_pred, s_gt)

            s_rel = m.get("entropy_rel", float("nan"))
            f_rel = m.get("free_energy_rel", float("nan"))
            cv_rel = m.get("heat_cap_rel", float("nan"))

            print(f"{mol:<16} {m['entropy_mae']:>10.4f} {s_rel*100:>6.1f}% "
                  f"{m['free_energy_mae']:>10.4f} {f_rel*100:>6.1f}% "
                  f"{m['heat_cap_mae']:>10.4f} {cv_rel*100:>6.1f}% "
                  f"{r:>8.3f} {n:>6}")

        if avg:
            avg_er = avg.get("entropy_rel", float("nan"))
            avg_fr = avg.get("free_energy_rel", float("nan"))
            avg_cr = avg.get("heat_cap_rel", float("nan"))
            print(f"\n{'AVERAGE':<16} {avg['entropy_mae']:>10.4f} {avg_er*100:>6.1f}% "
                  f"{avg['free_energy_mae']:>10.4f} {avg_fr*100:>6.1f}% "
                  f"{avg['heat_cap_mae']:>10.4f} {avg_cr*100:>6.1f}%")
        print(f"{'='*70}")


# ---------------------------------------------------------------------------
# 2. Frequency Band Analysis
# ---------------------------------------------------------------------------

def frequency_band_analysis(results, out_dir, num_freq=16, window_size=128):
    """Per-band power spectrum comparison.

    Requires ps_pred_bands and ps_gt_bands in eval results (new format).
    """
    dt = 0.5e-15
    freq_axis = np.fft.rfftfreq(window_size, d=dt)[:num_freq]

    mol_keys = [k for k in results if k != "_average"]
    any_missing = False

    for mol in mol_keys:
        m = results[mol]
        if "ps_pred_bands" not in m or "ps_gt_bands" not in m:
            print(f"  Skipping {mol} frequency analysis: no per-band data (re-run eval)")
            any_missing = True
            continue

        ps_pred = np.array(m["ps_pred_bands"])  # [n_samples, K]
        ps_gt = np.array(m["ps_gt_bands"])      # [n_samples, K]

        if ps_pred.ndim != 2 or ps_pred.shape[1] != num_freq:
            print(f"  Skipping {mol}: unexpected per-band shape {ps_pred.shape}")
            any_missing = True
            continue

        mean_pred = ps_pred.mean(axis=0)
        mean_gt = ps_gt.mean(axis=0)

        # Normalize to probability distributions
        pred_dist = mean_pred / (mean_pred.sum() + 1e-8)
        gt_dist = mean_gt / (mean_gt.sum() + 1e-8)

        # Per-band relative error
        rel_err = np.abs(mean_pred - mean_gt) / (np.abs(mean_gt) + 1e-8)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        x = np.arange(num_freq)
        width = 0.35

        # Left: absolute mean power per band
        ax1.bar(x - width / 2, mean_pred, width, label="Pred", alpha=0.8, color="steelblue")
        ax1.bar(x + width / 2, mean_gt, width, label="GT", alpha=0.8, color="tomato")
        ax1.set_xlabel("Frequency band index")
        ax1.set_ylabel("Mean power")
        ax1.set_title(f"{mol} - Power Spectrum")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Right: normalized distribution
        ax2.plot(x, gt_dist, "o-", label="GT distribution", color="steelblue", markersize=5)
        ax2.plot(x, pred_dist, "s--", label="Pred distribution", color="tomato", markersize=5)
        ax2.set_xlabel("Frequency band index")
        ax2.set_ylabel("Normalized power")
        ax2.set_title(f"{mol} - Power Distribution")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{mol}_band_analysis.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  Saved {out_path}")

        # Print top-3 bands with highest relative error
        top3 = np.argsort(rel_err)[-3:][::-1]
        print(f"  {mol} — top error bands (index, rel_err): "
              + ", ".join(f"band {i} ({rel_err[i]:.2f})" for i in top3))

    if any_missing:
        print("\n  Note: some molecules lack per-band data. "
              "Re-run eval with updated run_md17.py to get frequency band info.")


# ---------------------------------------------------------------------------
# 3. Error Distribution
# ---------------------------------------------------------------------------

def error_distribution(results, out_dir):
    """Histograms of per-sample absolute errors for S, F, Cv."""
    mol_keys = [k for k in results if k != "_average"]

    for mol in mol_keys:
        m = results[mol]
        if len(m.get("s_pred", [])) < 2:
            print(f"  Skipping {mol} error distribution: too few samples")
            continue

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        for ax, (pred_key, gt_key, title, unit) in zip(axes, METRICS):
            pred = np.array(m[pred_key])
            gt = np.array(m[gt_key])
            err = np.abs(pred - gt)

            n_bins = max(10, min(50, len(err) // 2))
            ax.hist(err, bins=n_bins, edgecolor="black", alpha=0.7, color="steelblue")
            ax.axvline(err.mean(), color="red", linestyle="--",
                       label=f"mean={err.mean():.3f}")
            ax.axvline(np.median(err), color="orange", linestyle=":",
                       label=f"median={np.median(err):.3f}")
            ax.set_xlabel(f"Absolute Error ({unit})")
            ax.set_ylabel("Count")
            ax.set_title(f"{mol} - {title}")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{mol}_error_dist.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# 4. Best / Worst Samples
# ---------------------------------------------------------------------------

def best_worst_samples(results, out_dir, top_n=3):
    """Identify and visualize top-N best and worst entropy predictions."""
    mol_keys = [k for k in results if k != "_average"]

    for mol in mol_keys:
        m = results[mol]
        s_pred = np.array(m.get("s_pred", []))
        s_gt = np.array(m.get("s_gt", []))

        if len(s_pred) < top_n * 2:
            print(f"  Skipping {mol} best/worst: too few samples ({len(s_pred)})")
            continue

        s_err = np.abs(s_pred - s_gt)
        worst_idx = np.argsort(s_err)[-top_n:][::-1]
        best_idx = np.argsort(s_err)[:top_n]

        indices = np.concatenate([best_idx, worst_idx])
        labels = ([f"Best #{i+1}" for i in range(top_n)] +
                  [f"Worst #{i+1}" for i in range(top_n)])
        colors = ["green"] * top_n + ["red"] * top_n

        fig, axes = plt.subplots(2, top_n, figsize=(4 * top_n, 8))
        axes = axes.flatten()

        for ax, idx, lab, col in zip(axes, indices, labels, colors):
            ax.bar(["Pred", "GT"], [s_pred[idx], s_gt[idx]],
                   color=[col, "gray"], alpha=0.8, edgecolor="black")
            ax.set_title(f"{lab} (idx={idx}, err={s_err[idx]:.3f})", fontsize=9)
            ax.set_ylabel("S J/(mol*K)")
            ax.grid(True, axis="y", alpha=0.3)

        plt.suptitle(f"{mol} - Best / Worst Entropy Predictions", fontsize=12, y=1.02)
        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{mol}_best_worst.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out_path}")

        # Print table
        print(f"\n  {mol} — Top-{top_n} best/worst entropy predictions:")
        print(f"  {'Rank':<8} {'Type':<8} {'Index':>6} {'S_pred':>10} {'S_gt':>10} {'|Err|':>10}")
        for i, idx in enumerate(best_idx):
            print(f"  {i+1:<8} {'best':<8} {idx:>6} {s_pred[idx]:>10.4f} "
                  f"{s_gt[idx]:>10.4f} {s_err[idx]:>10.4f}")
        for i, idx in enumerate(worst_idx):
            print(f"  {top_n+i+1:<8} {'worst':<8} {idx:>6} {s_pred[idx]:>10.4f} "
                  f"{s_gt[idx]:>10.4f} {s_err[idx]:>10.4f}")


# ---------------------------------------------------------------------------
# 5. Spectral Comparison (Power Spectrum Overlay)
# ---------------------------------------------------------------------------

def spectral_comparison(results, out_dir, num_freq=16):
    """Overlay per-sample power spectra: thin lines + thick mean."""
    mol_keys = [k for k in results if k != "_average"]
    any_missing = False

    for mol in mol_keys:
        m = results[mol]
        if "ps_pred_bands" not in m or "ps_gt_bands" not in m:
            print(f"  Skipping {mol} spectral overlay: no per-band data")
            any_missing = True
            continue

        ps_pred = np.array(m["ps_pred_bands"])  # [n_samples, K]
        ps_gt = np.array(m["ps_gt_bands"])      # [n_samples, K]

        if ps_pred.ndim != 2 or ps_pred.shape[1] != num_freq:
            continue

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        x = np.arange(num_freq)

        # Left: raw power spectra
        for i in range(ps_gt.shape[0]):
            ax1.plot(x, ps_gt[i], color="steelblue", alpha=0.15, linewidth=0.5)
            ax1.plot(x, ps_pred[i], color="tomato", alpha=0.15, linewidth=0.5)
        ax1.plot(x, ps_gt.mean(axis=0), color="steelblue", linewidth=2.5, label="GT mean")
        ax1.plot(x, ps_pred.mean(axis=0), color="tomato", linewidth=2.5, label="Pred mean")
        ax1.set_xlabel("Frequency band index")
        ax1.set_ylabel("Power")
        ax1.set_title(f"{mol} - Power Spectra (all samples)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Right: normalized distributions (each sample as a distribution)
        for i in range(ps_gt.shape[0]):
            gt_norm = ps_gt[i] / (ps_gt[i].sum() + 1e-8)
            pred_norm = ps_pred[i] / (ps_pred[i].sum() + 1e-8)
            ax2.plot(x, gt_norm, color="steelblue", alpha=0.15, linewidth=0.5)
            ax2.plot(x, pred_norm, color="tomato", alpha=0.15, linewidth=0.5)

        gt_mean_dist = ps_gt.mean(axis=0) / (ps_gt.mean(axis=0).sum() + 1e-8)
        pred_mean_dist = ps_pred.mean(axis=0) / (ps_pred.mean(axis=0).sum() + 1e-8)
        ax2.plot(x, gt_mean_dist, color="steelblue", linewidth=2.5, label="GT mean dist")
        ax2.plot(x, pred_mean_dist, color="tomato", linewidth=2.5, label="Pred mean dist")
        ax2.set_xlabel("Frequency band index")
        ax2.set_ylabel("Normalized power")
        ax2.set_title(f"{mol} - Power Distributions (all samples)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{mol}_spectral_overlay.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  Saved {out_path}")

    if any_missing:
        print("\n  Note: some molecules lack per-band data. "
              "Re-run eval with updated run_md17.py to get spectral overlays.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Per-molecule deep-dive case study analysis")
    parser.add_argument("eval_pt", nargs="+", help="Path(s) to _eval.pt files")
    parser.add_argument("--out_dir", default="case_study",
                        help="Output directory for plots")
    parser.add_argument("--num_freq", type=int, default=16,
                        help="Number of frequency bands")
    parser.add_argument("--window_size", type=int, default=128,
                        help="FFT window size (for frequency axis)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load all eval files
    all_results = []
    for path in args.eval_pt:
        results, label = load_eval(path)
        all_results.append((label, results))
        print(f"Loaded: {path} ({label})")

    # 1. Summary table
    summary_table(all_results)

    # 2-5. Per-file analysis
    for label, results in all_results:
        print(f"\n--- Analyzing {label} ---")
        file_out_dir = os.path.join(args.out_dir, label)
        os.makedirs(file_out_dir, exist_ok=True)

        frequency_band_analysis(results, file_out_dir,
                                num_freq=args.num_freq,
                                window_size=args.window_size)
        error_distribution(results, file_out_dir)
        best_worst_samples(results, file_out_dir)
        spectral_comparison(results, file_out_dir,
                            num_freq=args.num_freq)

    print(f"\nAll outputs saved to: {args.out_dir}/")


if __name__ == "__main__":
    main()
