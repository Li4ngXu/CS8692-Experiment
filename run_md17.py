"""
run_md17.py  —  Integrated multi-molecule training + evaluation for the
Spectral Volume Diffusion model on MD17 / rMD17.

Usage:
    # Default: all 8 molecules, temporal 70/10/20 split
    python run_md17.py

    # Select specific molecules
    python run_md17.py --molecules aspirin benzene ethanol

    # Custom split ratios
    python run_md17.py --train_ratio 0.8 --val_ratio 0.1 --eval_ratio 0.1

    # GPU selection
    python run_md17.py --gpu 1

    # Eval only (skip train/val data loading)
    python run_md17.py --eval_only --checkpoint checkpoints/multi.pt
"""

import os
import random
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from tqdm import tqdm


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from models.vibration_diffusion import VibrationDiffusionModel
from utils.data_prepare import prepare_temporal_split_dataloaders
from md17_eva import calculate_vibrational_entropy, calculate_free_energy, calculate_heat_capacity

# Default: all 8 rMD17 molecules, temporal split within each
ALL_MOLECULES = [
    "aspirin", "azobenzene", "benzene", "ethanol",
    "malonaldehyde", "naphthalene", "paracetamol", "toluene",
]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stops training when val loss does not improve, or when overfitting is detected."""

    def __init__(self, patience=15, min_delta=1e-6, max_overfit_ratio=1.5, warmup_epochs=20):
        self.patience  = patience
        self.min_delta = min_delta
        self.max_overfit_ratio = max_overfit_ratio
        self.warmup_epochs = warmup_epochs
        self.counter    = 0
        self.best_loss  = None
        self.best_epoch = 0
        self.early_stop = False
        self._best_state = None

    def __call__(self, val_loss, train_loss, model, epoch=0):
        # 1. Check for NaNs
        if np.isnan(val_loss) or np.isinf(val_loss) or np.isnan(train_loss) or np.isinf(train_loss):
            tqdm.write(f"  [EarlyStopping] Loss is NaN/Inf! Triggering early stop.")
            self.early_stop = True
            return self.early_stop

        # 2. Always update best state if val loss improved (before any early-stop checks)
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            tqdm.write(f"  [EarlyStopping] Val Loss improved: {self.best_loss} → {val_loss:.6f}")
            self.best_loss   = val_loss
            self.best_epoch  = epoch
            self._best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter     = 0
        else:
            self.counter += 1
            tqdm.write(f"  [EarlyStopping] No improvement {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                tqdm.write(f"  [EarlyStopping] Patience limit reached.")
                self.early_stop = True

        # 3. Check for severe overfitting (val loss >> train loss) — skip during warmup
        if epoch >= self.warmup_epochs and train_loss > 0 and (val_loss / train_loss) > self.max_overfit_ratio:
            tqdm.write(f"  [EarlyStopping] Overfitting detected! Val ({val_loss:.4f}) >> Train ({train_loss:.4f}). Restoring best.")
            self.early_stop = True

        return self.early_stop

    def restore_best(self, model):
        if self._best_state is not None:
            model.load_state_dict(self._best_state)


class EMA:
    """Exponential Moving Average of model parameters.

    Maintains a shadow copy of averaged weights. Use EMA weights for
    validation and evaluation — they are much smoother and robust to
    outlier batches that can corrupt raw weights.  Lazy-initializes on
    first update() call to support models with lazy modules.
    """

    def __init__(self, decay=0.999):
        self.decay = decay
        self.shadow = None

    @staticmethod
    def _clone(v):
        try:
            return v.detach().clone()
        except ValueError:
            return None  # skip uninitialized parameters (unused EGNN/GIN)

    def update(self, model):
        state = model.state_dict()
        if self.shadow is None:
            self.shadow = {k: self._clone(v) for k, v in state.items()}
            self.shadow = {k: v for k, v in self.shadow.items() if v is not None}
        else:
            for k, v in state.items():
                v_clone = self._clone(v)
                if v_clone is not None and k in self.shadow:
                    self.shadow[k].mul_(self.decay).add_(v_clone, alpha=1 - self.decay)

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow if self.shadow else {}}

    def load_state_dict(self, state):
        self.decay = state["decay"]
        # Merge checkpoint shadow into current shadow (checkpoint may have
        # been saved from a different model state with different keys)
        ckpt_shadow = state.get("shadow", {})
        if self.shadow is not None:
            for k, v in ckpt_shadow.items():
                self.shadow[k] = v
        else:
            self.shadow = dict(ckpt_shadow)

    def apply_to(self, model):
        if self.shadow is not None:
            model.load_state_dict(self.shadow, strict=False)


def target_to_unet(target_s):
    """[B, K, N, 6] → [B, K*6, N, 1] for 2-D UNet."""
    B, K, N, _ = target_s.shape
    x = target_s.permute(0, 1, 3, 2).reshape(B, K * 6, N).unsqueeze(-1)
    return x


def unet_to_spectral(pred_raw, B, N, num_freq):
    """[B, K*6, N, 1] → [B, K, N, 6]."""
    x = pred_raw.squeeze(-1).permute(0, 2, 1).reshape(B, N, num_freq, 6).permute(0, 2, 1, 3)
    return x


def save_loss_figure(avg_train, avg_val, per_mol_train, per_mol_val, path,
                     train_molecules, val_molecules):
    """
    Two-row figure:
      Row 1 — overall average train vs val loss
      Row 2 — per-molecule subplot with train + val overlaid (temporal split)
    """
    colors = plt.cm.tab10.colors
    epochs = range(1, len(avg_train) + 1)
    n_mols = len(train_molecules)

    fig = plt.figure(figsize=(max(16, 4 * n_mols), 10))
    gs  = fig.add_gridspec(2, n_mols, hspace=0.4, wspace=0.35)

    # ── Row 1: overall average train + val ───────────────────────────────────
    ax_avg = fig.add_subplot(gs[0, :])
    ax_avg.plot(epochs, avg_train, linewidth=2, color="steelblue", label="Train avg")
    ax_avg.plot(epochs, avg_val,   linewidth=2, color="tomato",    label="Val avg", linestyle="--")
    ax_avg.set_xlabel("Epoch")
    ax_avg.set_ylabel("Loss")
    ax_avg.set_title(f"Molecules: {', '.join(train_molecules)}")
    ax_avg.legend()
    ax_avg.grid(True, alpha=0.3)
    finite = [v for v in avg_train + avg_val if v == v]
    if finite and max(finite) / max(min(finite), 1e-12) > 10:
        ax_avg.set_yscale("log")

    # ── Row 2: per-molecule train + val overlaid ─────────────────────────────
    for i, mol in enumerate(train_molecules):
        ax = fig.add_subplot(gs[1, i])
        t_losses = per_mol_train.get(mol, [])
        v_losses = per_mol_val.get(mol, [])
        if t_losses:
            ax.plot(range(1, len(t_losses) + 1), t_losses,
                    linewidth=1.5, color="steelblue", label="Train", alpha=0.9)
        if v_losses:
            ax.plot(range(1, len(v_losses) + 1), v_losses,
                    linewidth=1.5, color="tomato", label="Val", linestyle="--", alpha=0.9)
        ax.set_title(mol, fontsize=10)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("Loss", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        all_v = t_losses + v_losses
        finite_v = [v for v in all_v if v == v]
        if finite_v and max(finite_v) / max(min(finite_v), 1e-12) > 10:
            ax.set_yscale("log")

    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss figure saved → {path}")


def save_loss_figure_best_only(avg_train, avg_val, per_mol_train, per_mol_val, path,
                               train_molecules, val_molecules, best_epoch):
    """Same layout as save_loss_figure but truncated to epoch ≤ best_epoch."""
    colors = plt.cm.tab10.colors
    n_mols = len(train_molecules)
    cut = min(best_epoch, len(avg_train))

    fig = plt.figure(figsize=(max(16, 4 * n_mols), 10))
    gs  = fig.add_gridspec(2, n_mols, hspace=0.4, wspace=0.35)

    # ── Row 1: overall average train + val ───────────────────────────────────
    ax_avg = fig.add_subplot(gs[0, :])
    epochs = range(1, cut + 1)
    ax_avg.plot(epochs, avg_train[:cut], linewidth=2, color="steelblue", label="Train avg")
    ax_avg.plot(epochs, avg_val[:cut],   linewidth=2, color="tomato",    label="Val avg", linestyle="--")
    ax_avg.set_xlabel("Epoch")
    ax_avg.set_ylabel("Loss")
    ax_avg.set_title(f"Molecules: {', '.join(train_molecules)}")
    ax_avg.legend()
    ax_avg.grid(True, alpha=0.3)
    finite = [v for v in list(avg_train[:cut]) + list(avg_val[:cut]) if v == v]
    if finite and max(finite) / max(min(finite), 1e-12) > 10:
        ax_avg.set_yscale("log")

    # ── Row 2: per-molecule train + val overlaid ─────────────────────────────
    for i, mol in enumerate(train_molecules):
        ax = fig.add_subplot(gs[1, i])
        t_losses = per_mol_train.get(mol, [])[:cut]
        v_losses = per_mol_val.get(mol, [])[:cut]
        if t_losses:
            ax.plot(range(1, len(t_losses) + 1), t_losses,
                    linewidth=1.5, color="steelblue", label="Train", alpha=0.9)
        if v_losses:
            ax.plot(range(1, len(v_losses) + 1), v_losses,
                    linewidth=1.5, color="tomato", label="Val", linestyle="--", alpha=0.9)
        ax.set_title(mol, fontsize=10)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("Loss", fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        all_v = t_losses + v_losses
        finite_v = [v for v in all_v if v == v]
        if finite_v and max(finite_v) / max(min(finite_v), 1e-12) > 10:
            ax.set_yscale("log")

    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss figure (best only) saved → {path}")


def save_eval_figure(results, path, eval_molecules):
    """
    results: dict {molecule: {spectral_mse, entropy_mae, ..., entropy_rel, ...}}
    Two-row layout: top = MAE, bottom = relative error (%).
    """
    mols     = eval_molecules
    mse_vals = [results[m]["spectral_mse"]       for m in mols]
    ent_vals = [results[m]["entropy_mae"]         for m in mols]
    fe_vals  = [results[m]["free_energy_mae"]     for m in mols]
    cv_vals  = [results[m]["heat_cap_mae"]        for m in mols]
    ent_rel  = [results[m].get("entropy_rel", float("nan"))    for m in mols]
    fe_rel   = [results[m].get("free_energy_rel", float("nan")) for m in mols]
    cv_rel   = [results[m].get("heat_cap_rel", float("nan"))   for m in mols]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors = plt.cm.tab10.colors[:len(mols)]
    x = range(len(mols))

    # --- Top row: absolute MAE ---
    # Spectral MSE
    ax = axes[0, 0]
    bars = ax.bar(x, mse_vals, color=colors, edgecolor="black", linewidth=0.7)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(mols, rotation=15, ha="right")
    ax.set_ylabel("Spectral MSE")
    ax.set_title("Spectral MSE")
    ax.grid(True, axis="y", alpha=0.3)

    # Entropy MAE
    ax = axes[0, 1]
    bars = ax.bar(x, ent_vals, color=colors, edgecolor="black", linewidth=0.7)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(mols, rotation=15, ha="right")
    ax.set_ylabel("MAE  J/(mol·K)")
    ax.set_title("Entropy MAE")
    ax.grid(True, axis="y", alpha=0.3)

    # Free Energy MAE
    ax = axes[0, 2]
    bars = ax.bar(x, fe_vals, color=colors, edgecolor="black", linewidth=0.7)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(mols, rotation=15, ha="right")
    ax.set_ylabel("MAE  kJ/mol")
    ax.set_title("Free Energy MAE")
    ax.grid(True, axis="y", alpha=0.3)

    # --- Bottom row: relative error (%) ---
    # Entropy relative
    ax = axes[1, 0]
    bars = ax.bar(x, [v * 100 for v in ent_rel], color=colors, edgecolor="black", linewidth=0.7)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(mols, rotation=15, ha="right")
    ax.set_ylabel("Relative Error (%)")
    ax.set_title("Entropy Relative Error")
    ax.grid(True, axis="y", alpha=0.3)

    # Free Energy relative
    ax = axes[1, 1]
    bars = ax.bar(x, [v * 100 for v in fe_rel], color=colors, edgecolor="black", linewidth=0.7)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(mols, rotation=15, ha="right")
    ax.set_ylabel("Relative Error (%)")
    ax.set_title("Free Energy Relative Error")
    ax.grid(True, axis="y", alpha=0.3)

    # Heat Capacity relative
    ax = axes[1, 2]
    bars = ax.bar(x, [v * 100 for v in cv_rel], color=colors, edgecolor="black", linewidth=0.7)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(mols, rotation=15, ha="right")
    ax.set_ylabel("Relative Error (%)")
    ax.set_title("Heat Capacity Relative Error")
    ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle(f"Evaluation — {', '.join(mols)}", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Eval figure saved → {path}")


def save_case_study_figure(results, eval_molecules, fig_dir, no_figures=False):
    """
    Case study analysis: diagnose why some molecules/samples perform well or poorly.

    Generates figures (when no_figures=False):
      - case_study_best_worst_peak*.png  — best/worst sample power spectrum comparison
      - case_study_*_peak*.png          — temporal context comparison
      - case_study_worst_flipped.png    — worst cases: original vs flipped prediction
    """
    # ── Figure 2: Best/worst per GT peak band ──────────────────────────────
    n_show = 3  # top/bottom N samples

    # Pre-compute shape errors and GT peak bands for all molecules
    mol_data = {}
    for mol in eval_molecules:
        r = results[mol]
        n = len(r["s_pred"])
        shape_errs = []
        gt_peak_bands = []
        for i in range(n):
            ps_p = np.array(r["ps_pred_bands"][i])
            ps_g = np.array(r["ps_gt_bands"][i])
            ps_p_norm = (ps_p - ps_p.min()) / (ps_p.max() - ps_p.min() + 1e-10)
            ps_g_norm = (ps_g - ps_g.min()) / (ps_g.max() - ps_g.min() + 1e-10)
            shape_errs.append(np.mean((ps_p_norm - ps_g_norm) ** 2))
            gt_peak_bands.append(int(np.argmax(ps_g)))
        mol_data[mol] = {
            "r": r,
            "shape_errs": np.array(shape_errs),
            "gt_peak_bands": np.array(gt_peak_bands),
        }

    # Find the top-2 most common GT peak bands across all molecules
    from collections import Counter
    all_peaks = []
    for mol in eval_molecules:
        all_peaks.extend(mol_data[mol]["gt_peak_bands"].tolist())
    peak_counts = Counter(all_peaks)
    top_peak_bands = [pb for pb, _ in peak_counts.most_common(2)]

    for peak_band in top_peak_bands:
        fig, axes = plt.subplots(n_mols, 2 * n_show, figsize=(4 * 2 * n_show, 3.5 * n_mols),
                                 squeeze=False)

        for row, mol in enumerate(eval_molecules):
            r = mol_data[mol]["r"]
            shape_errs = mol_data[mol]["shape_errs"]
            gt_peak_bands = mol_data[mol]["gt_peak_bands"]

            # Filter samples whose GT peak band matches
            mask = gt_peak_bands == peak_band
            if not mask.any():
                continue
            masked_errs = np.full(len(shape_errs), np.inf)
            masked_errs[mask] = shape_errs[mask]
            ranked = np.argsort(masked_errs)
            ranked = ranked[np.isfinite(masked_errs[ranked])]  # drop inf

            if len(ranked) == 0:
                continue

            n_best = min(n_show, len(ranked))
            n_worst = min(n_show, len(ranked))
            best_idx = ranked[:n_best]
            worst_idx = ranked[-n_worst:][::-1]

            for col_offset, (label, indices) in enumerate([
                ("Best", best_idx),
                ("Worst", worst_idx),
            ]):
                for j, idx in enumerate(indices):
                    col = col_offset * n_show + j
                    ax = axes[row, col]

                    ps_pred = np.array(r["ps_pred_bands"][idx])
                    ps_gt   = np.array(r["ps_gt_bands"][idx])

                    # Normalize each to [0,1] separately
                    ps_pred = (ps_pred - ps_pred.min()) / (ps_pred.max() - ps_pred.min() + 1e-10)
                    ps_gt   = (ps_gt - ps_gt.min()) / (ps_gt.max() - ps_gt.min() + 1e-10)

                    ax.plot(range(K), ps_gt,   "o-", color="steelblue", markersize=3,
                            linewidth=1.5, label="GT")
                    ax.plot(range(K), ps_pred, "s--", color="tomato", markersize=3,
                            linewidth=1.5, label="Pred")
                    ax.fill_between(range(K), ps_gt, ps_pred, alpha=0.15, color="gray")

                    ax.set_xticks(range(K))
                    ax.set_xticklabels(band_labels, fontsize=7)
                    ax.set_title(f"{mol} #{idx}", fontsize=9)
                    if row == 0 and j == 0:
                        ax.set_ylabel(label)
                    ax.grid(True, alpha=0.3)
                    if col == 0:
                        ax.legend(fontsize=7)

        plt.suptitle(f"Case Study — Best/Worst (GT peak=band {peak_band})",
                     fontsize=13)
        plt.tight_layout()
        path = os.path.join(fig_dir, f"case_study_best_worst_peak{peak_band}.png")
        if not no_figures:
            os.makedirs(fig_dir, exist_ok=True)
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Case study best/worst (peak={peak_band}) figure saved → {path}")
        plt.close(fig)

    # ── Figure 2b: Temporal context for best/worst at each peak band ───────
    # 4 separate figures: peak1-best, peak1-worst, peak2-best, peak2-worst
    # Each figure: per-molecule rows, 5 subplots (n-2, n-1, center, n+1, n+2)
    for pi, peak_band in enumerate(top_peak_bands):
        peak_label = pi + 1  # 1-indexed

        # Collect best/worst index per molecule for this peak band
        mol_best_worst = {}
        for mol in eval_molecules:
            shape_errs = mol_data[mol]["shape_errs"]
            gt_peak_bands = mol_data[mol]["gt_peak_bands"]
            n_total = len(shape_errs)
            mask = gt_peak_bands == peak_band
            if not mask.any():
                continue
            masked_errs = np.full(n_total, np.inf)
            masked_errs[mask] = shape_errs[mask]
            ranked = np.argsort(masked_errs)
            ranked = ranked[np.isfinite(masked_errs[ranked])]
            if len(ranked) == 0:
                continue
            mol_best_worst[mol] = (ranked[0], ranked[-1])

        if not mol_best_worst:
            continue

        for bw_label, bw_key in [("best", 0), ("worst", 1)]:
            fig, axes = plt.subplots(len(mol_best_worst), 5,
                                     figsize=(3.2 * 5, 3.5 * len(mol_best_worst)),
                                     squeeze=False)

            for row, mol in enumerate(mol_best_worst):
                best_idx, worst_idx = mol_best_worst[mol]
                center_idx = best_idx if bw_key == 0 else worst_idx
                n_total = len(mol_data[mol]["shape_errs"])
                r = mol_data[mol]["r"]

                offsets = [-2, -1, 0, 1, 2]
                neighbor_indices = []
                for d in offsets:
                    ni = center_idx + d
                    neighbor_indices.append(ni if 0 <= ni < n_total else None)

                for col, (idx, d) in enumerate(zip(neighbor_indices, offsets)):
                    ax = axes[row, col]

                    if idx is None:
                        ax.set_visible(False)
                        continue

                    ps_p = np.array(r["ps_pred_bands"][idx])
                    ps_g = np.array(r["ps_gt_bands"][idx])
                    ps_p_norm = (ps_p - ps_p.min()) / (ps_p.max() - ps_p.min() + 1e-10)
                    ps_g_norm = (ps_g - ps_g.min()) / (ps_g.max() - ps_g.min() + 1e-10)

                    rv = pearsonr(ps_p_norm, ps_g_norm)[0]

                    ax.plot(range(K), ps_g_norm, "o-", color="steelblue",
                            markersize=3, linewidth=1.5, label="GT")
                    ax.plot(range(K), ps_p_norm, "s--", color="tomato",
                            markersize=3, linewidth=1.5, label="Pred")
                    ax.fill_between(range(K), ps_g_norm, ps_p_norm, alpha=0.15, color="gray")

                    is_center = (d == 0)
                    offset_str = f"n{d:+d}" if d != 0 else "n"
                    title_str = f"{mol} #{idx}\n{offset_str}  r={rv:+.3f}"
                    if is_center:
                        ax.set_title(title_str, fontsize=9, fontweight="bold")
                    else:
                        ax.set_title(title_str, fontsize=8)

                    ax.set_xticks(range(K))
                    ax.set_xticklabels(band_labels, fontsize=7)
                    ax.grid(True, alpha=0.3)
                    if col == 0 and row == 0:
                        ax.legend(fontsize=7)

            plt.suptitle(f"Case Study — Peak {peak_label} ({bw_label.capitalize()}) — Temporal Context [n-2, n-1, n, n+1, n+2]",
                         fontsize=13)
            plt.tight_layout()
            path = os.path.join(fig_dir, f"case_study_{bw_label}_peak{peak_label}.png")
            if not no_figures:
                os.makedirs(fig_dir, exist_ok=True)
                plt.savefig(path, dpi=150, bbox_inches="tight")
                print(f"Case study {bw_label} temporal context (peak={peak_label}) saved → {path}")
            plt.close(fig)

    # ── Figure 2c: Worst case with pred flipped ────────────────────────────
    fig, axes = plt.subplots(n_mols, n_show, figsize=(5 * n_show, 3.5 * n_mols),
                             squeeze=False)

    flip_r_values = {}  # store for later analysis
    for row, mol in enumerate(eval_molecules):
        r = mol_data[mol]["r"]
        shape_errs = mol_data[mol]["shape_errs"]
        ranked = np.argsort(shape_errs)
        worst_idx = ranked[-n_show:][::-1]

        for j, idx in enumerate(worst_idx):
            ax = axes[row, j]

            ps_pred = np.array(r["ps_pred_bands"][idx])
            ps_gt   = np.array(r["ps_gt_bands"][idx])

            # Normalize each to [0,1]
            ps_pred_norm = (ps_pred - ps_pred.min()) / (ps_pred.max() - ps_pred.min() + 1e-10)
            ps_gt_norm   = (ps_gt - ps_gt.min()) / (ps_gt.max() - ps_gt.min() + 1e-10)

            # Flip pred: 1 - normalized
            ps_pred_flipped = 1.0 - ps_pred_norm

            ax.plot(range(K), ps_gt_norm,         "o-", color="steelblue", markersize=3,
                    linewidth=1.5, label="GT")
            ax.plot(range(K), ps_pred_norm,        "s--", color="tomato", markersize=3,
                    linewidth=1.5, label="Pred")
            ax.plot(range(K), ps_pred_flipped,     "^:", color="green", markersize=3,
                    linewidth=1.5, label="Pred flipped")

            r_orig = pearsonr(ps_pred_norm, ps_gt_norm)[0]
            r_flip = pearsonr(ps_pred_flipped, ps_gt_norm)[0]
            ax.set_title(f"{mol} #{idx}\nr={r_orig:.3f} → flip r={r_flip:.3f}", fontsize=9)

            ax.set_xticks(range(K))
            ax.set_xticklabels(band_labels, fontsize=7)
            if row == 0 and j == 0:
                ax.set_ylabel("Worst")
            ax.grid(True, alpha=0.3)
            if row == 0 and j == 0:
                ax.legend(fontsize=7)

    plt.suptitle("Case Study — Worst Cases: Original vs Flipped Pred", fontsize=13)
    plt.tight_layout()
    path = os.path.join(fig_dir, "case_study_worst_flipped.png")
    if not no_figures:
        os.makedirs(fig_dir, exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Case study worst flipped figure saved → {path}")
    plt.close(fig)


def train_step(model, z_embed, batch, device, num_timesteps, encoder="attention",
               scaler=None, entropy_weight=True, ps_loss=True, ps_loss_weight=0.1,
               per_band_zscore=True, no_zscore=False, entropy_weight_floor=0.01):
    """Single batch training step. Returns scalar loss. Uses AMP if scaler provided."""
    pos_g0   = batch["input_pos"].to(device, non_blocking=True)       # [B, N, 3]
    target_s = batch["spectral_target"].to(device, non_blocking=True) # [B, K, N, 6]
    z        = batch["z"].to(device, non_blocking=True)               # [B, N]

    B = pos_g0.shape[0]

    with torch.autocast(device_type="cuda", enabled=(scaler is not None)):
        x_start = target_to_unet(target_s)
        if no_zscore:
            pass  # use raw FAN-normalized data, no z-score
        elif per_band_zscore:
            # Per-band z-score: each group of 6 channels gets its own mu/sigma,
            # preserving inter-band amplitude ratios for entropy weighting.
            B, C, N, W = x_start.shape
            num_freq = C // 6
            x_grouped = x_start.view(B, num_freq, 6, N, W)
            mu    = x_grouped.mean(dim=[0, 2, 3, 4], keepdim=True)
            sigma = x_grouped.std(dim=[0, 2, 3, 4], keepdim=True) + 1e-8
            x_start = (x_grouped - mu) / sigma
            x_start = x_start.view(B, C, N, W)
        else:
            # Global z-score (legacy)
            mu    = x_start.mean()
            sigma = x_start.std() + 1e-8
            x_start = (x_start - mu) / sigma

        if encoder == "attention":
            context = model.encode_molecule(z_embed(z), pos=pos_g0)
        else:
            context = model.simple_encode(z_embed(z).mean(dim=1), pos=pos_g0)

        # Inject molecular geometry for EGNN denoiser
        if hasattr(model.unet, 'set_geometry'):
            model.unet.set_geometry(pos_g0)

        t    = torch.randint(0, num_timesteps, (B,), device=device).long()
        loss = model.diffusion.p_loss(x_start, t, context=context,
                                      use_entropy_weight=entropy_weight,
                                      use_ps_loss=ps_loss,
                                      ps_loss_weight=ps_loss_weight,
                                      entropy_weight_floor=entropy_weight_floor)

    return loss


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_training(cfg, model, train_loaders, val_loaders, device, z_embed):
    """
    train_loaders: dict {mol: DataLoader}  — training split for each molecule
    val_loaders:   dict {mol: DataLoader}  — validation split for each molecule (later windows)
    Early stopping on validation loss across val splits.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    lr_min = cfg.lr_min if cfg.lr_min is not None else cfg.lr * 0.01
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=lr_min
    )
    stopper = EarlyStopping(patience=cfg.patience, max_overfit_ratio=cfg.overfit_ratio, warmup_epochs=cfg.warmup_epochs)
    scaler  = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    ema     = EMA(decay=0.999)
    if scaler:
        print("Mixed precision (AMP) enabled")

    os.makedirs(os.path.dirname(cfg.checkpoint), exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    train_names = list(train_loaders.keys())
    val_names   = list(val_loaders.keys())
    print(f"\n{'='*55}")
    print(f"TRAINING on   : {train_names}")
    print(f"VALIDATING on : {val_names}")
    print(f"Epochs: {cfg.epochs}  |  LR: {cfg.lr}  |  Patience: {cfg.patience}")
    print(f"{'='*55}")

    avg_train_losses = []
    avg_val_losses   = []
    per_mol_train    = {m: [] for m in train_names}
    per_mol_val      = {m: [] for m in val_names}

    for epoch in tqdm(range(1, cfg.epochs + 1), desc="Epochs"):
        t0 = time.time()

        # ── Training pass ────────────────────────────────────────────────────
        model.train()
        tr_loss_acc  = {m: 0.0 for m in train_names}
        tr_batch_cnt = {m: 0   for m in train_names}

        for mol, loader in train_loaders.items():
            for batch in loader:
                optimizer.zero_grad()
                loss = train_step(model, z_embed, batch, device,
                                  model.diffusion.num_timesteps,
                                  encoder=cfg.encoder, scaler=scaler,
                                  entropy_weight=not cfg.no_entropy_weight,
                                  ps_loss=not cfg.no_ps_loss,
                                  ps_loss_weight=cfg.ps_loss_weight,
                                  per_band_zscore=not cfg.no_per_band_zscore,
                                  no_zscore=cfg.no_zscore,
                                  entropy_weight_floor=cfg.entropy_weight_floor)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                ema.update(model)
                tr_loss_acc[mol]  += loss.item()
                tr_batch_cnt[mol] += 1

        scheduler.step()

        # ── Validation pass (use EMA weights for stability) ─────────────────
        ema.apply_to(model)
        model.eval()
        val_loss_acc  = {m: 0.0 for m in val_names}
        val_batch_cnt = {m: 0   for m in val_names}

        with torch.no_grad():
            for mol, loader in val_loaders.items():
                for batch in loader:
                    loss = train_step(model, z_embed, batch, device,
                                      model.diffusion.num_timesteps,
                                      encoder=cfg.encoder, scaler=None,
                                      entropy_weight=not cfg.no_entropy_weight,
                                      ps_loss=not cfg.no_ps_loss,
                                      ps_loss_weight=cfg.ps_loss_weight,
                                      per_band_zscore=not cfg.no_per_band_zscore,
                                      no_zscore=cfg.no_zscore,
                                  entropy_weight_floor=cfg.entropy_weight_floor)
                    val_loss_acc[mol]  += loss.item()
                    val_batch_cnt[mol] += 1

        # Restore raw weights for training (EMA only used for eval)
        model.train()
        for mol in train_names:
            per_mol_train[mol].append(tr_loss_acc[mol] / max(tr_batch_cnt[mol], 1))
        for mol in val_names:
            per_mol_val[mol].append(val_loss_acc[mol] / max(val_batch_cnt[mol], 1))

        avg_tr  = sum(per_mol_train[m][-1] for m in train_names) / len(train_names)
        avg_val = sum(per_mol_val[m][-1]   for m in val_names)   / len(val_names)
        avg_train_losses.append(avg_tr)
        avg_val_losses.append(avg_val)

        tr_detail  = "  ".join(f"{m} tr={per_mol_train[m][-1]:.4f}"  for m in train_names)
        val_detail = "  ".join(f"{m} val={per_mol_val[m][-1]:.4f}"   for m in val_names)
        tqdm.write(
            f"Epoch {epoch:4d}/{cfg.epochs} | "
            f"Train: {avg_tr:.6f}  Val: {avg_val:.6f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s\n"
            f"  {tr_detail}\n"
            f"  {val_detail}"
        )

        # Early stopping monitors validation loss and overfit ratio against train loss
        if stopper(avg_val, avg_tr, model, epoch):
            tqdm.write(f"\nEarly stopping at epoch {epoch}. Best val: {stopper.best_loss:.6f}")
            break

    stopper.restore_best(model)
    ema.apply_to(model)   # checkpoint saves EMA weights (used for all eval)
    model.to(device)

    torch.save(
        {
            "epoch":            len(avg_train_losses),
            "model_state_dict": model.state_dict(),
            "ema_state_dict":    ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "avg_train_losses": avg_train_losses,
            "avg_val_losses":   avg_val_losses,
            "per_mol_train":    per_mol_train,
            "per_mol_val":      per_mol_val,
            "best_val_loss":    stopper.best_loss,
            "train_molecules":  train_names,
            "val_molecules":    val_names,
            "config":           vars(cfg),
        },
        cfg.checkpoint,
    )
    print(f"Checkpoint saved → {cfg.checkpoint}")

    if not cfg.no_figures:
        save_loss_figure(avg_train_losses, avg_val_losses,
                         per_mol_train, per_mol_val,
                         os.path.join("figures", "loss_train.png"),
                         train_names, val_names)

        save_loss_figure_best_only(avg_train_losses, avg_val_losses,
                                   per_mol_train, per_mol_val,
                                   os.path.join("figures", "loss_train_best.png"),
                                   train_names, val_names,
                                   stopper.best_epoch)

    return avg_train_losses, avg_val_losses


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def eval_molecule(cfg, model, mol, loader, device, z_embed):
    """
    Evaluate on a single molecule's dataloader.
    Returns aggregate metrics + per-sample thermodynamic lists for plotting.
    """
    dt        = 0.5e-15
    freq_axis = np.fft.rfftfreq(cfg.window_size, d=dt)[: cfg.num_freq]
    temp      = 300.0

    total_mse      = 0.0
    total_ent_mae  = 0.0
    total_fe_mae   = 0.0
    total_cv_mae   = 0.0
    total_ent_rel  = 0.0  # relative error: |pred - gt| / (|gt| + eps)
    total_fe_rel   = 0.0
    total_cv_rel   = 0.0
    count          = 0
    s_pred_list    = []   # per-sample predicted entropy
    s_gt_list      = []   # per-sample ground-truth entropy
    f_pred_list    = []
    f_gt_list      = []
    cv_pred_list   = []
    cv_gt_list     = []
    ps_pred_band_list = []  # per-sample per-band predicted power spectrum [K]
    ps_gt_band_list   = []  # per-sample per-band GT power spectrum [K]

    def thermo_from_vol(vol):
        mags = torch.sqrt(vol[..., :3] ** 2 + vol[..., 3:] ** 2)
        ps   = mags.sum(dim=(1, 2)).cpu().numpy()
        s  = calculate_vibrational_entropy(freq_axis, ps, temperature=temp)
        fe = calculate_free_energy(freq_axis, ps, temperature=temp)
        cv = calculate_heat_capacity(freq_axis, ps, temperature=temp)
        return s, fe, cv

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= cfg.eval_samples:
                break

            pos_g0   = batch["input_pos"].to(device)
            target_s = batch["spectral_target"].to(device)
            z        = batch["z"].to(device)
            B, N, _  = pos_g0.shape

            if cfg.encoder == "attention":
                context = model.encode_molecule(z_embed(z), pos=pos_g0)
            else:
                context = model.simple_encode(z_embed(z).mean(dim=1), pos=pos_g0)
            N_ens       = cfg.ensemble_size

            # Inject molecular geometry for EGNN denoiser
            if hasattr(model.unet, 'set_geometry'):
                model.unet.set_geometry(pos_g0)

            # Expand batch dim so all ensemble samples run in one forward pass
            # (GPU parallelism instead of N sequential loops).
            # context: [B, D] → [B*N_ens, D]
            context_exp = context.repeat_interleave(N_ens, dim=0)
            ens_shape   = (B * N_ens, cfg.num_freq * 6, N, 1)

            if cfg.ddim_steps > 0:
                pred_all = model.diffusion.ddim_sample_loop(
                    model=model.unet, shape=ens_shape, device=device,
                    ddim_steps=cfg.ddim_steps, eta=cfg.ddim_eta,
                    context=context_exp,
                )
            else:
                pred_all = model.diffusion.p_sample_loop(
                    model=model.unet, shape=ens_shape, device=device,
                    context=context_exp,
                )

            # Average over ensemble dim in Fourier space before magnitude
            pred_raw = pred_all.view(B, N_ens, cfg.num_freq * 6, N, 1).mean(dim=1)
            pred_s   = unet_to_spectral(pred_raw, B, N, cfg.num_freq)

            mse = torch.mean((pred_s - target_s) ** 2).item()
            total_mse += mse

            # Iterate all samples in the batch
            for b in range(B):
                ent_pred, fe_pred, cv_pred = thermo_from_vol(pred_s[b])
                ent_gt,   fe_gt,   cv_gt   = thermo_from_vol(target_s[b])

                total_ent_mae  += abs(ent_pred - ent_gt)
                total_fe_mae   += abs(fe_pred - fe_gt)
                total_cv_mae   += abs(cv_pred - cv_gt)
                total_ent_rel  += abs(ent_pred - ent_gt) / (abs(ent_gt) + 1e-8)
                total_fe_rel   += abs(fe_pred - fe_gt) / (abs(fe_gt) + 1e-3)
                total_cv_rel   += abs(cv_pred - cv_gt) / (abs(cv_gt) + 1e-8)
                s_pred_list.append(ent_pred)
                s_gt_list.append(ent_gt)
                f_pred_list.append(fe_pred)
                f_gt_list.append(fe_gt)
                cv_pred_list.append(cv_pred)
                cv_gt_list.append(cv_gt)

                # Per-band power spectrum for case study analysis
                mags_pred = torch.sqrt(pred_s[b, ..., :3] ** 2 + pred_s[b, ..., 3:] ** 2)
                mags_gt   = torch.sqrt(target_s[b, ..., :3] ** 2 + target_s[b, ..., 3:] ** 2)
                ps_pred_band_list.append(mags_pred.sum(dim=(1, 2)).cpu().numpy())
                ps_gt_band_list.append(mags_gt.sum(dim=(1, 2)).cpu().numpy())

                count += 1

            tqdm.write(
                f"  [{mol}] batch {i+1:3d} (B={B}) | MSE: {mse:.6f}"
            )

    return {
        "spectral_mse": total_mse      / max(count, 1),
        "entropy_mae":  total_ent_mae  / max(count, 1),
        "free_energy_mae": total_fe_mae / max(count, 1),
        "heat_cap_mae":  total_cv_mae   / max(count, 1),
        "entropy_rel":  total_ent_rel  / max(count, 1),
        "free_energy_rel": total_fe_rel / max(count, 1),
        "heat_cap_rel":  total_cv_rel   / max(count, 1),
        "s_pred":       s_pred_list,
        "s_gt":         s_gt_list,
        "f_pred":       f_pred_list,
        "f_gt":         f_gt_list,
        "cv_pred":      cv_pred_list,
        "cv_gt":        cv_gt_list,
        "ps_pred_bands": ps_pred_band_list,
        "ps_gt_bands":   ps_gt_band_list,
        "freq_axis":    freq_axis,
    }


def run_evaluation(cfg, model, eval_loaders, device, z_embed):
    """
    eval_loaders: dict  {molecule_name: DataLoader}
    Evaluates each molecule separately and prints a summary table.
    """
    model.eval()

    print(f"\n{'='*55}")
    print(f"EVALUATION on: {list(eval_loaders.keys())}")
    if cfg.ddim_steps > 0:
        print(f"Sampler: DDIM  steps={cfg.ddim_steps}  eta={cfg.ddim_eta}")
    else:
        print(f"Sampler: DDPM  steps=1000")
    if cfg.ensemble_size > 1:
        print(f"Ensemble averaging: {cfg.ensemble_size} diffusion samples per input")
    print(f"{'='*55}")

    all_results = {}
    for mol, loader in eval_loaders.items():
        print(f"\n── {mol} ──")
        metrics = eval_molecule(cfg, model, mol, loader, device, z_embed)
        all_results[mol] = metrics
        print(f"  MSE: {metrics['spectral_mse']:.8f}")

    # Summary
    avg_mse    = np.mean([v["spectral_mse"]      for v in all_results.values()])
    avg_ent    = np.mean([v["entropy_mae"]        for v in all_results.values()])
    avg_fe     = np.mean([v["free_energy_mae"]    for v in all_results.values()])
    avg_cv     = np.mean([v["heat_cap_mae"]       for v in all_results.values()])
    avg_ent_r  = np.mean([v["entropy_rel"]         for v in all_results.values()])
    avg_fe_r   = np.mean([v["free_energy_rel"]     for v in all_results.values()])
    avg_cv_r   = np.mean([v["heat_cap_rel"]        for v in all_results.values()])

    print(f"\n{'='*65}")
    print(f"OVERALL AVERAGE")
    print(f"  Spectral MSE        : {avg_mse:.8f}")
    print(f"  Entropy MAE / Rel   : {avg_ent:.4f} J/(mol·K)  ({avg_ent_r:.1%})")
    print(f"  Free Energy MAE / Rel: {avg_fe:.4f} kJ/mol  ({avg_fe_r:.1%})")
    print(f"  Heat Capacity MAE/Rel: {avg_cv:.4f} J/(mol·K)  ({avg_cv_r:.1%})")
    print(f"{'='*65}")

    all_results["_average"] = {
        "spectral_mse": avg_mse,
        "entropy_mae": avg_ent,
        "free_energy_mae": avg_fe,
        "heat_cap_mae": avg_cv,
        "entropy_rel": avg_ent_r,
        "free_energy_rel": avg_fe_r,
        "heat_cap_rel": avg_cv_r,
    }

    eval_mols = [m for m in all_results if m != "_average"]
    if not cfg.no_figures:
        save_eval_figure(all_results, os.path.join("figures", "eval_results.png"), eval_mols)

    return all_results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Spectral Volume Diffusion — MD17 multi-molecule")
    parser.add_argument("--molecules",   nargs="+", default=ALL_MOLECULES,
                        metavar="MOL",
                        help="Molecules to use (default: all 8 rMD17 molecules). "
                             "Each molecule's sliding windows are split temporally for train/val/eval.")
    parser.add_argument("--train_ratio", type=float, default=0.7,
                        help="Fraction of windows for training (default: 0.7)")
    parser.add_argument("--val_ratio",   type=float, default=0.1,
                        help="Fraction of windows for validation (default: 0.1)")
    parser.add_argument("--eval_ratio",  type=float, default=0.2,
                        help="Fraction of windows for evaluation (default: 0.2)")
    parser.add_argument("--epochs",      type=int,   default=500)
    parser.add_argument("--batch_size",  type=int,   default=512,
                        help="Batch size per molecule (RTX 4090 can handle 512+)")
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--lr_min",      type=float, default=None,
                        help="Minimum LR for CosineAnnealingLR (default: lr * 0.01)")
    parser.add_argument("--patience",    type=int,   default=15)
    parser.add_argument("--overfit_ratio",type=float,default=1.5,
                        help="Stop early if val_loss / train_loss > this ratio")
    parser.add_argument("--warmup_epochs",type=int,default=20,
                        help="Skip overfitting check during first N epochs")
    parser.add_argument("--num_freq",    type=int,   default=16)
    parser.add_argument("--window_size", type=int,   default=512)
    parser.add_argument("--hidden_dim",  type=int,   default=256,
                        help="UNet hidden dim (larger = more GPU utilisation)")
    parser.add_argument("--num_workers", type=int,   default=4,
                        help="DataLoader worker processes for parallel CPU data loading")
    parser.add_argument("--eval_samples",type=int,   default=20,
                        help="Number of batches to evaluate per molecule")
    parser.add_argument("--ensemble_size",type=int,  default=1,
                        help="Number of diffusion samples to average in Fourier space before computing entropy (reduces noise bias)")
    parser.add_argument("--ddim_steps",  type=int,   default=0,
                        help="DDIM steps for eval (0 = full 1000-step DDPM; 50 recommended for speed)")
    parser.add_argument("--ddim_eta",    type=float, default=0.0,
                        help="DDIM stochasticity: 0=deterministic, 1=DDPM-equivalent. Use >0 with ensemble_size>1")
    parser.add_argument("--checkpoint",  type=str,   default="checkpoints/multi.pt",
                        help="Checkpoint path (default: auto-generated as checkpoints/<run_name>.pt)")
    parser.add_argument("--encoder",     type=str,   default="attention",
                        choices=["simple", "attention"],
                        help="Molecular encoder: 'simple' (4 geo scalars + MLP) or "
                             "'attention' (per-atom self-attention, default)")
    parser.add_argument("--denoiser",    type=str,   default="unet",
                        choices=["unet", "egnn"],
                        help="Denoiser network: 'unet' (2D UNet, default) or "
                             "'egnn' (E(3)-invariant graph neural network)")
    parser.add_argument("--egnn_m_dim",  type=int,   default=64,
                        help="EGNN message hidden dimension (default: 64)")
    parser.add_argument("--egnn_layers", type=int,   default=4,
                        help="EGNN number of message passing layers (default: 4)")
    parser.add_argument("--eval_only",   action="store_true",
                        help="Skip training and train/val data loading; load checkpoint and evaluate only")
    parser.add_argument("--seed",        type=int,   default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--no_entropy_weight", action="store_true",
                        help="Disable entropy-derived frequency weighting in loss")
    parser.add_argument("--entropy_weight_floor", type=float, default=0.01,
                        help="Floor for entropy frequency weights (default: 0.01, "
                             "100:1 dynamic range). Lower = more aggressive weighting.")
    parser.add_argument("--no_ps_loss", action="store_true",
                        help="Disable power spectrum auxiliary loss")
    parser.add_argument("--ps_loss_weight", type=float, default=0.1,
                        help="Weight for power spectrum auxiliary loss (default: 0.1)")
    parser.add_argument("--no_per_band_zscore", action="store_true",
                        help="Use global z-score instead of per-band z-score normalization")
    parser.add_argument("--no_zscore", action="store_true",
                        help="Skip z-score normalization entirely (use raw FAN-normalized data)")
    parser.add_argument("--gpu",         type=int,   default=0,
                        help="CUDA device index (default: 0)")
    parser.add_argument("--run_name",   type=str,   default=None,
                        help="Unique run name (default: auto-generated from molecules+timestamp). "
                             "Used for checkpoint and eval filenames to avoid conflicts.")
    parser.add_argument("--train_gt_diversity", action="store_true",
                        help="Compute training-set GT power spectrum diversity (requires --case_study)")
    parser.add_argument("--case_study", action="store_true",
                        help="After evaluation, generate case study diagnostic figures "
                             "(per-band error breakdown, best/worst samples, bias analysis)")
    parser.add_argument("--no_figures", action="store_true",
                        help="Skip saving all figures (loss, eval, case study)")
    cfg = parser.parse_args()

    # --case_study implies --no_figures by default
    if cfg.case_study and not cfg.no_figures:
        cfg.no_figures = True

    set_seed(cfg.seed)
    print(f"Random seed     : {cfg.seed}")

    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device          : cuda:{cfg.gpu}" if device.type == "cuda" else f"Device          : {device}")
    print(f"Molecules       : {cfg.molecules}")
    print(f"Temporal split  : train={cfg.train_ratio} / val={cfg.val_ratio} / eval={cfg.eval_ratio}")

    # ── Auto-generate run name if not provided ────────────────────────────────
    if cfg.run_name is None:
        mol_tag = "_".join(cfg.molecules) if len(cfg.molecules) <= 3 else f"{len(cfg.molecules)}mol"
        ts = time.strftime("%Y%m%d_%H%M%S")
        cfg.run_name = f"{mol_tag}_{ts}"
    if cfg.checkpoint == "checkpoints/multi.pt":
        cfg.checkpoint = f"checkpoints/{cfg.run_name}.pt"

    # ── Build dataloaders ─────────────────────────────────────────────────────
    train_loaders = {}
    val_loaders   = {}
    eval_loaders  = {}

    if cfg.eval_only:
        print("\n[eval_only] Loading eval splits only...")
        for mol in cfg.molecules:
            tr, _, ev = prepare_temporal_split_dataloaders(
                molecule=mol, batch_size=cfg.batch_size,
                window_size=cfg.window_size, num_freqs=cfg.num_freq,
                train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio,
                eval_ratio=cfg.eval_ratio,
                num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"),
            )
            eval_loaders[mol] = ev
            if cfg.case_study and cfg.train_gt_diversity:
                train_loaders[mol] = tr
    else:
        print(f"\nLoading molecules (temporal split: {cfg.train_ratio}/{cfg.val_ratio}/{cfg.eval_ratio})...")
        for mol in cfg.molecules:
            tr, va, ev = prepare_temporal_split_dataloaders(
                molecule=mol, batch_size=cfg.batch_size,
                window_size=cfg.window_size, num_freqs=cfg.num_freq,
                train_ratio=cfg.train_ratio, val_ratio=cfg.val_ratio,
                eval_ratio=cfg.eval_ratio,
                num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"),
            )
            train_loaders[mol] = tr
            val_loaders[mol]   = va
            eval_loaders[mol]  = ev

    # ── Model ─────────────────────────────────────────────────────────────────
    atom_feature_dim = 16
    z_embed = nn.Embedding(100, atom_feature_dim).to(device)

    # num_atoms is metadata only — model handles variable N dynamically
    model = VibrationDiffusionModel(
        num_atoms=0,
        num_freq=cfg.num_freq,
        atom_feature_dim=atom_feature_dim,
        pocket_feature_dim=atom_feature_dim,
        hidden_dim=cfg.hidden_dim,
        denoiser_type=cfg.denoiser,
        egnn_m_dim=cfg.egnn_m_dim,
        egnn_layers=cfg.egnn_layers,
    ).to(device)

    try:
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\nModel params : {total_params:,}")
    except ValueError:
        print("\nModel params : (lazy modules — initialized on first forward pass)")

    # ── Train ─────────────────────────────────────────────────────────────────
    if cfg.eval_only:
        if not os.path.exists(cfg.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint}")
        ckpt = torch.load(cfg.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        # Apply EMA weights if available (newer checkpoints include them)
        if "ema_state_dict" in ckpt:
            ema = EMA(model)
            ema.load_state_dict(ckpt["ema_state_dict"])
            ema.apply_to(model)
        print(f"Loaded checkpoint: {cfg.checkpoint}  (epoch {ckpt['epoch']})")
    else:
        run_training(cfg, model, train_loaders, val_loaders, device, z_embed)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    results = run_evaluation(cfg, model, eval_loaders, device, z_embed)

    eval_path = cfg.checkpoint.replace(".pt", "_eval.pt")
    torch.save(results, eval_path)
    print(f"Eval results saved → {eval_path}")

    # ── Case Study ─────────────────────────────────────────────────────────────
    if cfg.case_study:
        eval_mols = [m for m in results if m != "_average"]

        # Compute training-set GT diversity (only when --train_gt_diversity enabled)
        train_gt_r_by_mol = None
        if cfg.train_gt_diversity and train_loaders:
            print("\n[case_study] Computing training-set GT power spectrum diversity...")
            train_gt_r_by_mol = {}
            for mol in eval_mols:
                if mol not in train_loaders:
                    continue
                loader = train_loaders[mol]
                ps_all = []
                for batch in loader:
                    vol = batch["spectral_target"]  # [B, K, N, 6]
                    mags = torch.sqrt(vol[..., :3] ** 2 + vol[..., 3:] ** 2)
                    ps = mags.sum(dim=(1, 2)).cpu().numpy()  # [B, K]
                    ps_all.append(ps)
                ps_all = np.concatenate(ps_all, axis=0)  # [N_total, K]

                # Normalize each sample to [0,1]
                ps_norm = np.array([(ps - ps.min()) / (ps.max() - ps.min() + 1e-10)
                                    for ps in ps_all])  # [N_total, K]

                # Compute mean normalized power spectrum across all training windows
                mean_ps = ps_norm.mean(axis=0)  # [K]

                # Pearson r between each sample and the mean
                train_gt_r_by_mol[mol] = [pearsonr(ps_norm[i], mean_ps)[0]
                                           for i in range(len(ps_norm))]
            n_total = sum(len(v) for v in train_gt_r_by_mol.values())
            print(f"  Done: {n_total} training windows analyzed")

            # Plot S_gt histogram for training set
            dt = 0.5e-15
            temp = 300.0
            fig, axes = plt.subplots(1, len(train_gt_r_by_mol), figsize=(6 * len(train_gt_r_by_mol), 4.5),
                                     squeeze=False)
            for col, mol in enumerate(train_gt_r_by_mol.keys()):
                loader = train_loaders[mol]
                s_gt_all = []
                for batch in loader:
                    vol = batch["spectral_target"]
                    mags = torch.sqrt(vol[..., :3] ** 2 + vol[..., 3:] ** 2)
                    ps = mags.sum(dim=(1, 2)).cpu().numpy()
                    freq_axis = np.fft.rfftfreq(cfg.window_size, d=dt)[: cfg.num_freq]
                    for i in range(ps.shape[0]):
                        s_gt_all.append(calculate_vibrational_entropy(freq_axis, ps[i], temperature=temp))

                s_gt_arr = np.array(s_gt_all)
                ax = axes[0][col]
                ax.hist(s_gt_arr, bins=50, color="steelblue", edgecolor="black", alpha=0.8)
                ax.axvline(s_gt_arr.mean(), color="red", linestyle="--", linewidth=1.5,
                           label=f"mean={s_gt_arr.mean():.2f}")
                ax.set_xlabel("S_vib (J/(mol·K))")
                ax.set_ylabel("Count")
                ax.set_title(f"{mol} — Training GT Entropy\n(n={len(s_gt_arr)}, "
                             f"range=[{s_gt_arr.min():.2f}, {s_gt_arr.max():.2f}])")
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                print(f"  {mol} S_gt: mean={s_gt_arr.mean():.2f}, std={s_gt_arr.std():.2f}, "
                      f"min={s_gt_arr.min():.2f}, max={s_gt_arr.max():.2f}")

            plt.tight_layout()
            if not cfg.no_figures:
                os.makedirs("figures", exist_ok=True)
                path = "figures/train_gt_entropy_histogram.png"
                plt.savefig(path, dpi=150, bbox_inches="tight")
                print(f"  Training GT entropy histogram saved → {path}")
            plt.close(fig)

        save_case_study_figure(results, eval_mols, "figures",
                               no_figures=cfg.no_figures)


if __name__ == "__main__":
    main()
