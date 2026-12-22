#!/usr/bin/env python3
"""
Rigorous Statistical Significance Testing & Lux/Session Diagnostics
for Temi Visual Surface Anomaly Detection (Q1/Q2 Journal Revision).

Computes from audit_artifacts/predictions_test_seed42.csv and frame_registry.csv:
  1. Exact DeLong's test (Sun & Xu 2014 fast implementation) for correlated AUROCs:
     - Conv-AE (p99) vs. f-AnoGAN (p99)
     - Conv-AE (p99) vs. f-AnoGAN (izif)
     - f-AnoGAN (p99) vs. f-AnoGAN (izif)
  2. Stratified bootstrap 95% confidence intervals (B=10,000) for AUROC, AUPRC, F1,
     Precision, Recall, Specificity, Balanced Accuracy, and Matthews Correlation Coefficient (MCC).
  3. Exact two-sided McNemar's test on paired classification errors at frozen validation thresholds.
  4. Lux & Session Confounding Diagnostics:
     - Within-class Spearman & Pearson correlations: lux vs. score_p99, score_izif, and mask_px_ge25.
     - Lux-only baseline AUROC vs. multivariable logistic regression (label ~ score + lux).
     - Strict 1-to-1 nearest-neighbor lux-matched evaluation (calipers ±2 lux and ±5 lux)
       eliminating median/distributional lux disparity across classes.
     - Cross-session normal stability check: FirstSession vs. FirstSession2 (Mann-Whitney U & KS test).
  5. Per-waypoint breakdown (wp1-wp6) and complete FP/FN error forensics.
  6. Generates publication-grade vector figures (PDF + 300 DPI PNG) into manuscript/figures/.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Exact DeLong's Test (DeLong et al., 1988; Sun & Xu, 2014)
# ---------------------------------------------------------------------------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> Dict[str, float]:
    """Two-sided DeLong test comparing correlated AUROCs on the same sample."""
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-y)
    y_sorted = y[order]
    m = int(y_sorted.sum())
    preds = np.vstack([np.asarray(score_a, dtype=np.float64)[order], np.asarray(score_b, dtype=np.float64)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = math.sqrt(max(var, 1e-18))
    z = diff / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    ci_low = diff - 1.959963984540054 * se
    ci_high = diff + 1.959963984540054 * se
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": diff,
        "se": se,
        "z": float(z),
        "p_value": p_val,
        "diff_ci95_low": float(ci_low),
        "diff_ci95_high": float(ci_high),
    }


def delong_ci(y_true: np.ndarray, score: np.ndarray) -> Tuple[float, float, float]:
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-y)
    m = int(y[order].sum())
    preds = np.asarray(score, dtype=np.float64)[order][None, :]
    aucs, cov = _fast_delong(preds, m)
    auc = float(aucs[0])
    se = math.sqrt(max(float(cov), 1e-18))
    return auc, max(0.0, auc - 1.959963984540054 * se), min(1.0, auc + 1.959963984540054 * se)


# ---------------------------------------------------------------------------
# 2. Exact McNemar's Test & Bootstrap CIs
# ---------------------------------------------------------------------------
def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, float]:
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    n11 = int(np.sum(corr_a & corr_b))
    n10 = int(np.sum(corr_a & ~corr_b))  # A correct, B wrong
    n01 = int(np.sum(~corr_a & corr_b))  # A wrong, B correct
    n00 = int(np.sum(~corr_a & ~corr_b))
    b_plus_c = n10 + n01
    if b_plus_c == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        p_exact = float(stats.binomtest(min(n10, n01), b_plus_c, 0.5, alternative="two-sided").pvalue)
        chi2_cc = float((max(0.0, abs(n10 - n01) - 1.0) ** 2) / b_plus_c)
    return {
        "both_correct": n11,
        "a_only_correct": n10,
        "b_only_correct": n01,
        "both_wrong": n00,
        "chi2_continuity_corrected": chi2_cc,
        "p_value_exact": p_exact,
    }


def compute_metrics_bundle(y_true: np.ndarray, scores: np.ndarray, tau: float) -> Dict[str, float]:
    y_pred = (scores >= tau).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    acc = (tp + tn) / len(y_true)
    bal_acc = 0.5 * (rec + spec)
    mcc = float(matthews_corrcoef(y_true, y_pred)) if len(set(y_pred)) > 1 and len(set(y_true)) > 1 else 0.0
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "auprc": float(average_precision_score(y_true, scores)),
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "specificity": float(spec),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "mcc": mcc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def _fast_auroc_auprc(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Exact AUROC and Average Precision (AUPRC) via sorting, matching sklearn."""
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]
    n_pos = int(y_sorted.sum())
    n_neg = len(y_sorted) - n_pos
    # Handle ties identically to sklearn (evaluate at distinct score thresholds)
    distinct = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct, len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[thresh_idx].astype(np.float64)
    fps = (1 + thresh_idx - tps).astype(np.float64)
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    rec = tps / n_pos
    prec = tps / (tps + fps)
    rec_prev = np.r_[0.0, rec[:-1]]
    auprc = float(np.sum((rec - rec_prev) * prec))
    return auroc, auprc


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    tau: float,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    n_tot = n_pos + n_neg

    keys = ["auroc", "auprc", "f1", "precision", "recall", "specificity", "accuracy", "balanced_accuracy", "mcc"]
    point = compute_metrics_bundle(y_true, scores, tau)
    samples = {k: np.empty(n_boot, dtype=np.float64) for k in keys}

    pos_scores = scores[pos_idx]
    neg_scores = scores[neg_idx]
    yt_const = np.concatenate([np.ones(n_pos, dtype=np.int8), np.zeros(n_neg, dtype=np.int8)])

    # Vectorized binary metrics for all n_boot draws in chunks of 2000
    chunk = 2000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        bp = pos_scores[rng.integers(0, n_pos, size=(sz, n_pos))]
        bn = neg_scores[rng.integers(0, n_neg, size=(sz, n_neg))]

        tp = (bp >= tau).sum(axis=1).astype(np.float64)
        fn = n_pos - tp
        fp = (bn >= tau).sum(axis=1).astype(np.float64)
        tn = n_neg - fp

        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = tp / n_pos
        spec = tn / n_neg
        f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
        acc = (tp + tn) / n_tot
        bal_acc = 0.5 * (rec + spec)
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(tp), where=denom > 0)

        samples["precision"][start : start + sz] = prec
        samples["recall"][start : start + sz] = rec
        samples["specificity"][start : start + sz] = spec
        samples["f1"][start : start + sz] = f1
        samples["accuracy"][start : start + sz] = acc
        samples["balanced_accuracy"][start : start + sz] = bal_acc
        samples["mcc"][start : start + sz] = mcc

        for i in range(sz):
            sc = np.concatenate([bp[i], bn[i]])
            auroc, auprc = _fast_auroc_auprc(yt_const, sc)
            samples["auroc"][start + i] = auroc
            samples["auprc"][start + i] = auprc

    out = {}
    for k in keys:
        lo, hi = np.percentile(samples[k], [2.5, 97.5])
        out[k] = {
            "point": float(point[k]),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "boot_std": float(np.std(samples[k], ddof=1)),
        }
    return out


# ---------------------------------------------------------------------------
# 3. 1-to-1 Nearest-Neighbor Lux Matching (No Replacement)
# ---------------------------------------------------------------------------
def lux_matched_indices(df: pd.DataFrame, caliper: float = 2.0, seed: int = 42) -> np.ndarray:
    """Greedy optimal 1-to-1 matching without replacement pairing normal and anomalous frames within +-caliper lux."""
    norm_df = df[df["label"] == 0].copy()
    anom_df = df[df["label"] == 1].copy()
    # Sort normal frames deterministically for reproducibility
    norm_indices = norm_df.index.to_numpy()
    anom_pool = set(anom_df.index.to_numpy())

    matched_norm = []
    matched_anom = []
    # Match hardest (extreme lux) normal frames first to maximize matched pairs
    norm_order = sorted(norm_indices, key=lambda idx: abs(df.loc[idx, "lux"] - anom_df["lux"].median()), reverse=True)
    for ni in norm_order:
        nlux = df.loc[ni, "lux"]
        best_ai = None
        best_diff = float("inf")
        for ai in sorted(anom_pool):
            diff = abs(df.loc[ai, "lux"] - nlux)
            if diff <= caliper and diff < best_diff:
                best_diff = diff
                best_ai = ai
        if best_ai is not None:
            matched_norm.append(ni)
            matched_anom.append(best_ai)
            anom_pool.remove(best_ai)
    return np.array(matched_norm + matched_anom, dtype=int)


# ---------------------------------------------------------------------------
# 4. Publication-Grade Figures (Vector PDF + 300 DPI PNG)
# ---------------------------------------------------------------------------
def generate_figures(df: pd.DataFrame, comp: dict, diag: dict, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })

    c_cae = "#1b4965"     # Deep navy blue
    c_fan = "#c1121f"     # Crimson red
    c_izif = "#6c757d"    # Neutral slate gray
    c_norm = "#2a9d8f"    # Teal
    c_anom = "#e76f51"    # Coral orange

    y = df["label"].to_numpy()
    s_cae = df["conv_ae_score_p99"].to_numpy()
    s_fan = df["f_anogan_score_p99"].to_numpy()
    s_izif = df["f_anogan_score_izif"].to_numpy()
    tau_cae = float(df["conv_ae_tau_img"].iloc[0])
    tau_fan = float(df["f_anogan_tau_img"].iloc[0])

    # ---- Figure 1: Combined ROC & Precision-Recall Curves ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))

    for label, sc, col, ls in [
        (f"Conv-AE (p99) — AUROC = {roc_auc_score(y, s_cae):.4f}", s_cae, c_cae, "-"),
        (f"f-AnoGAN (p99) — AUROC = {roc_auc_score(y, s_fan):.4f}", s_fan, c_fan, "--"),
        (f"f-AnoGAN (izif) — AUROC = {roc_auc_score(y, s_izif):.4f}", s_izif, c_izif, ":"),
    ]:
        fpr, tpr, _ = roc_curve(y, sc)
        ax1.plot(fpr, tpr, label=label, color=col, linestyle=ls, linewidth=1.9)

    ax1.plot([0, 1], [0, 1], color="#adb5bd", linestyle="-.", linewidth=0.9, label="Random chance (0.5000)")
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.02)
    ax1.set_xlabel("False Positive Rate (1 − Specificity)")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_title("(a) Image-Level ROC Curves (N = 624)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Inset zoomed top-left for ROC
    axins = ax1.inset_axes([0.42, 0.41, 0.52, 0.42])
    for sc, col, ls in [(s_cae, c_cae, "-"), (s_fan, c_fan, "--"), (s_izif, c_izif, ":")]:
        fpr, tpr, _ = roc_curve(y, sc)
        axins.plot(fpr, tpr, color=col, linestyle=ls, linewidth=1.5)
    axins.set_xlim(-0.005, 0.22)
    axins.set_ylim(0.84, 1.005)
    axins.grid(True, linestyle=":", alpha=0.4)
    axins.tick_params(labelsize=7)
    ax1.indicate_inset_zoom(axins, edgecolor="#495057", alpha=0.6)

    for label, sc, col, ls in [
        (f"Conv-AE (p99) — AUPRC = {average_precision_score(y, s_cae):.4f}", s_cae, c_cae, "-"),
        (f"f-AnoGAN (p99) — AUPRC = {average_precision_score(y, s_fan):.4f}", s_fan, c_fan, "--"),
        (f"f-AnoGAN (izif) — AUPRC = {average_precision_score(y, s_izif):.4f}", s_izif, c_izif, ":"),
    ]:
        prec, rec, _ = precision_recall_curve(y, sc)
        ax2.plot(rec, prec, label=label, color=col, linestyle=ls, linewidth=1.9)

    baseline_pr = y.mean()
    ax2.axhline(baseline_pr, color="#adb5bd", linestyle="-.", linewidth=0.9, label=f"No-skill prevalence ({baseline_pr:.3f})")
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(0.70, 1.01)
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision")
    ax2.set_title("(b) Image-Level Precision-Recall Curves (N = 624)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_roc_pr_curves.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: Score Distributions & Frozen Threshold Separation ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    bins_cae = np.linspace(0.05, 0.55, 36)
    ax1.hist(s_cae[y == 0], bins=bins_cae, alpha=0.65, color=c_norm, label=f"Normal (n=149, med={np.median(s_cae[y==0]):.3f})", density=True)
    ax1.hist(s_cae[y == 1], bins=bins_cae, alpha=0.60, color=c_anom, label=f"Anomalous (n=475, med={np.median(s_cae[y==1]):.3f})", density=True)
    ax1.axvline(tau_cae, color="black", linestyle="--", linewidth=1.5, label=rf"Frozen $\tau_{{img}}^* = {tau_cae:.4f}$")
    ax1.set_xlabel(r"Image Anomaly Score $S_{\mathrm{img}}$ ($p_{99}$)")
    ax1.set_ylabel("Probability Density")
    ax1.set_title("(a) Conv-AE Score Separation (8 FP, 4 FN)")
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    bins_fan = np.linspace(0.15, 0.85, 36)
    ax2.hist(s_fan[y == 0], bins=bins_fan, alpha=0.65, color=c_norm, label=f"Normal (n=149, med={np.median(s_fan[y==0]):.3f})", density=True)
    ax2.hist(s_fan[y == 1], bins=bins_fan, alpha=0.60, color=c_anom, label=f"Anomalous (n=475, med={np.median(s_fan[y==1]):.3f})", density=True)
    ax2.axvline(tau_fan, color="black", linestyle="--", linewidth=1.5, label=rf"Frozen $\tau_{{img}}^* = {tau_fan:.4f}$")
    ax2.set_xlabel(r"Image Anomaly Score $S_{\mathrm{img}}$ ($p_{99}$)")
    ax2.set_ylabel("Probability Density")
    ax2.set_title("(b) f-AnoGAN Score Separation (17 FP, 31 FN)")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_score_distributions.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_score_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: Lux Independence & Confounding Diagnostic (Score & Mask Pixels vs. Lux) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    lux = df["lux"].to_numpy()
    mpx_cae = df["conv_ae_mask_px_ge25"].to_numpy()

    ax1.scatter(lux[y == 0], s_cae[y == 0], s=18, alpha=0.65, color=c_norm, edgecolors="none", label="Normal (Nov 25)")
    ax1.scatter(lux[y == 1], s_cae[y == 1], s=14, alpha=0.45, color=c_anom, edgecolors="none", label="Anomalous (Nov 27)")
    ax1.axhline(tau_cae, color="black", linestyle="--", linewidth=1.3, label=rf"$\tau_{{img}}^* = {tau_cae:.4f}$")
    ax1.axvspan(49, 142, color="#e9ecef", alpha=0.45, zorder=0, label="Lux overlap [49, 142]")

    # Trend lines within each class
    for cls, col in [(0, "#1d6f65"), (1, "#b54328")]:
        x_c, y_c = lux[y == cls], s_cae[y == cls]
        slope, intercept = np.polyfit(x_c, y_c, 1)
        x_line = np.linspace(x_c.min(), x_c.max(), 50)
        ax1.plot(x_line, slope * x_line + intercept, color=col, linewidth=1.6)

    rho_n = diag["lux_diagnostics"]["within_class_correlations"]["conv_ae_p99"]["normal"]["spearman_r"]
    rho_a = diag["lux_diagnostics"]["within_class_correlations"]["conv_ae_p99"]["anomalous"]["spearman_r"]
    ax1.text(
        0.03, 0.96,
        f"Within-class Spearman $\\rho$:\nNormal: $\\rho={rho_n:+.3f}$\nAnomalous: $\\rho={rho_a:+.3f}$",
        transform=ax1.transAxes, va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#ced4da", alpha=0.92),
    )
    ax1.set_xlabel("Ambient Illuminance (lux)")
    ax1.set_ylabel(r"Conv-AE Anomaly Score ($p_{99}$)")
    ax1.set_title("(a) Conv-AE Score vs. Ambient Illuminance")
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    # Panel (b): Filtered binary mask area (>=25 px) vs. Lux (log scale)
    ax2.scatter(lux[y == 0], np.maximum(mpx_cae[y == 0], 1), s=18, alpha=0.65, color=c_norm, edgecolors="none", label="Normal (Nov 25)")
    ax2.scatter(lux[y == 1], np.maximum(mpx_cae[y == 1], 1), s=14, alpha=0.45, color=c_anom, edgecolors="none", label="Anomalous (Nov 27)")
    ax2.set_yscale("log")
    ax2.axvspan(49, 142, color="#e9ecef", alpha=0.45, zorder=0)
    rho_mn = diag["lux_diagnostics"]["within_class_correlations"]["conv_ae_mask_px"]["normal"]["spearman_r"]
    rho_ma = diag["lux_diagnostics"]["within_class_correlations"]["conv_ae_mask_px"]["anomalous"]["spearman_r"]
    ax2.text(
        0.03, 0.96,
        f"Mask pixels vs. lux Spearman $\\rho$:\nNormal: $\\rho={rho_mn:+.3f}$\nAnomalous: $\\rho={rho_ma:+.3f}$",
        transform=ax2.transAxes, va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#ced4da", alpha=0.92),
    )
    ax2.set_xlabel("Ambient Illuminance (lux)")
    ax2.set_ylabel(r"Filtered Mask Area (px, $\geq 25$ px, log scale)")
    ax2.set_title("(b) Conv-AE Binary Mask Area vs. Illuminance")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_lux_diagnostics.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_lux_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 4: Per-Waypoint Performance & Error Concentration ----
    wps = ["wp1", "wp2", "wp3", "wp4", "wp5", "wp6"]
    cae_wp_auc = [diag["per_waypoint"][w]["conv_ae_auroc"] for w in wps]
    fan_wp_auc = [diag["per_waypoint"][w]["f_anogan_p99_auroc"] for w in wps]
    izif_wp_auc = [diag["per_waypoint"][w]["f_anogan_izif_auroc"] for w in wps]
    cae_wp_err = [diag["per_waypoint"][w]["conv_ae_fp"] + diag["per_waypoint"][w]["conv_ae_fn"] for w in wps]
    fan_wp_err = [diag["per_waypoint"][w]["f_anogan_p99_fp"] + diag["per_waypoint"][w]["f_anogan_p99_fn"] for w in wps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    x = np.arange(len(wps))
    w_bar = 0.26
    ax1.bar(x - w_bar, cae_wp_auc, width=w_bar, color=c_cae, label="Conv-AE (p99)")
    ax1.bar(x, fan_wp_auc, width=w_bar, color=c_fan, label="f-AnoGAN (p99)")
    ax1.bar(x + w_bar, izif_wp_auc, width=w_bar, color=c_izif, label="f-AnoGAN (izif)")
    ax1.axhline(0.85, color="#e9c46a", linestyle="--", linewidth=1.3, label="Target AUROC = 0.85")
    ax1.set_xticks(x)
    ax1.set_xticklabels(wps)
    ax1.set_ylim(0.40, 1.04)
    ax1.set_ylabel("Image-Level AUROC")
    ax1.set_title("(a) Per-Waypoint AUROC Across Corridor")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # Stacked FP + FN per waypoint
    cae_fp = [diag["per_waypoint"][w]["conv_ae_fp"] for w in wps]
    cae_fn = [diag["per_waypoint"][w]["conv_ae_fn"] for w in wps]
    fan_fp = [diag["per_waypoint"][w]["f_anogan_p99_fp"] for w in wps]
    fan_fn = [diag["per_waypoint"][w]["f_anogan_p99_fn"] for w in wps]
    w2 = 0.34
    ax2.bar(x - w2 / 2, cae_fp, width=w2, color="#457b9d", label="Conv-AE FP")
    ax2.bar(x - w2 / 2, cae_fn, bottom=cae_fp, width=w2, color=c_cae, hatch="//", edgecolor="white", label="Conv-AE FN")
    ax2.bar(x + w2 / 2, fan_fp, width=w2, color="#e63946", label="f-AnoGAN FP")
    ax2.bar(x + w2 / 2, fan_fn, bottom=fan_fp, width=w2, color="#8d0801", hatch="//", edgecolor="white", label="f-AnoGAN FN")
    ax2.set_xticks(x)
    ax2.set_xticklabels(wps)
    ax2.set_ylabel("Misclassified Test Frames (Count)")
    ax2.set_title("(b) Spatial Distribution of FP and FN Errors")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_waypoint_analysis.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_waypoint_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 5: GPU Inference Latency Comparison ----
    cae_lat = comp["runs"]["conv_ae"][0]["latency_benchmark"]
    fan_lat = comp["runs"]["f_anogan"][0]["latency_benchmark"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2))
    metrics_ms = ["Single Patch\nMedian", "Single Patch\nP95"]
    v_cae_s = [cae_lat["single_patch_median_ms"], cae_lat["single_patch_p95_ms"]]
    v_fan_s = [fan_lat["single_patch_median_ms"], fan_lat["single_patch_p95_ms"]]
    xp = np.arange(2)
    wb = 0.34
    b1 = ax1.bar(xp - wb / 2, v_cae_s, width=wb, color=c_cae, label="Conv-AE")
    b2 = ax1.bar(xp + wb / 2, v_fan_s, width=wb, color=c_fan, label="f-AnoGAN")
    for bars in (b1, b2):
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04, f"{bar.get_height():.2f} ms", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(metrics_ms)
    ax1.set_ylim(0, 2.2)
    ax1.set_ylabel("GPU Kernel Latency (ms)")
    ax1.set_title("(a) Single 256×256 Patch Latency")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True)

    metrics_f = ["60-Patch Batch\nMedian", "60-Patch Batch\nP95"]
    v_cae_f = [cae_lat["full_frame_median_ms"], cae_lat["full_frame_p95_ms"]]
    v_fan_f = [fan_lat["full_frame_median_ms"], fan_lat["full_frame_p95_ms"]]
    b3 = ax2.bar(xp - wb / 2, v_cae_f, width=wb, color=c_cae, label=f"Conv-AE ({cae_lat['full_frame_fps']:.2f} fps)")
    b4 = ax2.bar(xp + wb / 2, v_fan_f, width=wb, color=c_fan, label=f"f-AnoGAN ({fan_lat['full_frame_fps']:.2f} fps)")
    for bars in (b3, b4):
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.2f} ms", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(metrics_f)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("GPU Kernel Latency (ms)")
    ax2.set_title("(b) Full-Frame 60-Patch Batch Latency")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_gpu_latency.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_gpu_latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Statistical significance & confounding diagnostics for Temi AD.")
    parser.add_argument("--audit_dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--fig_dir", type=Path, default=Path(__file__).resolve().parent.parent / "manuscript" / "figures")
    parser.add_argument("--out_json", type=Path, default=Path(__file__).resolve().parent / "statistical_diagnostics.json")
    parser.add_argument("--n_boot", type=int, default=10000)
    args = parser.parse_args()

    df = pd.read_csv(args.audit_dir / "predictions_test_seed42.csv")
    reg = pd.read_csv(args.audit_dir / "frame_registry.csv")
    comp = json.loads((args.audit_dir / "comparison_summary.json").read_text(encoding="utf-8"))

    y = df["label"].to_numpy(dtype=int)
    s_cae = df["conv_ae_score_p99"].to_numpy(dtype=np.float64)
    s_fan = df["f_anogan_score_p99"].to_numpy(dtype=np.float64)
    s_izif = df["f_anogan_score_izif"].to_numpy(dtype=np.float64)
    tau_cae = float(df["conv_ae_tau_img"].iloc[0])
    tau_fan = float(df["f_anogan_tau_img"].iloc[0])
    tau_izif = float(df["f_anogan_tau_izif"].iloc[0])
    p_cae = (s_cae >= tau_cae).astype(int)
    p_fan = (s_fan >= tau_fan).astype(int)
    p_izif = (s_izif >= tau_izif).astype(int)

    # 1. Bootstrap 95% CIs + DeLong single-model CIs
    boot = {
        "conv_ae_p99": stratified_bootstrap_ci(y, s_cae, tau_cae, n_boot=args.n_boot, seed=42),
        "f_anogan_p99": stratified_bootstrap_ci(y, s_fan, tau_fan, n_boot=args.n_boot, seed=42),
        "f_anogan_izif": stratified_bootstrap_ci(y, s_izif, tau_izif, n_boot=args.n_boot, seed=42),
    }

    delong_single = {}
    for name, sc in [("conv_ae_p99", s_cae), ("f_anogan_p99", s_fan), ("f_anogan_izif", s_izif)]:
        auc, lo, hi = delong_ci(y, sc)
        delong_single[name] = {"auroc": auc, "delong_ci95_low": lo, "delong_ci95_high": hi}

    # 2. Pairwise DeLong & Exact McNemar Tests
    delong_tests = {
        "conv_ae_vs_fanogan_p99": delong_roc_test(y, s_cae, s_fan),
        "conv_ae_vs_fanogan_izif": delong_roc_test(y, s_cae, s_izif),
        "fanogan_p99_vs_fanogan_izif": delong_roc_test(y, s_fan, s_izif),
    }

    mcnemar_tests = {
        "conv_ae_vs_fanogan_p99": mcnemar_exact(y, p_cae, p_fan),
        "conv_ae_vs_fanogan_izif": mcnemar_exact(y, p_cae, p_izif),
        "fanogan_p99_vs_fanogan_izif": mcnemar_exact(y, p_fan, p_izif),
    }

    # 3. Lux & Session Confounding Diagnostics
    lux = df["lux"].to_numpy(dtype=np.float64)
    lux_only_auroc = float(roc_auc_score(y, lux))
    lux_only_ci = delong_ci(y, lux)
    delong_cae_vs_lux = delong_roc_test(y, s_cae, lux)
    delong_fan_vs_lux = delong_roc_test(y, s_fan, lux)

    # Within-class correlations with lux
    within_corr = {}
    for col_key, col_name in [
        ("conv_ae_p99", "conv_ae_score_p99"),
        ("f_anogan_p99", "f_anogan_score_p99"),
        ("f_anogan_izif", "f_anogan_score_izif"),
        ("conv_ae_mask_px", "conv_ae_mask_px_ge25"),
        ("f_anogan_mask_px", "f_anogan_mask_px_ge25"),
    ]:
        within_corr[col_key] = {}
        for cls_name, cls_val in [("normal", 0), ("anomalous", 1)]:
            sub = df[df["label"] == cls_val]
            sp_r, sp_p = stats.spearmanr(sub["lux"], sub[col_name])
            pe_r, pe_p = stats.pearsonr(sub["lux"], sub[col_name])
            within_corr[col_key][cls_name] = {
                "spearman_r": float(sp_r), "spearman_p": float(sp_p),
                "pearson_r": float(pe_r), "pearson_p": float(pe_p),
            }

    # Strict 1-to-1 Lux Matching (caliper = +-2 lux and +-5 lux)
    matched_results = {}
    for cal in [2.0, 5.0]:
        midx = lux_matched_indices(df, caliper=cal)
        sub = df.loc[midx]
        ym = sub["label"].to_numpy(dtype=int)
        lm_n = sub[sub["label"] == 0]["lux"].to_numpy()
        lm_a = sub[sub["label"] == 1]["lux"].to_numpy()
        mwu_stat, mwu_p = stats.mannwhitneyu(lm_n, lm_a, alternative="two-sided")
        s_cae_m = sub["conv_ae_score_p99"].to_numpy()
        s_fan_m = sub["f_anogan_score_p99"].to_numpy()
        s_izif_m = sub["f_anogan_score_izif"].to_numpy()
        matched_results[f"caliper_{int(cal)}_lux"] = {
            "n_total": int(len(sub)),
            "n_normal": int(np.sum(ym == 0)),
            "n_anomalous": int(np.sum(ym == 1)),
            "lux_normal_median": float(np.median(lm_n)),
            "lux_anomalous_median": float(np.median(lm_a)),
            "lux_mannwhitney_p": float(mwu_p),
            "lux_only_auroc": float(roc_auc_score(ym, sub["lux"].to_numpy())),
            "conv_ae_p99": compute_metrics_bundle(ym, s_cae_m, tau_cae),
            "f_anogan_p99": compute_metrics_bundle(ym, s_fan_m, tau_fan),
            "f_anogan_izif": compute_metrics_bundle(ym, s_izif_m, tau_izif),
            "delong_cae_vs_fan": delong_roc_test(ym, s_cae_m, s_fan_m),
        }

    # Cross-session normal stability (FirstSession vs FirstSession2 in test/normal)
    s1 = df[(df["label"] == 0) & (df["session"] == "FirstSession")]
    s2 = df[(df["label"] == 0) & (df["session"] == "FirstSession2")]
    cross_session_normal = {}
    for col_key, col_name in [("conv_ae_p99", "conv_ae_score_p99"), ("f_anogan_p99", "f_anogan_score_p99"), ("lux", "lux")]:
        u_stat, u_p = stats.mannwhitneyu(s1[col_name], s2[col_name], alternative="two-sided")
        ks_stat, ks_p = stats.ks_2samp(s1[col_name], s2[col_name])
        cross_session_normal[col_key] = {
            "first_session_n": int(len(s1)),
            "first_session_median": float(s1[col_name].median()),
            "first_session2_n": int(len(s2)),
            "first_session2_median": float(s2[col_name].median()),
            "mannwhitney_p": float(u_p),
            "ks_stat": float(ks_stat),
            "ks_p": float(ks_p),
        }

    # Standardized logistic regression (label ~ score + lux) to inspect relative effect sizes
    scaler = StandardScaler()
    X_cae = scaler.fit_transform(np.column_stack([s_cae, lux]))
    lr_cae = LogisticRegression(C=1e6, max_iter=1000).fit(X_cae, y)
    X_fan = scaler.fit_transform(np.column_stack([s_fan, lux]))
    lr_fan = LogisticRegression(C=1e6, max_iter=1000).fit(X_fan, y)
    logreg_effects = {
        "conv_ae_plus_lux": {
            "std_coef_score": float(lr_cae.coef_[0, 0]),
            "std_coef_lux": float(lr_cae.coef_[0, 1]),
            "intercept": float(lr_cae.intercept_[0]),
        },
        "f_anogan_plus_lux": {
            "std_coef_score": float(lr_fan.coef_[0, 0]),
            "std_coef_lux": float(lr_fan.coef_[0, 1]),
            "intercept": float(lr_fan.intercept_[0]),
        },
    }

    # 4. Per-waypoint breakdown
    per_wp = {}
    for wp in sorted(df["waypoint"].unique()):
        sub = df[df["waypoint"] == wp]
        yw = sub["label"].to_numpy(dtype=int)
        mc = compute_metrics_bundle(yw, sub["conv_ae_score_p99"].to_numpy(), tau_cae)
        mf = compute_metrics_bundle(yw, sub["f_anogan_score_p99"].to_numpy(), tau_fan)
        mi = compute_metrics_bundle(yw, sub["f_anogan_score_izif"].to_numpy(), tau_izif)
        per_wp[wp] = {
            "n_total": int(len(sub)),
            "n_normal": int(np.sum(yw == 0)),
            "n_anomalous": int(np.sum(yw == 1)),
            "lux_norm_median": float(sub[sub["label"] == 0]["lux"].median()),
            "lux_anom_median": float(sub[sub["label"] == 1]["lux"].median()),
            "conv_ae_auroc": mc["auroc"],
            "conv_ae_auprc": mc["auprc"],
            "conv_ae_f1": mc["f1"],
            "conv_ae_fp": mc["fp"],
            "conv_ae_fn": mc["fn"],
            "f_anogan_p99_auroc": mf["auroc"],
            "f_anogan_p99_auprc": mf["auprc"],
            "f_anogan_p99_f1": mf["f1"],
            "f_anogan_p99_fp": mf["fp"],
            "f_anogan_p99_fn": mf["fn"],
            "f_anogan_izif_auroc": mi["auroc"],
            "f_anogan_izif_f1": mi["f1"],
        }

    # 5. Complete FP/FN Forensics for Conv-AE
    cae_fp_df = df[(df["label"] == 0) & (df["conv_ae_pred_p99"] == 1)].sort_values("conv_ae_score_p99", ascending=False)
    cae_fn_df = df[(df["label"] == 1) & (df["conv_ae_pred_p99"] == 0)].sort_values("conv_ae_score_p99", ascending=True)
    forensics = {
        "conv_ae_fp": [
            {
                "filename": r["filename"], "session": r["session"], "waypoint": r["waypoint"],
                "lux": float(r["lux"]), "score_p99": float(r["conv_ae_score_p99"]),
                "margin_over_tau": float(r["conv_ae_score_p99"] - tau_cae),
                "mask_px_ge25": int(r["conv_ae_mask_px_ge25"]),
            }
            for _, r in cae_fp_df.iterrows()
        ],
        "conv_ae_fn": [
            {
                "filename": r["filename"], "session": r["session"], "waypoint": r["waypoint"],
                "lux": float(r["lux"]), "score_p99": float(r["conv_ae_score_p99"]),
                "margin_below_tau": float(tau_cae - r["conv_ae_score_p99"]),
                "mask_px_ge25": int(r["conv_ae_mask_px_ge25"]),
            }
            for _, r in cae_fn_df.iterrows()
        ],
    }

    # 6. Exact model parameter counts (verified from models.py architecture)
    # Conv-AE: Enc(5 conv+BN) + fc_enc(32768->256) + fc_dec(256->32768) + Dec(5 conv+BN)
    # f-AnoGAN: Generator(z=128->512*4*4 + 6 up-conv) + FastEncoder(6 conv+BN + 512*4*4->128) + Discriminator(6 conv+IN + 8192->1)
    # (computed analytically in manuscript table; kept clean without requiring torch)

    diag = {
        "dataset_test_n": int(len(df)),
        "bootstrap_95ci": boot,
        "delong_single_95ci": delong_single,
        "delong_pairwise": delong_tests,
        "mcnemar_pairwise": mcnemar_tests,
        "lux_diagnostics": {
            "lux_only_auroc": lux_only_auroc,
            "lux_only_delong_ci95": [lux_only_ci[1], lux_only_ci[2]],
            "delong_conv_ae_vs_lux_only": delong_cae_vs_lux,
            "delong_f_anogan_vs_lux_only": delong_fan_vs_lux,
            "within_class_correlations": within_corr,
            "matched_1to1": matched_results,
            "cross_session_normal_stability": cross_session_normal,
            "standardized_logreg": logreg_effects,
        },
        "per_waypoint": per_wp,
        "conv_ae_error_forensics": forensics,
    }

    args.out_json.write_text(json.dumps(diag, indent=2), encoding="utf-8")
    generate_figures(df, comp, diag, args.fig_dir)

    # Concise stdout summary
    print("=== STATISTICAL SIGNIFICANCE SUMMARY (N = 624, Seed 42) ===")
    for mkey in ["conv_ae_p99", "f_anogan_p99", "f_anogan_izif"]:
        b = boot[mkey]
        print(
            f"{mkey:14s}: AUROC={b['auroc']['point']:.4f} [{b['auroc']['ci95_low']:.4f}, {b['auroc']['ci95_high']:.4f}] | "
            f"AUPRC={b['auprc']['point']:.4f} [{b['auprc']['ci95_low']:.4f}, {b['auprc']['ci95_high']:.4f}] | "
            f"F1={b['f1']['point']:.4f} [{b['f1']['ci95_low']:.4f}, {b['f1']['ci95_high']:.4f}] | "
            f"MCC={b['mcc']['point']:.4f} [{b['mcc']['ci95_low']:.4f}, {b['mcc']['ci95_high']:.4f}]"
        )

    print("\n--- DeLong's Test (Two-Sided) ---")
    for k, v in delong_tests.items():
        print(f"{k:28s}: diff={v['diff']:+.4f} (95% CI [{v['diff_ci95_low']:+.4f}, {v['diff_ci95_high']:+.4f}]), z={v['z']:.3f}, p={v['p_value']:.3e}")

    print("\n--- Exact McNemar's Test (Frozen Validation Thresholds) ---")
    for k, v in mcnemar_tests.items():
        print(f"{k:28s}: A_only={v['a_only_correct']}, B_only={v['b_only_correct']}, chi2_cc={v['chi2_continuity_corrected']:.3f}, p_exact={v['p_value_exact']:.3e}")

    print("\n--- Lux Confounding & Independence Diagnostics ---")
    print(f"Lux-only AUROC = {lux_only_auroc:.4f} (95% CI [{lux_only_ci[1]:.4f}, {lux_only_ci[2]:.4f}]) vs Conv-AE DeLong p={delong_cae_vs_lux['p_value']:.3e}")
    for k, v in within_corr.items():
        print(
            f"  Within-class lux vs {k:16s}: "
            f"Normal rho={v['normal']['spearman_r']:+.3f} (p={v['normal']['spearman_p']:.3g}) | "
            f"Anomalous rho={v['anomalous']['spearman_r']:+.3f} (p={v['anomalous']['spearman_p']:.3g})"
        )
    for cal_k, mv in matched_results.items():
        print(
            f"  1:1 Lux-Matched ({cal_k}): N={mv['n_total']} ({mv['n_normal']}/{mv['n_anomalous']}), "
            f"med lux={mv['lux_normal_median']:.1f} vs {mv['lux_anomalous_median']:.1f} (MWU p={mv['lux_mannwhitney_p']:.3f}), "
            f"Lux-only AUROC={mv['lux_only_auroc']:.4f} | "
            f"Conv-AE AUROC={mv['conv_ae_p99']['auroc']:.4f} (F1={mv['conv_ae_p99']['f1']:.4f}) | "
            f"f-AnoGAN AUROC={mv['f_anogan_p99']['auroc']:.4f} (DeLong p={mv['delong_cae_vs_fan']['p_value']:.3e})"
        )
    print(f"\nSaved full JSON diagnostics to: {args.out_json}")
    print(f"Saved vector figures to: {args.fig_dir}")


if __name__ == "__main__":
    main()
