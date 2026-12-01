"""
Evaluación completa de Nivel 1 (imagen y píxel), Nivel 3 (benchmark GPU con warm-up y CUDA sync),
calibración de umbral tau* en validación sin fuga de datos, filtrado morfológico (>= 25 px)
y generación de galería cualitativa (TP, FP, FN en 5 paneles).
"""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from dataset import FullFrameEvalDataset, compute_patch_grid, rgb_patch_to_tensor
from models import FAnoGAN

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class StreamingPixelHistogram:
    """
    Acumula histogramas de píxeles positivos y negativos en rango [0, 1] con alta resolución (4096 bins).
    Permite calcular AUROC, AUPRC y el umbral óptimo tau* (máximo F1 píxel) sobre cientos de millones
    de píxeles (p. ej. fotogramas 1920x1080) usando < 100 KB de RAM.
    """

    def __init__(self, num_bins: int = 4096):
        self.num_bins = num_bins
        self.pos_hist = np.zeros(num_bins, dtype=np.int64)
        self.neg_hist = np.zeros(num_bins, dtype=np.int64)
        self.bin_edges = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)

    def update(self, residual_map: np.ndarray, mask: np.ndarray) -> None:
        r = np.clip(residual_map.ravel(), 0.0, 1.0)
        m = mask.ravel().astype(bool)
        if np.any(m):
            pos_counts, _ = np.histogram(r[m], bins=self.bin_edges)
            self.pos_hist += pos_counts
        if np.any(~m):
            neg_counts, _ = np.histogram(r[~m], bins=self.bin_edges)
            self.neg_hist += neg_counts

    def compute_curves_and_optimal_tau(self) -> Dict[str, float]:
        total_pos = int(self.pos_hist.sum())
        total_neg = int(self.neg_hist.sum())
        if total_pos == 0 or total_neg == 0:
            return {"pixel_auroc": float("nan"), "pixel_auprc": float("nan"), "tau_star": 0.15, "val_best_f1": 0.0}

        # Recorrido de umbrales de mayor a menor (izquierda del borde de cada bin)
        tp = np.cumsum(self.pos_hist[::-1])[::-1].astype(np.float64)
        fp = np.cumsum(self.neg_hist[::-1])[::-1].astype(np.float64)
        fn = total_pos - tp

        tpr = tp / total_pos
        fpr = fp / total_neg

        # Orden creciente en FPR y TPR (umbral de mayor a menor: índice descendente -> ascendente)
        fpr_sorted = np.concatenate(([0.0], fpr[::-1]))
        tpr_sorted = np.concatenate(([0.0], tpr[::-1]))
        trapz_fn = getattr(np, "trapezoid", np.trapz)
        pixel_auroc = float(trapz_fn(tpr_sorted, fpr_sorted))

        # Curva Precisión-Recall para AUPRC y F1 máximo
        precision = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
        recall = tpr

        # En orden creciente de recall (índice descendente -> ascendente)
        rec_inc = recall[::-1]
        prec_inc = precision[::-1]
        rec_ext = np.concatenate(([0.0], rec_inc))
        pixel_auprc = float(np.sum((rec_ext[1:] - rec_ext[:-1]) * prec_inc))

        f1 = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )
        best_idx = int(np.argmax(f1))
        tau_star = float(self.bin_edges[best_idx])

        return {
            "pixel_auroc": pixel_auroc,
            "pixel_auprc": pixel_auprc,
            "tau_star": tau_star,
            "val_best_f1": float(f1[best_idx]),
        }


def apply_connected_area_filter(binary_mask: np.ndarray, min_area_px: int = 25) -> np.ndarray:
    """
    Etapa 5 (Sección 4.3): conserva únicamente componentes conectadas con área >= min_area_px (25 px).
    """
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    if min_area_px <= 1 or mask_u8.sum() == 0:
        return mask_u8
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    filtered = np.zeros_like(mask_u8)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area_px:
            filtered[labels == label_id] = 1
    return filtered


@torch.no_grad()
def infer_full_frame(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    patch_size: int = 256,
    overlap: float = 0.20,
    batch_size: int = 32,
    device: str = "cuda",
    image_score_percentile: float = 99.0,
) -> Dict[str, object]:
    """
    Divide un fotograma completo (p. ej. 1920x1080) en parches 256x256 con 20% de solapamiento,
    ejecuta inferencia en GPU y reensambla:
      - recon_full: reconstrucción RGB en [0, 1] de tamaño (H, W, 3)
      - residual_full: mapa continuo R(u, v) en [0, 1] de tamaño (H, W)
      - image_score: percentil 99 del residuo del parche más anómalo del fotograma (Sección 4.6 Nivel 1)
      - izif_score: puntuación izif máxima entre parches (solo para f-AnoGAN)
    """
    model.eval()
    h, w = img_rgb.shape[:2]
    grid = compute_patch_grid(h, w, patch_size=patch_size, overlap=overlap)

    recon_accum = np.zeros((h, w, 3), dtype=np.float32)
    residual_accum = np.zeros((h, w), dtype=np.float32)
    weight_accum = np.zeros((h, w), dtype=np.float32)

    max_patch_p99 = 0.0
    max_izif_score: Optional[float] = 0.0 if isinstance(model, FAnoGAN) else None

    for start in range(0, len(grid), batch_size):
        coords_batch = grid[start : start + batch_size]
        tensors = [
            rgb_patch_to_tensor(img_rgb[y : y + patch_size, x : x + patch_size])
            for (y, x) in coords_batch
        ]
        x_batch = torch.stack(tensors, dim=0).to(device, non_blocking=True)

        x_hat_batch, res_batch = model.reconstruct_and_residual(x_batch)

        if isinstance(model, FAnoGAN):
            izif_vals = model.izif_anomaly_score(x_batch).cpu().numpy()
            max_izif_score = max(float(max_izif_score), float(np.max(izif_vals)))

        x_hat_01 = ((x_hat_batch.clamp(-1.0, 1.0) + 1.0) * 0.5).permute(0, 2, 3, 1).cpu().numpy()
        res_np = res_batch.cpu().numpy()

        for i, (y, x) in enumerate(coords_batch):
            patch_res = res_np[i]
            p99 = float(np.percentile(patch_res, image_score_percentile))
            if p99 > max_patch_p99:
                max_patch_p99 = p99

            recon_accum[y : y + patch_size, x : x + patch_size] += x_hat_01[i]
            residual_accum[y : y + patch_size, x : x + patch_size] += patch_res
            weight_accum[y : y + patch_size, x : x + patch_size] += 1.0

    recon_full = recon_accum / np.maximum(weight_accum[:, :, None], 1.0)
    residual_full = residual_accum / np.maximum(weight_accum, 1.0)

    return {
        "recon_full": recon_full,
        "residual_full": residual_full,
        "image_score": max_patch_p99,
        "izif_score": max_izif_score,
    }


def _calibrate_binary_score_threshold(labels: List[int], scores: List[float]) -> Dict[str, float]:
    """Calibra el umbral óptimo maximizing F1-Score sobre puntuaciones binarias a nivel de imagen."""
    if len(set(labels)) < 2 or not scores:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "tau_star": 0.15,
            "best_f1": 0.0,
        }

    auroc = float(roc_auc_score(labels, scores))
    auprc = float(average_precision_score(labels, scores))
    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    if len(thresholds) == 0:
        tau_star = float(np.median(scores))
        y_pred = (np.asarray(scores) >= tau_star).astype(int)
        y_true = np.asarray(labels, dtype=int)
        tp = int(np.logical_and(y_pred == 1, y_true == 1).sum())
        fp = int(np.logical_and(y_pred == 1, y_true == 0).sum())
        fn = int(np.logical_and(y_pred == 0, y_true == 1).sum())
        best_f1 = float((2.0 * tp) / max(1, 2 * tp + fp + fn))
        return {"auroc": auroc, "auprc": auprc, "tau_star": tau_star, "best_f1": best_f1}

    p = precisions[:-1]
    r = recalls[:-1]
    f1s = np.divide(2.0 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    best_idx = int(np.argmax(f1s))
    return {
        "auroc": auroc,
        "auprc": auprc,
        "tau_star": float(thresholds[best_idx]),
        "best_f1": float(f1s[best_idx]),
    }


def _compute_binary_classification_metrics(
    labels: List[int],
    scores: List[float],
    tau: float,
) -> Dict[str, float]:
    """Calcula métricas binarias a nivel de imagen dado un umbral fijo tau."""
    y_true = np.asarray(labels, dtype=int)
    y_pred = (np.asarray(scores, dtype=np.float64) >= float(tau)).astype(int)

    tp = int(np.logical_and(y_pred == 1, y_true == 1).sum())
    fp = int(np.logical_and(y_pred == 1, y_true == 0).sum())
    fn = int(np.logical_and(y_pred == 0, y_true == 1).sum())
    tn = int(np.logical_and(y_pred == 0, y_true == 0).sum())

    eps = 1e-12
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    accuracy = (tp + tn) / max(1, len(y_true))
    specificity = tn / max(1, tn + fp)
    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
        "specificity": float(specificity),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def save_qualitative_panel(
    save_path: Path,
    img_rgb: np.ndarray,
    recon_01: np.ndarray,
    residual_map: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    title: str,
    has_mask: bool = True,
) -> None:
    """
    Galería de análisis cualitativo (Sección 5):
      - Con máscara GT (has_mask=True): 5 paneles (Original, Reconstrucción, Residuo, Máscara Binarizada, GT).
      - Sin máscara GT (has_mask=False): 4 paneles (Original, Reconstrucción, Residuo, Máscara Binarizada prov.).
    """
    if has_mask:
        fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    else:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    axes[0].imshow(img_rgb)
    axes[0].set_title("1. Original")

    axes[1].imshow(np.clip(recon_01, 0.0, 1.0))
    axes[1].set_title("2. Reconstrucción")

    im = axes[2].imshow(residual_map, cmap="inferno", vmin=0.0, vmax=max(0.25, float(residual_map.max())))
    axes[2].set_title("3. Mapa de Residuo R(u,v)")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(pred_mask, cmap="gray", vmin=0, vmax=1)
    if has_mask:
        axes[3].set_title("4. Máscara Binarizada (τ*, ≥25px)")
        axes[4].imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        axes[4].set_title("5. Máscara Manual (GT)")
    else:
        axes[3].set_title("4. Máscara Binarizada (τ_px prov, ≥25px)")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def calibrate_threshold_on_val(
    model: torch.nn.Module,
    val_dataset: FullFrameEvalDataset,
    patch_size: int = 256,
    overlap: float = 0.20,
    batch_size: int = 32,
    device: str = "cuda",
    num_bins: int = 4096,
    image_score_percentile: float = 99.0,
) -> Dict[str, float]:
    """
    Calibra los umbrales sobre el conjunto de validación separado:
      - Siempre calibra tau_img_star (y tau_izif_star en f-AnoGAN) a nivel de imagen.
      - Si existen máscaras GT de píxel, calibra tau_star maximizando F1-Score a nivel de píxel.
      - Si no existen máscaras GT, calcula tau_star provisional a partir de los residuos normales (p99.9).
    """
    hist = StreamingPixelHistogram(num_bins=num_bins)
    normal_pixel_hist = np.zeros(num_bins, dtype=np.int64)
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)
    normal_res_means: List[float] = []

    img_scores: List[float] = []
    img_izif_scores: List[float] = []
    img_labels: List[int] = []
    has_pixel_masks = False

    for i in range(len(val_dataset)):
        sample = val_dataset[i]
        out = infer_full_frame(
            model,
            sample["image_rgb"],
            patch_size=patch_size,
            overlap=overlap,
            batch_size=batch_size,
            device=device,
            image_score_percentile=image_score_percentile,
        )
        res_map = out["residual_full"]
        label = int(sample["label"])

        if label == 1 and bool(sample.get("has_mask", False)) and sample["mask"].sum() > 0:
            has_pixel_masks = True

        if label == 0:
            counts, _ = np.histogram(np.clip(res_map.ravel(), 0.0, 1.0), bins=bin_edges)
            normal_pixel_hist += counts
            normal_res_means.append(float(np.mean(res_map)))

        hist.update(res_map, sample["mask"])
        img_scores.append(float(out["image_score"]))
        if out["izif_score"] is not None:
            img_izif_scores.append(float(out["izif_score"]))
        img_labels.append(label)

    if has_pixel_masks:
        stats = hist.compute_curves_and_optimal_tau()
        stats["has_pixel_masks"] = True
        stats["tau_calibrated_with_anomalies"] = True
    else:
        stats = {
            "pixel_auroc": float("nan"),
            "pixel_auprc": float("nan"),
            "val_best_f1": float("nan"),
            "has_pixel_masks": False,
            "tau_calibrated_with_anomalies": False,
        }
        if normal_pixel_hist.sum() > 0:
            cdf = np.cumsum(normal_pixel_hist) / float(normal_pixel_hist.sum())

            def _quantile(q: float) -> float:
                idx = min(int(np.searchsorted(cdf, q)), num_bins)
                return float(bin_edges[idx])

            tau_p95 = _quantile(0.95)
            tau_p99 = _quantile(0.99)
            tau_p995 = _quantile(0.995)
            tau_p999 = _quantile(0.999)
            stats.update(
                {
                    "tau_star": tau_p999,
                    "tau_provisional_p95": tau_p95,
                    "tau_provisional_p99": tau_p99,
                    "tau_provisional_p995": tau_p995,
                    "tau_provisional_p999": tau_p999,
                }
            )
        else:
            stats["tau_star"] = 0.15

    img_cal = _calibrate_binary_score_threshold(img_labels, img_scores)
    stats["val_image_auroc"] = img_cal["auroc"]
    stats["val_image_auprc"] = img_cal["auprc"]
    stats["tau_img_star"] = img_cal["tau_star"]
    stats["val_image_best_f1"] = img_cal["best_f1"]
    stats["tau_img_calibrated_with_anomalies"] = len(set(img_labels)) == 2

    if img_izif_scores and len(img_izif_scores) == len(img_labels):
        izif_cal = _calibrate_binary_score_threshold(img_labels, img_izif_scores)
        stats["val_image_auroc_izif"] = izif_cal["auroc"]
        stats["val_image_auprc_izif"] = izif_cal["auprc"]
        stats["tau_izif_star"] = izif_cal["tau_star"]
        stats["val_image_best_f1_izif"] = izif_cal["best_f1"]

    stats["val_normal_residual_mean"] = float(np.mean(normal_res_means)) if normal_res_means else float("nan")
    return stats


def evaluate_heldout_test(
    model: torch.nn.Module,
    test_dataset: FullFrameEvalDataset,
    tau_star: float,
    patch_size: int = 256,
    overlap: float = 0.20,
    batch_size: int = 32,
    device: str = "cuda",
    min_area_px: int = 25,
    num_bins: int = 4096,
    image_score_percentile: float = 99.0,
    gallery_dir: Optional[Path] = None,
    gallery_max_per_case: int = 5,
    tau_img_star: Optional[float] = None,
    tau_izif_star: Optional[float] = None,
) -> Dict[str, object]:
    """
    Evaluación Nivel 1 sobre el conjunto de prueba retenido usando umbrales FIJOS de validación:
      - Imagen: AUROC, AUPRC, F1/Precisión/Recall/Especificidad (con tau_img_star e izif si aplica)
      - Píxel: AUROC, AUPRC, F1-Score, Precisión, Recall, IoU (si hay máscaras GT) y FPR_px en normales
      - Desglose estratificado por categoría/tamaño de defecto
      - Galería cualitativa de TP, FP y FN (5 paneles con GT o 4 paneles sin GT)
    """
    global_hist = StreamingPixelHistogram(num_bins=num_bins)
    cat_hists: Dict[str, StreamingPixelHistogram] = {}

    img_labels: List[int] = []
    img_scores: List[float] = []
    img_izif_scores: List[float] = []
    cat_img_scores: Dict[str, List[float]] = {}
    cat_img_detected: Dict[str, int] = {}

    # Detectar por adelantado si el dataset cuenta con máscaras GT para galería consistente
    dataset_has_masks = any(
        bool(it.get("has_mask", it.get("mask") is not None))
        for it in getattr(test_dataset, "items", [])
        if int(it.get("label", 0)) == 1
    )
    saw_nonempty_pixel_mask = False

    # Acumuladores globales a nivel de píxel tras tau* y filtro de área >= 25 px
    tp_px = fp_px = fn_px = tn_px = 0
    normal_fp_px = normal_total_px = 0
    normal_frames_total = normal_frames_clean = 0

    # Acumuladores estratificados por categoría
    cat_counts: Dict[str, Dict[str, int]] = {}

    gallery_saved = {"TP": 0, "FP": 0, "FN": 0}

    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        img_rgb = sample["image_rgb"]
        gt_mask = sample["mask"].astype(np.uint8)
        label = int(sample["label"])
        category = sample["category"]

        if label == 1 and bool(sample.get("has_mask", False)) and gt_mask.sum() > 0:
            saw_nonempty_pixel_mask = True

        out = infer_full_frame(
            model,
            img_rgb,
            patch_size=patch_size,
            overlap=overlap,
            batch_size=batch_size,
            device=device,
            image_score_percentile=image_score_percentile,
        )
        res_map = out["residual_full"]
        recon_full = out["recon_full"]
        img_score = float(out["image_score"])

        global_hist.update(res_map, gt_mask)
        if category not in cat_hists:
            cat_hists[category] = StreamingPixelHistogram(num_bins=num_bins)
            cat_counts[category] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "frames": 0, "detected_frames": 0}
            cat_img_scores[category] = []
            cat_img_detected[category] = 0
        cat_hists[category].update(res_map, gt_mask)

        img_labels.append(label)
        img_scores.append(img_score)
        cat_img_scores[category].append(img_score)
        if out["izif_score"] is not None:
            img_izif_scores.append(float(out["izif_score"]))

        # Binarización fija con tau* + filtrado morfológico de área mínima (>= 25 px)
        raw_bin = (res_map >= tau_star).astype(np.uint8)
        pred_mask = apply_connected_area_filter(raw_bin, min_area_px=min_area_px)

        if tau_img_star is not None:
            pred_img_pos = img_score >= float(tau_img_star)
        else:
            pred_img_pos = pred_mask.sum() > 0
        if pred_img_pos:
            cat_img_detected[category] += 1

        p_bool = pred_mask.astype(bool)
        g_bool = gt_mask.astype(bool)

        cur_tp = int(np.logical_and(p_bool, g_bool).sum())
        cur_fp = int(np.logical_and(p_bool, ~g_bool).sum())
        cur_fn = int(np.logical_and(~p_bool, g_bool).sum())
        cur_tn = int(np.logical_and(~p_bool, ~g_bool).sum())

        tp_px += cur_tp
        fp_px += cur_fp
        fn_px += cur_fn
        tn_px += cur_tn

        cat_counts[category]["tp"] += cur_tp
        cat_counts[category]["fp"] += cur_fp
        cat_counts[category]["fn"] += cur_fn
        cat_counts[category]["tn"] += cur_tn
        cat_counts[category]["frames"] += 1
        if pred_mask.sum() > 0:
            cat_counts[category]["detected_frames"] += 1

        if label == 0:
            normal_frames_total += 1
            normal_fp_px += cur_fp
            normal_total_px += int(gt_mask.size)
            if pred_mask.sum() == 0:
                normal_frames_clean += 1

        # Galería cualitativa (TP, FP, FN)
        if gallery_dir is not None:
            case_type = None
            if dataset_has_masks:
                if label == 1 and cur_tp > 0:
                    case_type = "TP"
                elif label == 0 and cur_fp > 0:
                    case_type = "FP"
                elif label == 1 and cur_tp == 0:
                    case_type = "FN"
            else:
                if label == 1 and pred_img_pos:
                    case_type = "TP"
                elif label == 0 and pred_img_pos:
                    case_type = "FP"
                elif label == 1 and not pred_img_pos:
                    case_type = "FN"

            if case_type is not None and gallery_saved[case_type] < gallery_max_per_case:
                gallery_saved[case_type] += 1
                stem = Path(sample["path"]).stem
                save_path = gallery_dir / f"{case_type}_{gallery_saved[case_type]:02d}_{category}_{stem}.png"
                if dataset_has_masks:
                    title = f"[{case_type}] cat={category} | score_p99={img_score:.4f} | tau*={tau_star:.4f}"
                else:
                    tau_img_str = f"{tau_img_star:.4f}" if tau_img_star is not None else "N/A"
                    title = (
                        f"[{case_type}] cat={category} | score_p99={img_score:.4f} | "
                        f"tau_img*={tau_img_str} | tau_px={tau_star:.4f}"
                    )
                save_qualitative_panel(
                    save_path=save_path,
                    img_rgb=img_rgb,
                    recon_01=recon_full,
                    residual_map=res_map,
                    pred_mask=pred_mask,
                    gt_mask=gt_mask,
                    title=title,
                    has_mask=dataset_has_masks,
                )

    has_pixel_masks = dataset_has_masks and saw_nonempty_pixel_mask
    eps = 1e-12
    fpr_px_normal = normal_fp_px / max(1, normal_total_px)
    specificity_img = normal_frames_clean / max(1, normal_frames_total)

    has_both_classes = len(set(img_labels)) == 2
    img_auroc = float(roc_auc_score(img_labels, img_scores)) if has_both_classes else float("nan")
    img_auprc = float(average_precision_score(img_labels, img_scores)) if has_both_classes else float("nan")

    if has_pixel_masks:
        pixel_curves = global_hist.compute_curves_and_optimal_tau()
        precision = tp_px / (tp_px + fp_px + eps)
        recall = tp_px / (tp_px + fn_px + eps)
        f1_px = 2.0 * precision * recall / (precision + recall + eps)
        iou_px = tp_px / (tp_px + fp_px + fn_px + eps)
        pixel_auroc = float(pixel_curves["pixel_auroc"])
        pixel_auprc = float(pixel_curves["pixel_auprc"])
    else:
        pixel_auroc = float("nan")
        pixel_auprc = float("nan")
        f1_px = float("nan")
        precision = float("nan")
        recall = float("nan")
        iou_px = float("nan")

    results: Dict[str, object] = {
        "has_pixel_masks": has_pixel_masks,
        "tau_star": float(tau_star),
        "image_auroc": img_auroc,
        "image_auprc": img_auprc,
        "image_specificity_normal": float(specificity_img),
        "pixel_auroc": pixel_auroc,
        "pixel_auprc": pixel_auprc,
        "pixel_f1": float(f1_px),
        "pixel_precision": float(precision),
        "pixel_recall": float(recall),
        "pixel_iou": float(iou_px),
        "normal_fpr_px": float(fpr_px_normal),
    }

    if tau_img_star is not None and has_both_classes:
        img_cls = _compute_binary_classification_metrics(img_labels, img_scores, float(tau_img_star))
        results.update(
            {
                "tau_img_star": float(tau_img_star),
                "image_f1": img_cls["f1"],
                "image_precision": img_cls["precision"],
                "image_recall": img_cls["recall"],
                "image_accuracy": img_cls["accuracy"],
                "image_specificity_by_score": img_cls["specificity"],
                "img_tp": img_cls["tp"],
                "img_fp": img_cls["fp"],
                "img_fn": img_cls["fn"],
                "img_tn": img_cls["tn"],
            }
        )

    if img_izif_scores and has_both_classes:
        results["image_auroc_izif"] = float(roc_auc_score(img_labels, img_izif_scores))
        results["image_auprc_izif"] = float(average_precision_score(img_labels, img_izif_scores))
        if tau_izif_star is not None:
            izif_cls = _compute_binary_classification_metrics(img_labels, img_izif_scores, float(tau_izif_star))
            results.update(
                {
                    "tau_izif_star": float(tau_izif_star),
                    "image_f1_izif": izif_cls["f1"],
                    "image_precision_izif": izif_cls["precision"],
                    "image_recall_izif": izif_cls["recall"],
                    "image_specificity_izif": izif_cls["specificity"],
                }
            )

    # Métricas estratificadas por categoría / tamaño de anomalía
    per_category: Dict[str, Dict[str, float]] = {}
    for cat, cnt in cat_counts.items():
        scores_arr = np.asarray(cat_img_scores[cat], dtype=np.float64)
        if cat == "normal":
            per_category[cat] = {
                "frames": float(cnt["frames"]),
                "specificity": float(1.0 - cnt["detected_frames"] / max(1, cnt["frames"])),
                "specificity_by_score": float(1.0 - cat_img_detected[cat] / max(1, cnt["frames"])),
                "fpr_px": float(cnt["fp"] / max(1, cnt["fp"] + cnt["tn"])),
                "image_score_mean": float(np.mean(scores_arr)),
                "image_score_median": float(np.median(scores_arr)),
            }
        else:
            if has_pixel_masks:
                c_tp, c_fp, c_fn = cnt["tp"], cnt["fp"], cnt["fn"]
                c_prec = c_tp / (c_tp + c_fp + eps)
                c_rec = c_tp / (c_tp + c_fn + eps)
                c_f1 = 2.0 * c_prec * c_rec / (c_prec + c_rec + eps)
                c_iou = c_tp / (c_tp + c_fp + c_fn + eps)
                c_curves = cat_hists[cat].compute_curves_and_optimal_tau()
                c_px_auroc = float(c_curves["pixel_auroc"])
                c_px_auprc = float(c_curves["pixel_auprc"])
            else:
                c_px_auroc = float("nan")
                c_px_auprc = float("nan")
                c_f1 = float("nan")
                c_iou = float("nan")

            per_category[cat] = {
                "frames": float(cnt["frames"]),
                "frame_detection_rate": float(cnt["detected_frames"] / max(1, cnt["frames"])),
                "frame_detection_rate_img": float(cat_img_detected[cat] / max(1, cnt["frames"])),
                "image_score_mean": float(np.mean(scores_arr)),
                "image_score_median": float(np.median(scores_arr)),
                "pixel_auroc": c_px_auroc,
                "pixel_auprc": c_px_auprc,
                "pixel_f1": float(c_f1),
                "pixel_iou": float(c_iou),
            }
    results["per_category"] = per_category
    return results


@torch.no_grad()
def benchmark_gpu_latency(
    model: torch.nn.Module,
    patch_size: int = 256,
    overlap: float = 0.20,
    frame_hw: Tuple[int, int] = (1080, 1920),
    warmup_iters: int = 50,
    timed_iters: int = 200,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Benchmark de inferencia GPU (Sección 4.6 Nivel 3 y Sección 5):
      - 50 iteraciones previas de calentamiento (warm-up)
      - torch.cuda.synchronize() antes y después de cada pase hacia adelante
      - Reporta mediana (ms), percentil 95 (ms) y FPS efectivos tanto por parche como por frame 1080p.
    """
    model.eval()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    def _measure(batch_n: int) -> Tuple[float, float, float]:
        dummy = torch.randn(batch_n, 3, patch_size, patch_size, device=device)
        for _ in range(warmup_iters):
            _ = model.reconstruct_and_residual(dummy)
        if use_cuda:
            torch.cuda.synchronize()

        latencies_ms: List[float] = []
        for _ in range(timed_iters):
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model.reconstruct_and_residual(dummy)
            if use_cuda:
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        median_ms = float(np.median(arr))
        p95_ms = float(np.percentile(arr, 95))
        fps = float(1000.0 / max(median_ms, 1e-6))
        return median_ms, p95_ms, fps

    n_patches_frame = len(compute_patch_grid(frame_hw[0], frame_hw[1], patch_size=patch_size, overlap=overlap))
    patch_med, patch_p95, patch_fps = _measure(1)
    frame_med, frame_p95, frame_fps = _measure(n_patches_frame)

    return {
        "n_patches_per_frame": float(n_patches_frame),
        "single_patch_median_ms": patch_med,
        "single_patch_p95_ms": patch_p95,
        "single_patch_fps": patch_fps,
        "full_frame_median_ms": frame_med,
        "full_frame_p95_ms": frame_p95,
        "full_frame_fps": frame_fps,
    }
