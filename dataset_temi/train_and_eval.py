"""
Script principal de entrenamiento, calibración de umbral, evaluación comparativa multi-semilla
y benchmark GPU para Temi Platform + Samsung Galaxy Tab A9+:
  - Nivel A: Baseline Conv-AE (5 capas conv, lr=1e-4, pérdida SSIM + L1)
  - Nivel B: f-AnoGAN (WGAN-GP 100 épocas + Codificador izif 50 épocas, lr=2e-4)

Soporta automáticamente:
  1) Lectura de metadata.csv (filtrando nav_status, modos, lux, ráfagas y balanceando waypoints).
  2) Modo SOLO NORMALES (cuando por ahora únicamente existen imágenes en train/normal/):
     - Crea split temporal sin fuga entre train normal y val normal (evitando mezclar ráfagas).
     - Selecciona mejor época por pérdida de reconstrucción / izif sobre val normal.
     - Calcula umbrales provisionales (p99.5 y p99.9 sobre residuos normales) para pruebas inmediatas.
     - Genera galería cualitativa de reconstrucción normal por waypoint (wp1..wp6).
     - Ejecuta benchmark de latencia GPU Nivel 3 (50 warm-up + torch.cuda.synchronize).
  3) Modo COMPLETO (cuando ya existan val/ y test/ con anomalías y máscaras manuales):
     - Calibración exacta de tau* en validación maximizando F1-Score a nivel de píxel.
     - Evaluación Nivel 1 en prueba retenida, métricas estratificadas y galería TP/FP/FN.
     - Opción --eval_checkpoint para evaluar luego un modelo ya entrenado sin reentrenar.
"""

import argparse
import copy
import csv
import json
import random
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler
from tqdm import tqdm

from config import ExperimentConfig
from dataset import (
    IMAGE_EXTENSIONS,
    FullFrameEvalDataset,
    PatchTrainingDataset,
    _find_matching_mask,
    collect_mvtec_splits,
    collect_temi_splits,
    compute_patch_grid,
    load_camera_calibration,
    preprocess_frame,
    rgb_patch_to_tensor,
)
from losses import SSIML1Loss, compute_gradient_penalty, izif_encoder_loss
from metrics import (
    benchmark_gpu_latency,
    calibrate_threshold_on_val,
    evaluate_heldout_test,
    infer_full_frame,
)
from models import ConvAutoencoder, FAnoGAN

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Carga consciente de metadata.csv para Temi Platform
# ---------------------------------------------------------------------------
def _locate_image_in_folder(
    folder: Path,
    filename: str,
    fallback_lookup: Optional[Dict[str, Path]] = None,
) -> Optional[Path]:
    for cand in (folder / filename, folder / "images" / filename, folder / "frames" / filename):
        if cand.is_file():
            return cand
    if fallback_lookup is not None:
        return fallback_lookup.get(Path(filename).name)
    return None


def _build_file_lookup(folder: Path) -> Dict[str, Path]:
    lookup: Dict[str, Path] = {}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            lookup.setdefault(p.name, p)
    return lookup


def load_normal_items_with_metadata(
    normal_dir: Path,
    metadata_csv: Optional[Path] = None,
    only_stabilized: bool = False,
    exclude_unreliable: bool = True,
    mode_filter: Optional[str] = None,
    min_lux: Optional[float] = None,
    max_lux: Optional[float] = None,
    deduplicate_bursts: bool = False,
    burst_window_ms: int = 2000,
    max_frames: Optional[int] = None,
) -> Tuple[List[dict], Dict[str, object]]:
    """
    Carga imágenes de train/normal/ aprovechando metadata.csv si existe.
    Si no existe metadata.csv, lista todas las imágenes de forma recursiva.
    """
    meta_path = metadata_csv if metadata_csv is not None else (normal_dir / "metadata.csv")
    items: List[dict] = []
    meta_summary: Dict[str, object] = {"has_metadata": meta_path.is_file(), "metadata_path": str(meta_path)}

    if not meta_path.is_file():
        imgs = sorted(
            p for p in normal_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not imgs:
            raise RuntimeError(f"No se encontraron imágenes en {normal_dir}")
        for idx, p in enumerate(imgs, start=1):
            items.append(
                {
                    "image": p,
                    "mask": None,
                    "label": 0,
                    "category": "normal",
                    "meta": {"frame_id": idx, "t_cap_ms": idx, "waypoint": "unknown", "source_folder": "unknown"},
                }
            )
        meta_summary["total_valid_frames"] = len(items)
        return items, meta_summary

    fallback_lookup: Optional[Dict[str, Path]] = None
    total_rows = 0
    skipped_nav = 0
    skipped_mode = 0
    skipped_lux = 0
    missing_img = 0

    with meta_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            nav_status = (row.get("nav_status") or "").strip()
            if only_stabilized and nav_status != "STATIC_STABILIZED":
                skipped_nav += 1
                continue
            if exclude_unreliable and "UNRELIABLE" in nav_status.upper():
                skipped_nav += 1
                continue

            mode = (row.get("mode") or "").strip()
            if mode_filter and mode != mode_filter:
                skipped_mode += 1
                continue

            lux_val: Optional[float] = None
            raw_lux = (row.get("lux") or "").strip()
            if raw_lux:
                try:
                    lux_val = float(raw_lux)
                except ValueError:
                    lux_val = None
            if min_lux is not None and (lux_val is None or lux_val < min_lux):
                skipped_lux += 1
                continue
            if max_lux is not None and (lux_val is None or lux_val > max_lux):
                skipped_lux += 1
                continue

            fname = (row.get("filename") or "").strip()
            img_path = _locate_image_in_folder(normal_dir, fname)
            if img_path is None:
                if fallback_lookup is None:
                    fallback_lookup = _build_file_lookup(normal_dir)
                img_path = _locate_image_in_folder(normal_dir, fname, fallback_lookup)

            if img_path is None:
                missing_img += 1
                continue

            t_cap_ms = int(row["t_cap_ms"]) if (row.get("t_cap_ms") or "").strip().isdigit() else total_rows
            items.append(
                {
                    "image": img_path,
                    "mask": None,
                    "label": 0,
                    "category": "normal",
                    "meta": {
                        "frame_id": row.get("frame_id", str(total_rows)),
                        "filename": fname,
                        "t_cap_ms": t_cap_ms,
                        "mode": mode,
                        "waypoint": (row.get("waypoint") or "unknown").strip(),
                        "x_r": float(row["x_r"]) if (row.get("x_r") or "").strip() else None,
                        "y_r": float(row["y_r"]) if (row.get("y_r") or "").strip() else None,
                        "theta_r": float(row["theta_r"]) if (row.get("theta_r") or "").strip() else None,
                        "nav_status": nav_status,
                        "lux": lux_val,
                        "ae_awb_locked": (row.get("ae_awb_locked") or "").strip().lower(),
                        "source_folder": (row.get("source_folder") or normal_dir.name).strip(),
                    },
                }
            )

    if not items:
        raise RuntimeError(f"Ninguna imagen válida quedó tras leer {meta_path} (revisa filtros y rutas).")

    # Ordenar cronológicamente por t_cap_ms
    items.sort(key=lambda it: it["meta"]["t_cap_ms"])

    # Deduplicación opcional de ráfagas (ej. 3 fotos seguidas en el mismo waypoint separadas por ~0.4s)
    bursts_removed = 0
    if deduplicate_bursts and len(items) > 1:
        deduped: List[dict] = []
        current_burst: List[dict] = [items[0]]
        for it in items[1:]:
            prev = current_burst[-1]
            same_wp = it["meta"]["waypoint"] == prev["meta"]["waypoint"]
            same_src = it["meta"]["source_folder"] == prev["meta"]["source_folder"]
            dt = abs(it["meta"]["t_cap_ms"] - prev["meta"]["t_cap_ms"])
            if same_wp and same_src and dt <= burst_window_ms:
                current_burst.append(it)
            else:
                # Preferir la última captura estabilizada de la ráfaga
                stabilized = [b for b in current_burst if b["meta"]["nav_status"] == "STATIC_STABILIZED"]
                deduped.append(stabilized[-1] if stabilized else current_burst[-1])
                bursts_removed += len(current_burst) - 1
                current_burst = [it]
        stabilized = [b for b in current_burst if b["meta"]["nav_status"] == "STATIC_STABILIZED"]
        deduped.append(stabilized[-1] if stabilized else current_burst[-1])
        bursts_removed += len(current_burst) - 1
        items = deduped

    # Submuestreo estratificado opcional por (source_folder, waypoint) preservando orden temporal
    if max_frames is not None and max_frames > 0 and len(items) > max_frames:
        groups: Dict[Tuple[str, str], List[dict]] = {}
        for it in items:
            key = (it["meta"]["source_folder"], it["meta"]["waypoint"])
            groups.setdefault(key, []).append(it)

        per_group_quota = max(1, max_frames // len(groups))
        selected: List[dict] = []
        leftovers: List[dict] = []
        for key in sorted(groups.keys()):
            g_items = groups[key]
            if len(g_items) <= per_group_quota:
                selected.extend(g_items)
            else:
                idxs = np.linspace(0, len(g_items) - 1, per_group_quota, dtype=int)
                idx_set = set(int(i) for i in idxs)
                for i, elem in enumerate(g_items):
                    if i in idx_set:
                        selected.append(elem)
                    else:
                        leftovers.append(elem)
        if len(selected) < max_frames and leftovers:
            need = max_frames - len(selected)
            extra_idxs = np.linspace(0, len(leftovers) - 1, min(need, len(leftovers)), dtype=int)
            selected.extend(leftovers[int(i)] for i in extra_idxs)
        selected.sort(key=lambda it: it["meta"]["t_cap_ms"])
        items = selected[:max_frames]

    lux_vals = [it["meta"]["lux"] for it in items if it["meta"]["lux"] is not None]
    meta_summary.update(
        {
            "total_csv_rows": total_rows,
            "total_valid_frames": len(items),
            "skipped_nav_status": skipped_nav,
            "skipped_mode": skipped_mode,
            "skipped_lux": skipped_lux,
            "missing_images": missing_img,
            "bursts_removed": bursts_removed,
            "by_source_folder": dict(Counter(it["meta"]["source_folder"] for it in items)),
            "by_waypoint": dict(sorted(Counter(it["meta"]["waypoint"] for it in items).items())),
            "by_nav_status": dict(Counter(it["meta"]["nav_status"] for it in items)),
            "by_mode": dict(Counter(it["meta"]["mode"] for it in items)),
            "lux_stats": {
                "min": float(np.min(lux_vals)),
                "median": float(np.median(lux_vals)),
                "max": float(np.max(lux_vals)),
            }
            if lux_vals
            else None,
            "ae_awb_locked_counts": dict(Counter(it["meta"]["ae_awb_locked"] for it in items)),
        }
    )
    return items, meta_summary


def split_normal_temporal_without_burst_leakage(
    items: List[dict],
    val_ratio: float = 0.15,
) -> Tuple[List[dict], List[dict]]:
    """
    Divide cronológicamente por sesión (source_folder) el último `val_ratio` de cada sesión
    como validación normal. Evita fuga temporal entre frames consecutivos de una misma ráfaga.
    """
    by_session: Dict[str, List[dict]] = {}
    for it in items:
        src = it.get("meta", {}).get("source_folder", "default")
        by_session.setdefault(src, []).append(it)

    train_items: List[dict] = []
    val_items: List[dict] = []
    for src, s_items in sorted(by_session.items()):
        s_items.sort(key=lambda it: it.get("meta", {}).get("t_cap_ms", 0))
        n_val = max(1, int(round(len(s_items) * val_ratio)))
        if len(s_items) - n_val < 1:
            train_items.extend(s_items)
        else:
            train_items.extend(s_items[:-n_val])
            val_items.extend(s_items[-n_val:])

    return train_items, val_items


def load_temi_eval_split(
    split_dir: Path,
    only_stabilized: bool = False,
    exclude_unreliable: bool = True,
    mode_filter: Optional[str] = None,
    min_lux: Optional[float] = None,
    max_lux: Optional[float] = None,
    deduplicate_bursts: bool = False,
    require_masks: bool = False,
) -> Tuple[List[dict], Dict[str, object]]:
    """
    Carga val/ o test/ aplicando los mismos filtros de metadata.csv y deduplicación de ráfagas
    tanto a normal/ como a anomalous/, con máscaras opcionales en masks/.
    """
    normal_dir = split_dir / "normal"
    anom_dir = split_dir / "anomalous"
    masks_dir = split_dir / "masks"

    normal_items, normal_summary = load_normal_items_with_metadata(
        normal_dir=normal_dir,
        only_stabilized=only_stabilized,
        exclude_unreliable=exclude_unreliable,
        mode_filter=mode_filter,
        min_lux=min_lux,
        max_lux=max_lux,
        deduplicate_bursts=deduplicate_bursts,
    )
    for it in normal_items:
        it["has_mask"] = False

    anom_items, anom_summary = load_normal_items_with_metadata(
        normal_dir=anom_dir,
        only_stabilized=only_stabilized,
        exclude_unreliable=exclude_unreliable,
        mode_filter=mode_filter,
        min_lux=min_lux,
        max_lux=max_lux,
        deduplicate_bursts=deduplicate_bursts,
    )
    for it in anom_items:
        p = it["image"]
        mask_p = _find_matching_mask(p, anom_dir, masks_dir, required=require_masks)
        rel_parent = p.relative_to(anom_dir).parent
        category = str(rel_parent) if str(rel_parent) != "." else "anomalous"
        it["mask"] = mask_p
        it["has_mask"] = mask_p is not None
        it["label"] = 1
        it["category"] = category

    combined = normal_items + anom_items
    summary: Dict[str, object] = {
        "split": split_dir.name,
        "normal_frames": len(normal_items),
        "anomalous_frames": len(anom_items),
        "total_frames": len(combined),
        "has_pixel_masks": any(it["has_mask"] for it in anom_items),
        "normal_summary": normal_summary,
        "anomalous_summary": anom_summary,
    }
    return combined, summary


def detect_has_labeled_val_test(data_root: Path) -> Tuple[bool, bool]:
    val_anom = data_root / "val" / "anomalous"
    test_anom = data_root / "test" / "anomalous"
    has_val = val_anom.is_dir() and any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in val_anom.rglob("*")
    )
    has_test = test_anom.is_dir() and any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in test_anom.rglob("*")
    )
    return has_val, has_test


# ---------------------------------------------------------------------------
# Dataset de parches rápido con caché LRU acotada (ideal para >600 frames 1080p)
# ---------------------------------------------------------------------------
class FastPatchTrainingDataset(Dataset):
    """
    Extrae parches 256x256 con 20% de solapamiento sin saturar RAM ni releer
    el mismo JPEG 60 veces por época (usa caché LRU por worker).
    """

    def __init__(
        self,
        items: List[dict],
        patch_size: int = 256,
        overlap: float = 0.20,
        calib: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
        max_cache_images: int = 128,
    ):
        self.items = items
        self.patch_size = patch_size
        self.overlap = overlap
        self.calib = calib
        self.roi_bbox = roi_bbox
        self.max_cache_images = max_cache_images
        self._cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

        # Leer dimensiones de la primera imagen (asume resolución uniforme, valida al vuelo si difiere)
        first_bgr = cv2.imread(str(items[0]["image"]), cv2.IMREAD_COLOR)
        if first_bgr is None:
            raise IOError(f"No se pudo leer la imagen: {items[0]['image']}")
        first_rgb = preprocess_frame(first_bgr, self.calib, self.roi_bbox)
        h, w = first_rgb.shape[:2]
        self.frame_hw = (h, w)
        grid = compute_patch_grid(h, w, patch_size=self.patch_size, overlap=self.overlap)
        self.grid = grid
        self.n_patches_per_frame = len(grid)

    def __len__(self) -> int:
        return len(self.items) * self.n_patches_per_frame

    def _get_image(self, img_idx: int) -> np.ndarray:
        if img_idx in self._cache:
            self._cache.move_to_end(img_idx)
            return self._cache[img_idx]

        img_bgr = cv2.imread(str(self.items[img_idx]["image"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise IOError(f"No se pudo leer la imagen: {self.items[img_idx]['image']}")
        img_rgb = preprocess_frame(img_bgr, self.calib, self.roi_bbox)
        if img_rgb.shape[:2] != self.frame_hw:
            img_rgb = cv2.resize(img_rgb, (self.frame_hw[1], self.frame_hw[0]), interpolation=cv2.INTER_AREA)

        self._cache[img_idx] = img_rgb
        if len(self._cache) > self.max_cache_images:
            self._cache.popitem(last=False)
        return img_rgb

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_idx = idx // self.n_patches_per_frame
        patch_idx = idx % self.n_patches_per_frame
        y, x = self.grid[patch_idx]
        img_rgb = self._get_image(img_idx)
        patch = img_rgb[y : y + self.patch_size, x : x + self.patch_size]
        return rgb_patch_to_tensor(patch)


# ---------------------------------------------------------------------------
# Evaluación sobre validación SOLO NORMAL (cuando aún no existen anomalías)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_normal_validation(
    model: torch.nn.Module,
    val_items: List[dict],
    cfg: ExperimentConfig,
    calib: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    criterion_convae: Optional[SSIML1Loss] = None,
    max_eval_frames: Optional[int] = None,
    compute_provisional_thresholds: bool = False,
    gallery_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """
    Evalúa reconstrucción sobre fotogramas normales de validación:
      - Calcula pérdida media de validación (SSIM+L1 para Conv-AE; izif para f-AnoGAN) para parada temprana.
      - Si compute_provisional_thresholds=True, estima umbrales provisionales (p99.5, p99.9)
        y guarda galería de reconstrucción por waypoint (wp1..wp6).
    """
    model.eval()
    device = cfg.device

    if max_eval_frames is not None and len(val_items) > max_eval_frames:
        idxs = np.linspace(0, len(val_items) - 1, max_eval_frames, dtype=int)
        subset = [val_items[int(i)] for i in idxs]
    else:
        subset = val_items

    patch_losses: List[float] = []
    image_p99_scores: List[float] = []
    pixel_hist = np.zeros(cfg.threshold_hist_bins, dtype=np.int64)
    bin_edges = np.linspace(0.0, 1.0, cfg.threshold_hist_bins + 1, dtype=np.float64)

    saved_waypoints = set()

    for item in subset:
        img_bgr = cv2.imread(str(item["image"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        img_rgb = preprocess_frame(img_bgr, calib, cfg.roi_bbox)
        h, w = img_rgb.shape[:2]
        grid = compute_patch_grid(h, w, patch_size=cfg.patch_size, overlap=cfg.patch_overlap)

        # Calcular pérdida exacta por lotes de parches
        for start in range(0, len(grid), cfg.batch_size):
            coords = grid[start : start + cfg.batch_size]
            x_batch = torch.stack(
                [rgb_patch_to_tensor(img_rgb[y : y + cfg.patch_size, x : x + cfg.patch_size]) for (y, x) in coords],
                dim=0,
            ).to(device, non_blocking=True)

            if isinstance(model, FAnoGAN):
                z_hat = model.encoder(x_batch)
                x_hat = model.generator(z_hat)
                loss_val, _, _ = izif_encoder_loss(x_batch, x_hat, model.discriminator, kappa=cfg.fanogan_kappa)
            else:
                x_hat = model(x_batch)
                assert criterion_convae is not None
                loss_val = criterion_convae(x_batch, x_hat)
            patch_losses.append(float(loss_val.item()))

        if compute_provisional_thresholds or gallery_dir is not None:
            out = infer_full_frame(
                model=model,
                img_rgb=img_rgb,
                patch_size=cfg.patch_size,
                overlap=cfg.patch_overlap,
                batch_size=cfg.batch_size,
                device=device,
                image_score_percentile=cfg.image_score_percentile,
            )
            res_map = out["residual_full"]
            image_p99_scores.append(float(out["image_score"]))

            counts, _ = np.histogram(np.clip(res_map.ravel(), 0.0, 1.0), bins=bin_edges)
            pixel_hist += counts

            if gallery_dir is not None:
                meta = item.get("meta", {})
                wp = meta.get("waypoint", "unknown")
                if wp not in saved_waypoints and len(saved_waypoints) < 6:
                    saved_waypoints.add(wp)
                    _save_normal_recon_panel(
                        save_path=gallery_dir / f"normal_val_{wp}_{Path(item['image']).stem}.png",
                        img_rgb=img_rgb,
                        recon_01=out["recon_full"],
                        residual_map=res_map,
                        meta=meta,
                        score_p99=float(out["image_score"]),
                    )

    result: Dict[str, object] = {
        "val_normal_loss": float(np.mean(patch_losses)) if patch_losses else float("inf"),
        "val_frames_evaluated": len(subset),
        "tau_calibrated_with_anomalies": False,
    }

    if compute_provisional_thresholds and pixel_hist.sum() > 0:
        cdf = np.cumsum(pixel_hist) / float(pixel_hist.sum())

        def _quantile(q: float) -> float:
            idx = int(np.searchsorted(cdf, q))
            idx = min(idx, cfg.threshold_hist_bins)
            return float(bin_edges[idx])

        tau_p995 = _quantile(0.995)
        tau_p999 = _quantile(0.999)
        result.update(
            {
                "tau_star": tau_p999,  # Umbral provisional conservador (0.1% falsos positivos píxel en normales)
                "tau_provisional_p95": _quantile(0.95),
                "tau_provisional_p99": _quantile(0.99),
                "tau_provisional_p995": tau_p995,
                "tau_provisional_p999": tau_p999,
                "normal_img_p99_median": float(np.median(image_p99_scores)),
                "normal_img_p99_p95": float(np.percentile(image_p99_scores, 95)),
            }
        )

    return result


def _save_normal_recon_panel(
    save_path: Path,
    img_rgb: np.ndarray,
    recon_01: np.ndarray,
    residual_map: np.ndarray,
    meta: dict,
    score_p99: float,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].imshow(img_rgb)
    axes[0].set_title("1. Original (Normal)")

    axes[1].imshow(np.clip(recon_01, 0.0, 1.0))
    axes[1].set_title("2. Reconstrucción")

    im = axes[2].imshow(residual_map, cmap="inferno", vmin=0.0, vmax=max(0.20, float(residual_map.max())))
    axes[2].set_title("3. Mapa de Residuo R(u,v)")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.axis("off")

    wp = meta.get("waypoint", "?")
    lux = meta.get("lux", "?")
    xr = meta.get("x_r", None)
    yr = meta.get("y_r", None)
    pose_str = f"pose=({xr:.2f}, {yr:.2f})" if (xr is not None and yr is not None) else ""
    fig.suptitle(f"Validación Normal | {wp} | lux={lux} | {pose_str} | score_p99={score_p99:.4f}", fontsize=11)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Helpers de DataLoader (con límite opcional de parches por época)
# ---------------------------------------------------------------------------
def build_train_loader(
    train_dataset: Dataset,
    cfg: ExperimentConfig,
    seed: int,
    epoch: int,
    max_patches_per_epoch: Optional[int],
) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed * 1000 + epoch)

    if max_patches_per_epoch is not None and max_patches_per_epoch > 0 and len(train_dataset) > max_patches_per_epoch:
        sampler = RandomSampler(
            train_dataset,
            replacement=False,
            num_samples=max_patches_per_epoch,
            generator=gen,
        )
        return DataLoader(
            train_dataset,
            batch_size=cfg.batch_size,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=cfg.device.startswith("cuda"),
            drop_last=max_patches_per_epoch >= cfg.batch_size,
        )

    return DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.device.startswith("cuda"),
        drop_last=len(train_dataset) >= cfg.batch_size,
        generator=gen,
    )


# ---------------------------------------------------------------------------
# Selección de mejor modelo en validación etiquetada (con o sin máscaras GT)
# ---------------------------------------------------------------------------
def _is_lex_improved(
    cur: Tuple[float, float, float],
    best: Tuple[float, float, float],
    tol: float = 1e-4,
) -> bool:
    for c, b in zip(cur, best):
        if np.isnan(c) or np.isnan(b):
            continue
        if c > b + tol:
            return True
        if c < b - tol:
            return False
    return False


def _update_labeled_val_selection(
    val_stats: Dict[str, object],
    best_score: float,
    best_val_stats: Dict[str, object],
) -> Tuple[bool, float]:
    """
    Evalúa si la época actual mejora en validación etiquetada:
      - Con máscaras GT: maximiza pixel_auprc.
      - Sin máscaras GT: orden lexicográfico (val_image_auroc, val_image_auprc, -val_normal_residual_mean)
        con tolerancia 1e-4 para seguir refinando la reconstrucción normal incluso si AUROC satura en 1.0.
    """
    has_px = bool(val_stats.get("has_pixel_masks", False))
    px_auprc = float(val_stats.get("pixel_auprc", float("nan")))
    if has_px and not np.isnan(px_auprc):
        if px_auprc > best_score:
            return True, px_auprc
        return False, best_score

    if not best_val_stats:
        return True, float(val_stats.get("val_image_auroc", 0.0))

    cur_tuple = (
        float(val_stats.get("val_image_auroc", float("nan"))),
        float(val_stats.get("val_image_auprc", float("nan"))),
        -float(val_stats.get("val_normal_residual_mean", float("nan"))),
    )
    best_tuple = (
        float(best_val_stats.get("val_image_auroc", float("nan"))),
        float(best_val_stats.get("val_image_auprc", float("nan"))),
        -float(best_val_stats.get("val_normal_residual_mean", float("nan"))),
    )
    improved = _is_lex_improved(cur_tuple, best_tuple, tol=1e-4)
    new_best_score = float(val_stats.get("val_image_auroc", best_score)) if improved else best_score
    return improved, new_best_score


# ---------------------------------------------------------------------------
# Entrenamiento Nivel A: Baseline Conv-AE
# ---------------------------------------------------------------------------
def train_conv_ae(
    train_dataset: Dataset,
    val_labeled_dataset: Optional[FullFrameEvalDataset],
    val_normal_items: List[dict],
    cfg: ExperimentConfig,
    calib: Optional[Tuple[np.ndarray, np.ndarray]],
    run_dir: Path,
    seed: int,
    max_patches_per_epoch: Optional[int],
    val_max_frames: int,
    meta_summary: Dict[str, object],
) -> Tuple[ConvAutoencoder, Dict[str, object]]:
    device = cfg.device
    model = ConvAutoencoder(in_channels=3, z_dim=cfg.convae_z_dim).to(device)
    criterion = SSIML1Loss(ssim_weight=cfg.convae_ssim_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.convae_lr)

    has_anomalous_val = val_labeled_dataset is not None
    best_score = -1.0 if has_anomalous_val else float("inf")
    best_state = None
    best_val_stats: Dict[str, object] = {}
    epochs_no_improve = 0

    for epoch in range(1, cfg.convae_epochs + 1):
        model.train()
        train_loader = build_train_loader(train_dataset, cfg, seed, epoch, max_patches_per_epoch)
        running_loss = 0.0
        n_batches = 0

        for x_batch in tqdm(train_loader, desc=f"[Conv-AE] Epoch {epoch}/{cfg.convae_epochs}", leave=False):
            x_batch = x_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            x_hat = model(x_batch)
            loss = criterion(x_batch, x_hat)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        avg_train_loss = running_loss / max(1, n_batches)

        if epoch % 5 == 0 or epoch == cfg.convae_epochs:
            if has_anomalous_val:
                assert val_labeled_dataset is not None
                val_stats = calibrate_threshold_on_val(
                    model=model,
                    val_dataset=val_labeled_dataset,
                    patch_size=cfg.patch_size,
                    overlap=cfg.patch_overlap,
                    batch_size=cfg.batch_size,
                    device=device,
                    num_bins=cfg.threshold_hist_bins,
                    image_score_percentile=cfg.image_score_percentile,
                )
                if val_stats.get("has_pixel_masks", False):
                    val_metric = float(val_stats["pixel_auprc"])
                    print(
                        f"  [Conv-AE Ep {epoch:03d}] train_loss={avg_train_loss:.5f} | "
                        f"val_img_AUROC={val_stats['val_image_auroc']:.4f} | "
                        f"val_px_AUPRC={val_metric:.4f} | val_best_F1={val_stats['val_best_f1']:.4f} | "
                        f"tau*={val_stats['tau_star']:.4f}"
                    )
                else:
                    print(
                        f"  [Conv-AE Ep {epoch:03d}] train_loss={avg_train_loss:.5f} | "
                        f"val_img_AUROC={val_stats['val_image_auroc']:.4f} | "
                        f"val_img_AUPRC={val_stats['val_image_auprc']:.4f} | "
                        f"val_img_F1={val_stats['val_image_best_f1']:.4f} | "
                        f"tau_img*={val_stats['tau_img_star']:.4f} | "
                        f"val_norm_res={val_stats['val_normal_residual_mean']:.5f}"
                    )
                improved, best_score = _update_labeled_val_selection(val_stats, best_score, best_val_stats)
            else:
                val_stats = evaluate_normal_validation(
                    model=model,
                    val_items=val_normal_items,
                    cfg=cfg,
                    calib=calib,
                    criterion_convae=criterion,
                    max_eval_frames=val_max_frames,
                    compute_provisional_thresholds=False,
                )
                val_loss = float(val_stats["val_normal_loss"])
                print(
                    f"  [Conv-AE Ep {epoch:03d}] train_loss={avg_train_loss:.5f} | "
                    f"val_normal_loss={val_loss:.5f} (sin anomalías aún)"
                )
                improved = val_loss < best_score
                if improved:
                    best_score = val_loss

            if improved:
                best_state = copy.deepcopy(model.state_dict())
                best_val_stats = val_stats
                epochs_no_improve = 0
            else:
                epochs_no_improve += 5
                if epochs_no_improve >= cfg.convae_patience:
                    print(f"  [Conv-AE] Parada temprana activada en época {epoch}.")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)

    if not has_anomalous_val:
        best_val_stats = evaluate_normal_validation(
            model=model,
            val_items=val_normal_items,
            cfg=cfg,
            calib=calib,
            criterion_convae=criterion,
            max_eval_frames=max(val_max_frames, 80),
            compute_provisional_thresholds=True,
            gallery_dir=run_dir / "normal_val_gallery",
        )
    elif not best_val_stats:
        assert val_labeled_dataset is not None
        best_val_stats = calibrate_threshold_on_val(
            model=model,
            val_dataset=val_labeled_dataset,
            patch_size=cfg.patch_size,
            overlap=cfg.patch_overlap,
            batch_size=cfg.batch_size,
            device=device,
            num_bins=cfg.threshold_hist_bins,
            image_score_percentile=cfg.image_score_percentile,
        )

    ckpt_path = run_dir / "best_conv_ae.pt"
    torch.save(
        {
            "model_type": "conv_ae",
            "state_dict": model.state_dict(),
            "tau_star": float(best_val_stats.get("tau_star", 0.15)),
            "tau_img_star": float(best_val_stats["tau_img_star"]) if "tau_img_star" in best_val_stats else None,
            "has_pixel_masks": bool(best_val_stats.get("has_pixel_masks", False)),
            "tau_calibrated_with_anomalies": bool(best_val_stats.get("tau_calibrated_with_anomalies", False)),
            "val_stats": best_val_stats,
            "patch_size": cfg.patch_size,
            "patch_overlap": cfg.patch_overlap,
            "z_dim": cfg.convae_z_dim,
            "metadata_summary": meta_summary,
        },
        ckpt_path,
    )
    print(f"  [Conv-AE] Checkpoint guardado en: {ckpt_path}")
    return model, best_val_stats


# ---------------------------------------------------------------------------
# Entrenamiento Nivel B: f-AnoGAN (Fase 1 WGAN-GP + Fase 2 Encoder izif)
# ---------------------------------------------------------------------------
def train_f_anogan(
    train_dataset: Dataset,
    val_labeled_dataset: Optional[FullFrameEvalDataset],
    val_normal_items: List[dict],
    cfg: ExperimentConfig,
    calib: Optional[Tuple[np.ndarray, np.ndarray]],
    run_dir: Path,
    seed: int,
    max_patches_per_epoch: Optional[int],
    val_max_frames: int,
    meta_summary: Dict[str, object],
) -> Tuple[FAnoGAN, Dict[str, object]]:
    device = cfg.device
    model = FAnoGAN(z_dim=cfg.fanogan_z_dim, kappa=cfg.fanogan_kappa).to(device)

    # ---- Fase 1: Entrenamiento WGAN-GP (100 épocas, lr=2e-4) ----
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=cfg.fanogan_lr, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=cfg.fanogan_lr, betas=(0.0, 0.9))

    print(f"  [f-AnoGAN] Fase 1/2: Entrenando WGAN-GP ({cfg.fanogan_wgan_epochs} épocas)...")
    for epoch in range(1, cfg.fanogan_wgan_epochs + 1):
        model.generator.train()
        model.discriminator.train()
        train_loader = build_train_loader(train_dataset, cfg, seed, epoch, max_patches_per_epoch)
        d_losses: List[float] = []
        g_losses: List[float] = []

        for step, real_x in enumerate(
            tqdm(train_loader, desc=f"[WGAN-GP] Epoch {epoch}/{cfg.fanogan_wgan_epochs}", leave=False)
        ):
            real_x = real_x.to(device, non_blocking=True)
            bsz = real_x.size(0)

            opt_d.zero_grad(set_to_none=True)
            z = torch.randn(bsz, cfg.fanogan_z_dim, device=device)
            fake_x = model.generator(z).detach()
            gp = compute_gradient_penalty(model.discriminator, real_x, fake_x)
            loss_d = (
                -model.discriminator(real_x).mean()
                + model.discriminator(fake_x).mean()
                + cfg.fanogan_lambda_gp * gp
            )
            loss_d.backward()
            opt_d.step()
            d_losses.append(float(loss_d.item()))

            if (step + 1) % cfg.fanogan_n_critic == 0:
                opt_g.zero_grad(set_to_none=True)
                z_gen = torch.randn(bsz, cfg.fanogan_z_dim, device=device)
                gen_x = model.generator(z_gen)
                loss_g = -model.discriminator(gen_x).mean()
                loss_g.backward()
                opt_g.step()
                g_losses.append(float(loss_g.item()))

        if epoch % 10 == 0 or epoch == cfg.fanogan_wgan_epochs:
            print(
                f"  [WGAN-GP Ep {epoch:03d}] loss_D={np.mean(d_losses):.4f} | "
                f"loss_G={np.mean(g_losses) if g_losses else 0.0:.4f}"
            )

    # Guardar checkpoint intermedio de WGAN-GP por seguridad
    torch.save(
        {"generator": model.generator.state_dict(), "discriminator": model.discriminator.state_dict()},
        run_dir / "wgan_gp_stage1.pt",
    )

    # Congelar Generador y Discriminador antes de entrenar el Encoder izif
    model.generator.eval()
    model.discriminator.eval()
    for p in model.generator.parameters():
        p.requires_grad_(False)
    for p in model.discriminator.parameters():
        p.requires_grad_(False)

    # ---- Fase 2: Entrenamiento Encoder rápido izif (50 épocas, lr=2e-4) ----
    opt_e = torch.optim.Adam(model.encoder.parameters(), lr=cfg.fanogan_lr, betas=(0.5, 0.999))
    has_anomalous_val = val_labeled_dataset is not None
    best_score = -1.0 if has_anomalous_val else float("inf")
    best_enc_state = None
    best_val_stats: Dict[str, object] = {}
    epochs_no_improve = 0

    print(f"  [f-AnoGAN] Fase 2/2: Entrenando Encoder izif ({cfg.fanogan_encoder_epochs} épocas)...")
    for epoch in range(1, cfg.fanogan_encoder_epochs + 1):
        model.encoder.train()
        train_loader = build_train_loader(train_dataset, cfg, seed + 50, epoch, max_patches_per_epoch)
        e_losses: List[float] = []
        img_losses: List[float] = []
        feat_losses: List[float] = []

        for real_x in tqdm(train_loader, desc=f"[izif-Enc] Epoch {epoch}/{cfg.fanogan_encoder_epochs}", leave=False):
            real_x = real_x.to(device, non_blocking=True)
            opt_e.zero_grad(set_to_none=True)
            z_hat = model.encoder(real_x)
            x_hat = model.generator(z_hat)
            loss_e, l_img, l_feat = izif_encoder_loss(
                real_x, x_hat, model.discriminator, kappa=cfg.fanogan_kappa
            )
            loss_e.backward()
            opt_e.step()

            e_losses.append(float(loss_e.item()))
            img_losses.append(float(l_img.item()))
            feat_losses.append(float(l_feat.item()))

        if epoch % 5 == 0 or epoch == cfg.fanogan_encoder_epochs:
            if has_anomalous_val:
                assert val_labeled_dataset is not None
                val_stats = calibrate_threshold_on_val(
                    model=model,
                    val_dataset=val_labeled_dataset,
                    patch_size=cfg.patch_size,
                    overlap=cfg.patch_overlap,
                    batch_size=cfg.batch_size,
                    device=device,
                    num_bins=cfg.threshold_hist_bins,
                    image_score_percentile=cfg.image_score_percentile,
                )
                if val_stats.get("has_pixel_masks", False):
                    val_metric = float(val_stats["pixel_auprc"])
                    print(
                        f"  [izif-Enc Ep {epoch:03d}] loss_E={np.mean(e_losses):.5f} "
                        f"(img={np.mean(img_losses):.5f}, feat={np.mean(feat_losses):.5f}) | "
                        f"val_img_AUROC={val_stats['val_image_auroc']:.4f} | "
                        f"val_px_AUPRC={val_metric:.4f} | val_best_F1={val_stats['val_best_f1']:.4f} | "
                        f"tau*={val_stats['tau_star']:.4f}"
                    )
                else:
                    izif_str = (
                        f" | val_izif_AUROC={val_stats['val_image_auroc_izif']:.4f}"
                        if "val_image_auroc_izif" in val_stats
                        else ""
                    )
                    print(
                        f"  [izif-Enc Ep {epoch:03d}] loss_E={np.mean(e_losses):.5f} "
                        f"(img={np.mean(img_losses):.5f}, feat={np.mean(feat_losses):.5f}) | "
                        f"val_img_AUROC={val_stats['val_image_auroc']:.4f} | "
                        f"val_img_AUPRC={val_stats['val_image_auprc']:.4f} | "
                        f"val_img_F1={val_stats['val_image_best_f1']:.4f} | "
                        f"tau_img*={val_stats['tau_img_star']:.4f} | "
                        f"val_norm_res={val_stats['val_normal_residual_mean']:.5f}{izif_str}"
                    )
                improved, best_score = _update_labeled_val_selection(val_stats, best_score, best_val_stats)
            else:
                val_stats = evaluate_normal_validation(
                    model=model,
                    val_items=val_normal_items,
                    cfg=cfg,
                    calib=calib,
                    max_eval_frames=val_max_frames,
                    compute_provisional_thresholds=False,
                )
                val_loss = float(val_stats["val_normal_loss"])
                print(
                    f"  [izif-Enc Ep {epoch:03d}] loss_E={np.mean(e_losses):.5f} "
                    f"(img={np.mean(img_losses):.5f}, feat={np.mean(feat_losses):.5f}) | "
                    f"val_normal_izif={val_loss:.5f} (sin anomalías aún)"
                )
                improved = val_loss < best_score
                if improved:
                    best_score = val_loss

            if improved:
                best_enc_state = copy.deepcopy(model.encoder.state_dict())
                best_val_stats = val_stats
                epochs_no_improve = 0
            else:
                epochs_no_improve += 5
                if epochs_no_improve >= cfg.fanogan_encoder_patience:
                    print(f"  [izif-Enc] Parada temprana activada en época {epoch}.")
                    break

    if best_enc_state is not None:
        model.encoder.load_state_dict(best_enc_state)

    if not has_anomalous_val:
        best_val_stats = evaluate_normal_validation(
            model=model,
            val_items=val_normal_items,
            cfg=cfg,
            calib=calib,
            max_eval_frames=max(val_max_frames, 80),
            compute_provisional_thresholds=True,
            gallery_dir=run_dir / "normal_val_gallery",
        )
    elif not best_val_stats:
        assert val_labeled_dataset is not None
        best_val_stats = calibrate_threshold_on_val(
            model=model,
            val_dataset=val_labeled_dataset,
            patch_size=cfg.patch_size,
            overlap=cfg.patch_overlap,
            batch_size=cfg.batch_size,
            device=device,
            num_bins=cfg.threshold_hist_bins,
            image_score_percentile=cfg.image_score_percentile,
        )

    ckpt_path = run_dir / "best_f_anogan.pt"
    torch.save(
        {
            "model_type": "f_anogan",
            "state_dict": model.state_dict(),
            "tau_star": float(best_val_stats.get("tau_star", 0.15)),
            "tau_img_star": float(best_val_stats["tau_img_star"]) if "tau_img_star" in best_val_stats else None,
            "tau_izif_star": float(best_val_stats["tau_izif_star"]) if "tau_izif_star" in best_val_stats else None,
            "has_pixel_masks": bool(best_val_stats.get("has_pixel_masks", False)),
            "tau_calibrated_with_anomalies": bool(best_val_stats.get("tau_calibrated_with_anomalies", False)),
            "val_stats": best_val_stats,
            "patch_size": cfg.patch_size,
            "patch_overlap": cfg.patch_overlap,
            "z_dim": cfg.fanogan_z_dim,
            "kappa": cfg.fanogan_kappa,
            "metadata_summary": meta_summary,
        },
        ckpt_path,
    )
    print(f"  [f-AnoGAN] Checkpoint guardado en: {ckpt_path}")
    return model, best_val_stats


# ---------------------------------------------------------------------------
# Agregación multi-semilla (media ± desviación estándar)
# ---------------------------------------------------------------------------
def aggregate_seed_results(seed_runs: List[Dict[str, object]], has_test: bool) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}

    if has_test:
        scalar_keys = [
            "image_auroc",
            "image_auprc",
            "image_f1",
            "image_precision",
            "image_recall",
            "image_specificity_by_score",
            "image_specificity_normal",
            "pixel_auroc",
            "pixel_auprc",
            "pixel_f1",
            "pixel_precision",
            "pixel_recall",
            "pixel_iou",
            "normal_fpr_px",
            "tau_star",
            "tau_img_star",
        ]
        if all("image_auroc_izif" in r["test_metrics"] for r in seed_runs if r["test_metrics"]):
            scalar_keys.extend(
                ["image_auroc_izif", "image_auprc_izif", "image_f1_izif", "tau_izif_star"]
            )

        for k in scalar_keys:
            vals = [
                float(r["test_metrics"][k])
                for r in seed_runs
                if r.get("test_metrics") and k in r["test_metrics"] and not np.isnan(float(r["test_metrics"][k]))
            ]
            if vals:
                summary[k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                }
    else:
        for k in ("val_normal_loss", "tau_provisional_p995", "tau_provisional_p999", "normal_img_p99_median", "normal_img_p99_p95"):
            vals = [float(r["val_stats"][k]) for r in seed_runs if k in r["val_stats"]]
            if vals:
                summary[k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
                }

    for lk in ("single_patch_median_ms", "single_patch_p95_ms", "full_frame_median_ms", "full_frame_p95_ms", "full_frame_fps"):
        vals = [float(r["latency_benchmark"][lk]) for r in seed_runs]
        summary[f"gpu_{lk}"] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0),
        }
    return summary


def print_comparison_table(all_summaries: Dict[str, Dict[str, Dict[str, float]]], has_test: bool) -> None:
    print("\n" + "=" * 88)
    mode_txt = "PRUEBA RETENIDA" if has_test else "ENTRENAMIENTO SOLO NORMALES (sin val/test anómalo aún)"
    print(f"RESUMEN COMPARATIVO - {mode_txt} (Media ± DE)")
    print("=" * 88)

    if has_test:
        metrics_to_show = [
            ("image_auroc", "Image AUROC (meta >= 0.85)"),
            ("image_auprc", "Image AUPRC"),
            ("image_f1", "Image F1-Score (τ_img* val)"),
            ("image_precision", "Image Precisión"),
            ("image_recall", "Image Recall"),
            ("image_specificity_by_score", "Image Especificidad (τ_img* val)"),
            ("image_specificity_normal", "Especificidad Mapa Píxel (normales)"),
            ("image_auroc_izif", "Image AUROC (izif)"),
            ("image_auprc_izif", "Image AUPRC (izif)"),
            ("image_f1_izif", "Image F1-Score (izif)"),
            ("pixel_auroc", "Pixel AUROC"),
            ("pixel_auprc", "Pixel AUPRC"),
            ("pixel_f1", "Pixel F1-Score (τ* val, ≥25px)"),
            ("pixel_iou", "Pixel IoU"),
            ("normal_fpr_px", "FPR Píxel (normales)"),
            ("gpu_full_frame_median_ms", "Latencia GPU Frame Mediana (ms)"),
            ("gpu_full_frame_p95_ms", "Latencia GPU Frame P95 (ms)"),
            ("gpu_full_frame_fps", "GPU FPS Efectivos (Frame)"),
        ]
    else:
        metrics_to_show = [
            ("val_normal_loss", "Pérdida Val Normal (menor=mejor)"),
            ("tau_provisional_p995", "τ* Provisional P99.5 (píxel)"),
            ("tau_provisional_p999", "τ* Provisional P99.9 (píxel)"),
            ("normal_img_p99_median", "Score P99 Normal Mediana"),
            ("normal_img_p99_p95", "Score P99 Normal P95"),
            ("gpu_full_frame_median_ms", "Latencia GPU Frame Mediana (ms)"),
            ("gpu_full_frame_p95_ms", "Latencia GPU Frame P95 (ms)"),
            ("gpu_full_frame_fps", "GPU FPS Efectivos (Frame)"),
        ]

    header = f"{'Métrica':<38}" + "".join(f"{m:>24}" for m in all_summaries.keys())
    print(header)
    print("-" * len(header))
    for key, label in metrics_to_show:
        row = f"{label:<38}"
        for _, summ in all_summaries.items():
            if key in summ:
                row += f"{summ[key]['mean']:>12.4f} ± {summ[key]['std']:<9.4f}"
            else:
                row += f"{'N/A':>24}"
        print(row)
    print("=" * 88 + "\n")


# ---------------------------------------------------------------------------
# Evaluación diferida de un checkpoint ya entrenado cuando ya existan val/ y test/
# ---------------------------------------------------------------------------
def evaluate_saved_checkpoint(
    ckpt_path: Path,
    cfg: ExperimentConfig,
    val_dataset: FullFrameEvalDataset,
    test_dataset: FullFrameEvalDataset,
    out_dir: Path,
) -> None:
    ckpt = torch.load(ckpt_path, map_location=cfg.device)
    model_type = ckpt["model_type"]
    if model_type == "conv_ae":
        model: torch.nn.Module = ConvAutoencoder(in_channels=3, z_dim=ckpt.get("z_dim", cfg.convae_z_dim)).to(cfg.device)
    else:
        model = FAnoGAN(z_dim=ckpt.get("z_dim", cfg.fanogan_z_dim), kappa=ckpt.get("kappa", cfg.fanogan_kappa)).to(cfg.device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print(f"Calibrando umbral tau* en validación para checkpoint: {ckpt_path}")
    val_stats = calibrate_threshold_on_val(
        model=model,
        val_dataset=val_dataset,
        patch_size=cfg.patch_size,
        overlap=cfg.patch_overlap,
        batch_size=cfg.batch_size,
        device=cfg.device,
        num_bins=cfg.threshold_hist_bins,
        image_score_percentile=cfg.image_score_percentile,
    )
    if val_stats.get("has_pixel_masks", False):
        print(f"  tau* calibrado = {val_stats['tau_star']:.4f} | val_best_F1 = {val_stats['val_best_f1']:.4f}")
    else:
        print(
            f"  tau_img* calibrado = {val_stats['tau_img_star']:.4f} | "
            f"val_img_F1 = {val_stats['val_image_best_f1']:.4f} | "
            f"tau_px (prov p99.9) = {val_stats['tau_star']:.4f}"
        )

    test_metrics = evaluate_heldout_test(
        model=model,
        test_dataset=test_dataset,
        tau_star=val_stats["tau_star"],
        patch_size=cfg.patch_size,
        overlap=cfg.patch_overlap,
        batch_size=cfg.batch_size,
        device=cfg.device,
        min_area_px=cfg.min_connected_area_px,
        num_bins=cfg.threshold_hist_bins,
        image_score_percentile=cfg.image_score_percentile,
        gallery_dir=out_dir / "qualitative_gallery",
        gallery_max_per_case=cfg.gallery_max_per_case,
        tau_img_star=val_stats.get("tau_img_star"),
        tau_izif_star=val_stats.get("tau_izif_star"),
    )
    sample_hw = test_dataset[0]["image_rgb"].shape[:2] if len(test_dataset) > 0 else cfg.benchmark_frame_hw
    latency = benchmark_gpu_latency(
        model=model,
        patch_size=cfg.patch_size,
        overlap=cfg.patch_overlap,
        frame_hw=sample_hw,
        warmup_iters=cfg.benchmark_warmup_iters,
        timed_iters=cfg.benchmark_timed_iters,
        device=cfg.device,
    )

    # Guardar checkpoint actualizado con umbrales calibrados
    ckpt["tau_star"] = float(val_stats["tau_star"])
    ckpt["tau_img_star"] = float(val_stats["tau_img_star"]) if "tau_img_star" in val_stats else None
    ckpt["tau_izif_star"] = float(val_stats["tau_izif_star"]) if "tau_izif_star" in val_stats else None
    ckpt["has_pixel_masks"] = bool(val_stats.get("has_pixel_masks", False))
    ckpt["tau_calibrated_with_anomalies"] = bool(val_stats.get("tau_calibrated_with_anomalies", False))
    ckpt["val_stats"] = val_stats
    calibrated_ckpt = out_dir / f"{ckpt_path.stem}_calibrated.pt"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, calibrated_ckpt)

    report = {"checkpoint": str(ckpt_path), "calibrated_checkpoint": str(calibrated_ckpt), "val_stats": val_stats, "test_metrics": test_metrics, "latency_benchmark": latency}
    with (out_dir / "eval_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if test_metrics.get("has_pixel_masks", False):
        print(
            f"-> [EVAL {model_type.upper()}] Img AUROC={test_metrics['image_auroc']:.4f} | "
            f"Px AUPRC={test_metrics['pixel_auprc']:.4f} | Px F1={test_metrics['pixel_f1']:.4f} | "
            f"IoU={test_metrics['pixel_iou']:.4f} | GPU P95={latency['full_frame_p95_ms']:.2f} ms"
        )
    else:
        print(
            f"-> [EVAL {model_type.upper()}] Img AUROC={test_metrics['image_auroc']:.4f} | "
            f"Img AUPRC={test_metrics['image_auprc']:.4f} | Img F1={test_metrics.get('image_f1', float('nan')):.4f} | "
            f"Spec={test_metrics.get('image_specificity_by_score', float('nan')):.4f} | "
            f"GPU P95={latency['full_frame_p95_ms']:.2f} ms"
        )
    print(f"Checkpoint calibrado guardado en: {calibrated_ckpt}")


def parse_args() -> Tuple[ExperimentConfig, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description="Entrenamiento y evaluación Conv-AE vs f-AnoGAN usando metadata.csv (soporta modo solo train/normal)."
    )
    parser.add_argument("--dataset_type", type=str, choices=["temi", "mvtec"], default="temi")
    parser.add_argument("--data_root", type=str, default="./dataset_temi")
    parser.add_argument("--metadata_csv", type=str, default=None, help="Ruta opcional a metadata.csv (default: data_root/train/normal/metadata.csv)")
    parser.add_argument("--mvtec_category", type=str, default="tile")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--camera_calib_npz", type=str, default=None)
    parser.add_argument("--roi_bbox", type=int, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"))

    # Filtros basados en metadata.csv
    parser.add_argument("--only_stabilized", action="store_true", help="Usar solo frames con nav_status == STATIC_STABILIZED (descarta STATIC_SETTLING).")
    parser.add_argument("--deduplicate_bursts", action="store_true", help="Conservar 1 frame estabilizado por ráfaga de waypoint (evita redundancia de 3 fotos seguidas).")
    parser.add_argument("--mode_filter", type=str, default=None, help="Filtrar por columna mode (ej. STATIC_SLAM_AUTO).")
    parser.add_argument("--min_lux", type=float, default=None, help="Filtrar frames con lux >= min_lux.")
    parser.add_argument("--max_lux", type=float, default=None, help="Filtrar frames con lux <= max_lux.")
    parser.add_argument("--max_train_frames", type=int, default=None, help="Submuestreo estratificado opcional por (sesión, waypoint) (ej. 400 o 600).")
    parser.add_argument("--normal_val_ratio", type=float, default=0.15, help="Fracción temporal reservada para validación normal cuando aún no existe val/ con anomalías.")

    # Control de cómputo y selección de arquitectura para RTX 3060 / 3080
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        choices=["conv_ae", "f_anogan", "convae", "fanogan"],
        default=["conv_ae", "f_anogan"],
        help="Modelos a entrenar/evaluar (ej. --models f_anogan o --models conv_ae f_anogan).",
    )
    only_group = parser.add_mutually_exclusive_group()
    only_group.add_argument(
        "--only_f_anogan",
        action="store_true",
        help="Atajo para entrenar y evaluar únicamente f-AnoGAN (omite Conv-AE).",
    )
    only_group.add_argument(
        "--only_conv_ae",
        action="store_true",
        help="Atajo para entrenar y evaluar únicamente Conv-AE (omite f-AnoGAN).",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_patches_per_epoch", type=int, default=10000, help="Tope de parches aleatorios por época (0 = usar el 100%% de los parches cada época).")
    parser.add_argument("--val_max_frames", type=int, default=40, help="Frames de validación normal evaluados cada 5 épocas para parada temprana.")
    parser.add_argument("--convae_epochs", type=int, default=100)
    parser.add_argument("--fanogan_wgan_epochs", type=int, default=100)
    parser.add_argument("--fanogan_encoder_epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Evaluación posterior sin reentrenar
    parser.add_argument("--eval_checkpoint", type=str, default=None, help="Ruta a best_*.pt para calibrar tau* y evaluar cuando ya tengas val/ y test/.")

    args = parser.parse_args()
    alias_map = {"conv_ae": "conv_ae", "convae": "conv_ae", "f_anogan": "f_anogan", "fanogan": "f_anogan"}
    if args.only_f_anogan:
        selected_models = ["f_anogan"]
    elif args.only_conv_ae:
        selected_models = ["conv_ae"]
    else:
        selected_models = list(dict.fromkeys(alias_map[m] for m in args.models))

    cfg = ExperimentConfig(
        dataset_type=args.dataset_type,
        data_root=args.data_root,
        mvtec_category=args.mvtec_category,
        output_dir=args.output_dir,
        camera_calib_npz=args.camera_calib_npz,
        roi_bbox=tuple(args.roi_bbox) if args.roi_bbox else None,
        models_to_run=selected_models,
        seeds=args.seeds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        convae_epochs=args.convae_epochs,
        fanogan_wgan_epochs=args.fanogan_wgan_epochs,
        fanogan_encoder_epochs=args.fanogan_encoder_epochs,
        device=args.device,
    )
    return cfg, args


def main() -> None:
    cfg, args = parse_args()
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    calib = load_camera_calibration(cfg.camera_calib_npz)

    print(f"Cargando dataset '{cfg.dataset_type}' desde: {cfg.data_root}")

    meta_summary: Dict[str, object] = {}
    val_labeled_dataset: Optional[FullFrameEvalDataset] = None
    test_labeled_dataset: Optional[FullFrameEvalDataset] = None
    val_normal_items: List[dict] = []

    if cfg.dataset_type == "mvtec":
        splits = collect_mvtec_splits(cfg.data_root, category=cfg.mvtec_category)
        train_items = splits["train"]
        val_labeled_dataset = FullFrameEvalDataset(splits["val"], calib=calib, roi_bbox=cfg.roi_bbox)
        test_labeled_dataset = FullFrameEvalDataset(splits["test"], calib=calib, roi_bbox=cfg.roi_bbox)
    else:
        data_root = Path(cfg.data_root)
        normal_dir = data_root / "train" / "normal"
        if not normal_dir.is_dir():
            raise FileNotFoundError(f"No se encontró la carpeta de entrenamiento normal: {normal_dir}")

        all_normal_items, meta_summary = load_normal_items_with_metadata(
            normal_dir=normal_dir,
            metadata_csv=Path(args.metadata_csv) if args.metadata_csv else None,
            only_stabilized=args.only_stabilized,
            exclude_unreliable=True,
            mode_filter=args.mode_filter,
            min_lux=args.min_lux,
            max_lux=args.max_lux,
            deduplicate_bursts=args.deduplicate_bursts,
            max_frames=args.max_train_frames,
        )

        print("Resumen metadata.csv (train/normal):")
        print(json.dumps(meta_summary, indent=2, ensure_ascii=False))

        has_val, has_test = detect_has_labeled_val_test(data_root)
        if has_val and has_test:
            val_items, val_meta_summary = load_temi_eval_split(
                split_dir=data_root / "val",
                only_stabilized=args.only_stabilized,
                exclude_unreliable=True,
                mode_filter=args.mode_filter,
                min_lux=args.min_lux,
                max_lux=args.max_lux,
                deduplicate_bursts=args.deduplicate_bursts,
                require_masks=False,
            )
            test_items, test_meta_summary = load_temi_eval_split(
                split_dir=data_root / "test",
                only_stabilized=args.only_stabilized,
                exclude_unreliable=True,
                mode_filter=args.mode_filter,
                min_lux=args.min_lux,
                max_lux=args.max_lux,
                deduplicate_bursts=args.deduplicate_bursts,
                require_masks=False,
            )
            train_items = all_normal_items
            val_labeled_dataset = FullFrameEvalDataset(val_items, calib=calib, roi_bbox=cfg.roi_bbox)
            test_labeled_dataset = FullFrameEvalDataset(test_items, calib=calib, roi_bbox=cfg.roi_bbox)
            meta_summary["val_summary"] = val_meta_summary
            meta_summary["test_summary"] = test_meta_summary
            print(
                f"Modo COMPLETO -> Train normal: {len(train_items)} | "
                f"Val etiquetado: {len(val_labeled_dataset)} "
                f"(norm={val_meta_summary['normal_frames']}, anom={val_meta_summary['anomalous_frames']}, "
                f"has_pixel_masks={val_meta_summary['has_pixel_masks']}) | "
                f"Test retenido: {len(test_labeled_dataset)} "
                f"(norm={test_meta_summary['normal_frames']}, anom={test_meta_summary['anomalous_frames']}, "
                f"has_pixel_masks={test_meta_summary['has_pixel_masks']})"
            )
        else:
            train_items, val_normal_items = split_normal_temporal_without_burst_leakage(
                all_normal_items, val_ratio=args.normal_val_ratio
            )
            print(
                f"Modo SOLO NORMALES (aún sin val/test con anomalías) -> "
                f"Train normal: {len(train_items)} frames | Val normal (corte temporal): {len(val_normal_items)} frames"
            )

    # Opción --eval_checkpoint: calibrar tau* y evaluar sin reentrenar cuando ya existan val/ y test/
    if args.eval_checkpoint:
        if val_labeled_dataset is None or test_labeled_dataset is None:
            raise RuntimeError("Para usar --eval_checkpoint necesitas tener val/ y test/ con anomalías y máscaras.")
        evaluate_saved_checkpoint(
            ckpt_path=Path(args.eval_checkpoint),
            cfg=cfg,
            val_dataset=val_labeled_dataset,
            test_dataset=test_labeled_dataset,
            out_dir=out_root / "eval_only",
        )
        return

    # Dataset rápido de parches 256x256 con caché LRU (evita OOM y relecturas de disco)
    train_dataset = FastPatchTrainingDataset(
        items=train_items,
        patch_size=cfg.patch_size,
        overlap=cfg.patch_overlap,
        calib=calib,
        roi_bbox=cfg.roi_bbox,
    )
    max_patches = args.max_patches_per_epoch if args.max_patches_per_epoch > 0 else None
    print(
        f"Resolución efectiva: {train_dataset.frame_hw[1]}x{train_dataset.frame_hw[0]} px | "
        f"Parches/frame: {train_dataset.n_patches_per_frame} | "
        f"Total parches normales disponibles: {len(train_dataset)} | "
        f"Parches/época: {min(len(train_dataset), max_patches) if max_patches else len(train_dataset)}"
    )

    has_test = test_labeled_dataset is not None
    all_runs: Dict[str, List[Dict[str, object]]] = {}
    all_summaries: Dict[str, Dict[str, Dict[str, float]]] = {}

    for model_name in cfg.models_to_run:
        all_runs[model_name] = []

        for seed in cfg.seeds:
            print(f"\n{'#' * 78}\nModelo: {model_name.upper()} | Semilla: {seed} | Dispositivo: {cfg.device}\n{'#' * 78}")
            set_seed(seed)

            run_dir = out_root / model_name / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

            if model_name == "conv_ae":
                model, val_stats = train_conv_ae(
                    train_dataset=train_dataset,
                    val_labeled_dataset=val_labeled_dataset,
                    val_normal_items=val_normal_items,
                    cfg=cfg,
                    calib=calib,
                    run_dir=run_dir,
                    seed=seed,
                    max_patches_per_epoch=max_patches,
                    val_max_frames=args.val_max_frames,
                    meta_summary=meta_summary,
                )
            else:
                model, val_stats = train_f_anogan(
                    train_dataset=train_dataset,
                    val_labeled_dataset=val_labeled_dataset,
                    val_normal_items=val_normal_items,
                    cfg=cfg,
                    calib=calib,
                    run_dir=run_dir,
                    seed=seed,
                    max_patches_per_epoch=max_patches,
                    val_max_frames=args.val_max_frames,
                    meta_summary=meta_summary,
                )

            test_metrics = None
            if has_test and test_labeled_dataset is not None:
                test_metrics = evaluate_heldout_test(
                    model=model,
                    test_dataset=test_labeled_dataset,
                    tau_star=float(val_stats["tau_star"]),
                    patch_size=cfg.patch_size,
                    overlap=cfg.patch_overlap,
                    batch_size=cfg.batch_size,
                    device=cfg.device,
                    min_area_px=cfg.min_connected_area_px,
                    num_bins=cfg.threshold_hist_bins,
                    image_score_percentile=cfg.image_score_percentile,
                    gallery_dir=run_dir / "qualitative_gallery",
                    gallery_max_per_case=cfg.gallery_max_per_case,
                    tau_img_star=val_stats.get("tau_img_star"),
                    tau_izif_star=val_stats.get("tau_izif_star"),
                )

            latency = benchmark_gpu_latency(
                model=model,
                patch_size=cfg.patch_size,
                overlap=cfg.patch_overlap,
                frame_hw=train_dataset.frame_hw,
                warmup_iters=cfg.benchmark_warmup_iters,
                timed_iters=cfg.benchmark_timed_iters,
                device=cfg.device,
            )

            run_record = {
                "model": model_name,
                "seed": seed,
                "metadata_summary": meta_summary,
                "val_stats": val_stats,
                "test_metrics": test_metrics,
                "latency_benchmark": latency,
            }
            all_runs[model_name].append(run_record)

            with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
                json.dump(run_record, f, indent=2, ensure_ascii=False)

            if test_metrics is not None:
                if test_metrics.get("has_pixel_masks", False):
                    print(
                        f"  -> [TEST {model_name.upper()} seed={seed}] "
                        f"Img AUROC={test_metrics['image_auroc']:.4f} | Px AUPRC={test_metrics['pixel_auprc']:.4f} | "
                        f"Px F1={test_metrics['pixel_f1']:.4f} | IoU={test_metrics['pixel_iou']:.4f} | "
                        f"GPU P95={latency['full_frame_p95_ms']:.2f} ms"
                    )
                else:
                    print(
                        f"  -> [TEST {model_name.upper()} seed={seed}] "
                        f"Img AUROC={test_metrics['image_auroc']:.4f} | Img AUPRC={test_metrics['image_auprc']:.4f} | "
                        f"Img F1={test_metrics.get('image_f1', float('nan')):.4f} | "
                        f"Spec={test_metrics.get('image_specificity_by_score', float('nan')):.4f} | "
                        f"GPU P95={latency['full_frame_p95_ms']:.2f} ms"
                    )
            else:
                print(
                    f"  -> [VAL NORMAL {model_name.upper()} seed={seed}] "
                    f"val_loss={val_stats['val_normal_loss']:.5f} | "
                    f"tau_prov_p999={val_stats.get('tau_provisional_p999', 0.0):.4f} | "
                    f"GPU Frame Med={latency['full_frame_median_ms']:.2f} ms | "
                    f"GPU Frame P95={latency['full_frame_p95_ms']:.2f} ms | "
                    f"FPS={latency['full_frame_fps']:.2f}"
                )

        all_summaries[model_name] = aggregate_seed_results(all_runs[model_name], has_test=has_test)

    print_comparison_table(all_summaries, has_test=has_test)

    report_path = out_root / "comparison_summary.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"mode": "full_eval" if has_test else "normal_only_train", "metadata_summary": meta_summary, "summaries": all_summaries, "runs": all_runs},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Reporte completo guardado en: {report_path}")


if __name__ == "__main__":
    main()
