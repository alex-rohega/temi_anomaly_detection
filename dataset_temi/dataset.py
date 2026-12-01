"""
Carga de datos, corrección óptica opcional, extracción de parches 256x256 con 20% de solapamiento
y partición estricta sin fuga de datos para:
  1. Dataset propio de Temi Platform + Samsung Galaxy Tab A9+ (train / val / test)
  2. Benchmark público MVTec AD (Fase 0 de verificación: categorías Tile y Carpet)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_camera_calibration(calib_npz: Optional[str]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not calib_npz:
        return None
    data = np.load(calib_npz)
    K = data["K"].astype(np.float64)
    dist = data["dist_coeffs"].astype(np.float64)
    return K, dist


def preprocess_frame(
    img_bgr: np.ndarray,
    calib: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    roi_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Aplica corrección de distorsión (si existe K/dist), recorte de ROI opcional y conversión a RGB."""
    if calib is not None:
        K, dist = calib
        img_bgr = cv2.undistort(img_bgr, K, dist)
    if roi_bbox is not None:
        x1, y1, x2, y2 = roi_bbox
        img_bgr = img_bgr[y1:y2, x1:x2]
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preprocess_mask(
    mask_gray: np.ndarray,
    calib: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    roi_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    """Aplica la misma transformación geométrica que al fotograma y binariza a {0, 1}."""
    if calib is not None:
        K, dist = calib
        mask_gray = cv2.undistort(mask_gray, K, dist)
    if roi_bbox is not None:
        x1, y1, x2, y2 = roi_bbox
        mask_gray = mask_gray[y1:y2, x1:x2]
    return (mask_gray > 127).astype(np.uint8)


def compute_patch_grid(height: int, width: int, patch_size: int = 256, overlap: float = 0.20) -> List[Tuple[int, int]]:
    """
    Genera coordenadas (y, x) de la rejilla de parches de tamaño patch_size con solapamiento dado,
    garantizando cobertura del 100% de los bordes inferior y derecho del fotograma.
    """
    if height < patch_size or width < patch_size:
        raise ValueError(
            f"Imagen de tamaño ({height}, {width}) menor que patch_size={patch_size}."
        )

    stride = max(1, int(round(patch_size * (1.0 - overlap))))

    def _axis_positions(length: int) -> List[int]:
        if length == patch_size:
            return [0]
        positions = list(range(0, length - patch_size + 1, stride))
        if positions[-1] != length - patch_size:
            positions.append(length - patch_size)
        return positions

    ys = _axis_positions(height)
    xs = _axis_positions(width)
    return [(y, x) for y in ys for x in xs]


def rgb_patch_to_tensor(patch_rgb: np.ndarray) -> torch.Tensor:
    """Convierte parche uint8 [0, 255] (H, W, 3) a tensor float32 [-1, 1] (3, H, W)."""
    arr = patch_rgb.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _list_images_recursive(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _find_matching_mask(
    img_path: Path,
    anomalous_root: Path,
    masks_root: Path,
    required: bool = True,
) -> Optional[Path]:
    """
    Busca la máscara binaria correspondiente aceptando misma ruta relativa con igual extensión,
    extensión .png, o sufijo _mask.png. Si required=False y no existe máscara, retorna None.
    """
    rel = img_path.relative_to(anomalous_root)
    candidates = [
        masks_root / rel,
        masks_root / rel.with_suffix(".png"),
        masks_root / rel.parent / f"{rel.stem}_mask.png",
        masks_root / img_path.name,
        masks_root / f"{img_path.stem}.png",
        masks_root / f"{img_path.stem}_mask.png",
    ]
    if masks_root.exists():
        for cand in candidates:
            if cand.exists():
                return cand
    if not required:
        return None
    raise FileNotFoundError(
        f"No se encontró la máscara binaria para '{img_path}'. Rutas verificadas: "
        f"{[str(c) for c in candidates[:3]]}"
    )


def collect_temi_splits(data_root: str, require_masks: bool = False) -> Dict[str, List[dict]]:
    """
    Estructura esperada para el dataset propio de Temi / Galaxy Tab A9+:
      data_root/
        train/normal/             (100% fotogramas normales de las sesiones de entrenamiento)
        val/normal/               (fotogramas normales de validación)
        val/anomalous/[subclase]/ (fotogramas anómalos de validación)
        val/masks/[subclase]/     (máscaras binarias manuales de validación, opcionales)
        test/normal/              (fotogramas normales de prueba retenida)
        test/anomalous/[subclase]/(fotogramas anómalos retenidos)
        test/masks/[subclase]/    (máscaras binarias manuales de prueba retenida, opcionales)
    """
    root = Path(data_root)
    splits: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}

    # Train (solo normales)
    train_normal_dir = root / "train" / "normal"
    for p in _list_images_recursive(train_normal_dir):
        splits["train"].append({"image": p, "mask": None, "has_mask": False, "label": 0, "category": "normal"})

    if not splits["train"]:
        raise RuntimeError(f"No se encontraron imágenes normales de entrenamiento en {train_normal_dir}")

    # Val y Test (normales + anómalas con máscaras opcionales)
    for split_name in ("val", "test"):
        normal_dir = root / split_name / "normal"
        anom_dir = root / split_name / "anomalous"
        masks_dir = root / split_name / "masks"

        for p in _list_images_recursive(normal_dir):
            splits[split_name].append({"image": p, "mask": None, "has_mask": False, "label": 0, "category": "normal"})

        for p in _list_images_recursive(anom_dir):
            mask_p = _find_matching_mask(p, anom_dir, masks_dir, required=require_masks)
            rel_parent = p.relative_to(anom_dir).parent
            category = str(rel_parent) if str(rel_parent) != "." else "anomalous"
            splits[split_name].append(
                {
                    "image": p,
                    "mask": mask_p,
                    "has_mask": mask_p is not None,
                    "label": 1,
                    "category": category,
                }
            )

        if not splits[split_name]:
            raise RuntimeError(f"No se encontraron imágenes en el split '{split_name}' bajo {root / split_name}")

    return splits


def collect_mvtec_splits(data_root: str, category: str = "tile", val_ratio: float = 0.30) -> Dict[str, List[dict]]:
    """
    Carga MVTec AD (Fase 0 de verificación: categorías 'tile' o 'carpet').
    Como MVTec AD no incluye partición 'val' oficial, divide estratificadamente 'test/'
    con semilla fija para calibrar tau* estrictamente fuera del conjunto de prueba.
    """
    cat_root = Path(data_root) / category
    train_dir = cat_root / "train" / "good"
    test_root = cat_root / "test"
    gt_root = cat_root / "ground_truth"

    train_items = [
        {"image": p, "mask": None, "label": 0, "category": "normal"}
        for p in _list_images_recursive(train_dir)
    ]
    if not train_items:
        raise RuntimeError(f"No se encontraron imágenes MVTec en {train_dir}")

    grouped: Dict[str, List[dict]] = {}
    for sub in sorted(test_root.iterdir()):
        if not sub.is_dir():
            continue
        imgs = _list_images_recursive(sub)
        if sub.name == "good":
            grouped["normal"] = [
                {"image": p, "mask": None, "label": 0, "category": "normal"} for p in imgs
            ]
        else:
            items = []
            for p in imgs:
                mask_p = gt_root / sub.name / f"{p.stem}_mask.png"
                if not mask_p.exists():
                    raise FileNotFoundError(f"Máscara MVTec no encontrada: {mask_p}")
                items.append({"image": p, "mask": mask_p, "label": 1, "category": sub.name})
            grouped[sub.name] = items

    rng = np.random.default_rng(seed=2025)
    val_items: List[dict] = []
    test_items: List[dict] = []
    for _, items in grouped.items():
        idxs = np.arange(len(items))
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(items) * val_ratio)))
        for i in idxs[:n_val]:
            val_items.append(items[int(i)])
        for i in idxs[n_val:]:
            test_items.append(items[int(i)])

    return {"train": train_items, "val": val_items, "test": test_items}


class PatchTrainingDataset(Dataset):
    """
    Dataset de entrenamiento 100% normal que extrae todos los parches de 256x256
    con 20% de solapamiento sobre las sesiones normales.
    """

    def __init__(
        self,
        items: List[dict],
        patch_size: int = 256,
        overlap: float = 0.20,
        calib: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
        cache_in_ram: bool = True,
    ):
        self.items = items
        self.patch_size = patch_size
        self.overlap = overlap
        self.calib = calib
        self.roi_bbox = roi_bbox
        self.cache_in_ram = cache_in_ram and len(items) <= 600

        self.cached_images: Dict[int, np.ndarray] = {}
        self.patch_index: List[Tuple[int, int, int]] = []  # (img_idx, y, x)

        for img_idx, item in enumerate(items):
            img_bgr = cv2.imread(str(item["image"]), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise IOError(f"No se pudo leer la imagen: {item['image']}")
            img_rgb = preprocess_frame(img_bgr, self.calib, self.roi_bbox)
            h, w = img_rgb.shape[:2]
            grid = compute_patch_grid(h, w, patch_size=self.patch_size, overlap=self.overlap)
            for y, x in grid:
                self.patch_index.append((img_idx, y, x))
            if self.cache_in_ram:
                self.cached_images[img_idx] = img_rgb

    def __len__(self) -> int:
        return len(self.patch_index)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_idx, y, x = self.patch_index[idx]
        if img_idx in self.cached_images:
            img_rgb = self.cached_images[img_idx]
        else:
            img_bgr = cv2.imread(str(self.items[img_idx]["image"]), cv2.IMREAD_COLOR)
            img_rgb = preprocess_frame(img_bgr, self.calib, self.roi_bbox)

        patch = img_rgb[y : y + self.patch_size, x : x + self.patch_size]
        return rgb_patch_to_tensor(patch)


class FullFrameEvalDataset:
    """Iterador de fotogramas completos + máscara binaria de referencia para validación y prueba."""

    def __init__(
        self,
        items: List[dict],
        calib: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
    ):
        self.items = items
        self.calib = calib
        self.roi_bbox = roi_bbox

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        img_bgr = cv2.imread(str(item["image"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise IOError(f"No se pudo leer la imagen: {item['image']}")
        img_rgb = preprocess_frame(img_bgr, self.calib, self.roi_bbox)
        h, w = img_rgb.shape[:2]

        if item["mask"] is not None:
            mask_raw = cv2.imread(str(item["mask"]), cv2.IMREAD_GRAYSCALE)
            if mask_raw is None:
                raise IOError(f"No se pudo leer la máscara: {item['mask']}")
            mask_bin = preprocess_mask(mask_raw, self.calib, self.roi_bbox)
            if mask_bin.shape != (h, w):
                mask_bin = cv2.resize(mask_bin, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            mask_bin = np.zeros((h, w), dtype=np.uint8)

        return {
            "image_rgb": img_rgb,
            "mask": mask_bin,
            "has_mask": bool(item.get("has_mask", item["mask"] is not None)),
            "label": int(item["label"]),
            "category": str(item["category"]),
            "path": str(item["image"]),
        }
