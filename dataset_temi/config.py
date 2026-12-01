"""
Configuración centralizada del proyecto:
Inspección Visual y Localización de Anomalías Superficiales con Modelos Generativos
en Temi Platform + Samsung Galaxy Tab A9+.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ExperimentConfig:
    # Rutas y tipo de dataset ("temi" o "mvtec")
    dataset_type: str = "temi"
    data_root: str = "./dataset_temi"
    mvtec_category: str = "tile"  # "tile" o "carpet" para Fase 0
    output_dir: str = "./outputs"

    # Calibración óptica opcional (archivo .npz con matrices 'K' y 'dist_coeffs')
    camera_calib_npz: Optional[str] = None
    # ROI opcional en formato (x1, y1, x2, y2) sobre el fotograma 1920x1080; None = frame completo
    roi_bbox: Optional[Tuple[int, int, int, int]] = None

    # Preprocesamiento de parches (Sección 4.5)
    patch_size: int = 256
    patch_overlap: float = 0.20  # 20% de solapamiento

    # Semillas aleatorias independientes (Objetivo Específico 2 y Sección 5)
    seeds: List[int] = field(default_factory=lambda: [42, 123, 2024])
    models_to_run: List[str] = field(default_factory=lambda: ["conv_ae", "f_anogan"])

    # Hiperparámetros comunes de entrenamiento
    batch_size: int = 32
    num_workers: int = 4
    device: str = "cuda"

    # Nivel A: Baseline Conv-AE (5 capas conv, lr=1e-4, loss SSIM + L1)
    convae_epochs: int = 100
    convae_lr: float = 1e-4
    convae_z_dim: int = 256
    convae_ssim_weight: float = 0.5  # alpha * (1 - SSIM) + (1 - alpha) * L1
    convae_patience: int = 15  # Parada temprana sobre validación

    # Nivel B: f-AnoGAN (WGAN-GP 100 épocas + Encoder izif 50 épocas, lr=2e-4)
    fanogan_wgan_epochs: int = 100
    fanogan_encoder_epochs: int = 50
    fanogan_lr: float = 2e-4
    fanogan_z_dim: int = 128
    fanogan_n_critic: int = 5
    fanogan_lambda_gp: float = 10.0
    fanogan_kappa: float = 1.0  # Peso de la pérdida de características del discriminador (izif)
    fanogan_encoder_patience: int = 10

    # Postprocesamiento y criterios de evaluación (Sección 4.3 Etapa 5 y 4.6)
    min_connected_area_px: int = 25  # ~4 mm^2 en suelo a 0.6 mm/px
    threshold_hist_bins: int = 4096  # Bins de histograma para calibración exacta de tau* sin OOM
    image_score_percentile: float = 99.0  # Percentil 99 del parche más anómalo (Sección 4.6 Nivel 1)

    # Benchmark computacional GPU (Sección 4.6 Nivel 3 y Sección 5)
    benchmark_warmup_iters: int = 50
    benchmark_timed_iters: int = 200
    benchmark_frame_hw: Tuple[int, int] = (1080, 1920)

    # Galería cualitativa (Sección 5)
    gallery_max_per_case: int = 5  # Máximo de ejemplos guardados para TP, FP y FN
