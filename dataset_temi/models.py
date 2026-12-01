"""
Arquitecturas no supervisadas para parches RGB de 256x256 (normalizados en [-1, 1]):
  - Nivel A: ConvAutoencoder (5 capas convolucionales en codificador y 5 bloques de decodificación).
  - Nivel B: f-AnoGAN (Schlegl et al., 2019): Generator + Discriminator WGAN-GP + Encoder izif.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Nivel A: Baseline Autoencoder Convolucional (Conv-AE)
# ---------------------------------------------------------------------------
class ConvAutoencoder(nn.Module):
    """
    Autoencoder Convolucional de 5 capas convolucionales para parches de 256x256.
    256 -> 128 -> 64 -> 32 -> 16 -> 8 -> cuello de botella latente z -> 256.
    """

    def __init__(self, in_channels: int = 3, z_dim: int = 256):
        super().__init__()
        self.z_dim = z_dim

        # 5 capas convolucionales de submuestreo
        self.encoder_conv = nn.Sequential(
            # Capa 1: 256 -> 128
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # Capa 2: 128 -> 64
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # Capa 3: 64 -> 32
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # Capa 4: 32 -> 16
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # Capa 5: 16 -> 8
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Cuello de botella latente compacto (evita memorizar anomalías)
        self.fc_enc = nn.Linear(512 * 8 * 8, z_dim)
        self.fc_dec = nn.Linear(z_dim, 512 * 8 * 8)

        # 5 bloques de reconstrucción (Upsample + Conv3x3 evita artefactos checkerboard)
        self.decoder_conv = nn.Sequential(
            # Bloque 1: 8 -> 16
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # Bloque 2: 16 -> 32
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # Bloque 3: 32 -> 64
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # Bloque 4: 64 -> 128
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # Bloque 5: 128 -> 256
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, in_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder_conv(x)
        return self.fc_enc(h.flatten(1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, 512, 8, 8)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    @torch.no_grad()
    def reconstruct_and_residual(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Retorna:
          x_hat: reconstrucción en [-1, 1] con forma (B, 3, 256, 256)
          residual_map: mapa continuo R(u, v) = |x - x_hat| promediado en canales sobre [0, 1], forma (B, 256, 256)
        """
        x_hat = self.forward(x)
        x_01 = (x + 1.0) * 0.5
        x_hat_01 = (x_hat + 1.0) * 0.5
        residual_map = torch.abs(x_01 - x_hat_01).mean(dim=1)
        return x_hat, residual_map


# ---------------------------------------------------------------------------
# Nivel B: f-AnoGAN (WGAN-GP + Codificador rápido izif)
# ---------------------------------------------------------------------------
class Generator(nn.Module):
    """Generador WGAN-GP: z (B, z_dim) -> imagen RGB (B, 3, 256, 256) en [-1, 1]."""

    def __init__(self, z_dim: int = 128, out_channels: int = 3):
        super().__init__()
        self.z_dim = z_dim
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 512 * 4 * 4, bias=False),
            nn.BatchNorm1d(512 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        self.blocks = nn.Sequential(
            # 4 -> 8
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            # 8 -> 16
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # 16 -> 32
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 32 -> 64
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 64 -> 128
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # 128 -> 256
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 512, 4, 4)
        return self.blocks(h)


class Discriminator(nn.Module):
    """
    Crítico WGAN-GP (sin BatchNorm para respetar la restricción Lipschitz de WGAN-GP;
    utiliza InstanceNorm2d con parámetros afines).
    Expone extract_features(x) para el entrenamiento izif de f-AnoGAN.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            # 256 -> 128 (sin normalización en la primera capa)
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # 128 -> 64
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(64, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            # 64 -> 32
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            # 32 -> 16
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            # 16 -> 8
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(512, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            # 8 -> 4
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(512, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Linear(512 * 4 * 4, 1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        return self.head(feat)


class FastEncoder(nn.Module):
    """Codificador rápido E_z(x) para proyección directa al espacio latente N(0, I)."""

    def __init__(self, in_channels: int = 3, z_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            # 256 -> 128
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # 128 -> 64
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 64 -> 32
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 32 -> 16
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # 16 -> 8
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # 8 -> 4
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Sin Tanh porque el prior de WGAN-GP es gaussiano z ~ N(0, I)
        self.fc = nn.Linear(512 * 4 * 4, z_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x).flatten(1))


class FAnoGAN(nn.Module):
    """Contenedor completo de f-AnoGAN (G, D, E_z) para entrenamiento en 2 fases e inferencia."""

    def __init__(self, z_dim: int = 128, kappa: float = 1.0):
        super().__init__()
        self.z_dim = z_dim
        self.kappa = kappa
        self.generator = Generator(z_dim=z_dim)
        self.discriminator = Discriminator()
        self.encoder = FastEncoder(z_dim=z_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.generator(self.encoder(x))

    @torch.no_grad()
    def reconstruct_and_residual(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Retorna reconstrucción x_hat en [-1, 1] y mapa de residuo R(u, v) = |x - x_hat| en [0, 1].
        """
        x_hat = self.forward(x)
        x_01 = (x + 1.0) * 0.5
        x_hat_01 = (x_hat + 1.0) * 0.5
        residual_map = torch.abs(x_01 - x_hat_01).mean(dim=1)
        return x_hat, residual_map

    @torch.no_grad()
    def izif_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Puntuación escalar izif por parche (error L2 en píxeles + kappa * distancia en features de D)."""
        x_hat = self.forward(x)
        img_err = ((x - x_hat) ** 2).mean(dim=(1, 2, 3))
        f_real = self.discriminator.extract_features(x)
        f_fake = self.discriminator.extract_features(x_hat)
        feat_err = ((f_real - f_fake) ** 2).mean(dim=1)
        return img_err + self.kappa * feat_err
