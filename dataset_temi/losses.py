"""
Funciones de pérdida para ambos modelos no supervisados:
- Conv-AE: pérdida combinada SSIM + L1.
- f-AnoGAN: Wasserstein GAN con penalización de gradiente (WGAN-GP) y pérdida izif.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _create_gaussian_window(window_size: int, channels: int, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


class SSIMLoss(nn.Module):
    """SSIM diferenciable en PyTorch puro para tensores en rango [0, 1]."""

    def __init__(self, window_size: int = 11, channels: int = 3, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        self.register_buffer("window", _create_gaussian_window(window_size, channels, sigma))

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        window = self.window.to(device=img1.device, dtype=img1.dtype)
        pad = self.window_size // 2

        mu1 = F.conv2d(img1, window, padding=pad, groups=self.channels)
        mu2 = F.conv2d(img2, window, padding=pad, groups=self.channels)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=self.channels) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=self.channels) - mu1_mu2

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
            (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        )
        return 1.0 - ssim_map.mean()


class SSIML1Loss(nn.Module):
    """
    Pérdida combinada SSIM + L1 para Conv-AE.
    Recibe tensores normalizados en [-1, 1] y los mapea a [0, 1] para estabilidad de SSIM.
    """

    def __init__(self, ssim_weight: float = 0.5, window_size: int = 11):
        super().__init__()
        self.ssim_weight = ssim_weight
        self.ssim_loss = SSIMLoss(window_size=window_size, channels=3)

    def forward(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        x_01 = (x + 1.0) * 0.5
        x_hat_01 = (x_hat + 1.0) * 0.5
        loss_ssim = self.ssim_loss(x_01, x_hat_01)
        loss_l1 = F.l1_loss(x_01, x_hat_01)
        return self.ssim_weight * loss_ssim + (1.0 - self.ssim_weight) * loss_l1


def compute_gradient_penalty(
    discriminator: nn.Module,
    real_samples: torch.Tensor,
    fake_samples: torch.Tensor,
) -> torch.Tensor:
    """Penalización de gradiente (WGAN-GP, Gulrajani et al.) sobre interpolaciones aleatorias."""
    batch_size = real_samples.size(0)
    device = real_samples.device

    alpha = torch.rand(batch_size, 1, 1, 1, device=device)
    interpolates = (alpha * real_samples + (1.0 - alpha) * fake_samples).requires_grad_(True)

    d_interpolates = discriminator(interpolates)
    grad_outputs = torch.ones_like(d_interpolates, device=device)

    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    return ((gradient_norm - 1.0) ** 2).mean()


def izif_encoder_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    discriminator: nn.Module,
    kappa: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pérdida izif de f-AnoGAN (Schlegl et al., 2019):
      L_izif = ||x - G(E(x))||_2^2 + kappa * ||f(x) - f(G(E(x)))||_2^2
    """
    loss_img = F.mse_loss(x, x_hat)
    f_real = discriminator.extract_features(x)
    f_fake = discriminator.extract_features(x_hat)
    loss_feat = F.mse_loss(f_real, f_fake)
    total = loss_img + kappa * loss_feat
    return total, loss_img, loss_feat
