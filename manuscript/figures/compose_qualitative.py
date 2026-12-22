#!/usr/bin/env python3
"""Re-compose extracted DOCX qualitative panels with clean English journal titles."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def clean_row(path: Path) -> np.ndarray:
    im = np.array(Image.open(path).convert("RGB"))
    # Remove top Spanish banner
    im[0:55, :] = 255
    # Remove Spanish panel subtitles without touching the colorbar (x=1450..1525)
    spans = [(0, 490), (495, 1000), (1005, 1450), (1525, im.shape[1])]
    for x0, x1 in spans:
        sub = (im[:, x0:x1] < 245).any(axis=2).sum(axis=1)
        img_top = int(np.where(sub > 300)[0][0])
        im[0 : img_top - 2, x0:x1] = 255
    return im[55:, :]


def compose_model_figure(rows, col_titles, out_png: Path, out_pdf: Path):
    plt.rcParams.update({"font.family": "serif", "font.size": 9.0})
    fig, axes = plt.subplots(
        len(rows),
        1,
        figsize=(10.6, 7.3),
        gridspec_kw={"hspace": 0.28},
    )
    # Dedicated column header row above first subplot
    col_x = [0.125, 0.375, 0.618, 0.878]
    for cx, ct in zip(col_x, col_titles):
        fig.text(cx, 0.965, ct, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111111")

    for idx, (ax, (tag, subtitle, path)) in enumerate(zip(axes, rows)):
        im = clean_row(Path(path))
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(
            f"({chr(97 + idx)}) {tag}: {subtitle}",
            loc="left",
            fontsize=9.1,
            fontweight="bold",
            pad=5,
        )
    fig.subplots_adjust(top=0.92, bottom=0.02, left=0.01, right=0.99)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    base = Path("manuscript/figures/docx_extracted")
    out = Path("manuscript/figures")
    cols = [
        "1. Original (1080p)",
        "2. Reconstruction",
        "3. Residual Map R(u, v)",
        r"4. Binary Mask ($\tau_{\mathrm{px}}$, $\geq 25$ px)",
    ]

    compose_model_figure(
        [
            ("TP", r"frame_0621_wp3 (Anomalous) — $S_{\mathrm{img}} = 0.2960 \geq \tau_{\mathrm{img}}^* = 0.2310$", base / "image3.png"),
            ("FP", r"frame_01092_wp4 (Normal) — $S_{\mathrm{img}} = 0.2410 \geq \tau_{\mathrm{img}}^* = 0.2310$ (diagonal tile joint)", base / "image2.png"),
            ("FN", r"frame_0984_wp4 (Anomalous) — $S_{\mathrm{img}} = 0.1887 < \tau_{\mathrm{img}}^* = 0.2310$ (small mark near joint)", base / "image7.png"),
        ],
        cols,
        out / "fig_qualitative_convae.png",
        out / "fig_qualitative_convae.pdf",
    )

    compose_model_figure(
        [
            ("TP", r"frame_0621_wp3 (Anomalous) — $S_{\mathrm{img}} = 0.5061 \geq \tau_{\mathrm{img}}^* = 0.4590$ (baseboard tint)", base / "image4.png"),
            ("FP", r"frame_01086_wp2 (Normal) — $S_{\mathrm{img}} = 0.4819 \geq \tau_{\mathrm{img}}^* = 0.4590$ (specular glare + joint)", base / "image5.png"),
            ("FN", r"frame_0747_wp3 (Anomalous) — $S_{\mathrm{img}} = 0.4408 < \tau_{\mathrm{img}}^* = 0.4590$ (below high $\tau_{\mathrm{img}}^*$)", base / "image6.png"),
        ],
        cols,
        out / "fig_qualitative_fanogan.png",
        out / "fig_qualitative_fanogan.pdf",
    )
    print("Clean English qualitative figures saved.")


if __name__ == "__main__":
    main()
