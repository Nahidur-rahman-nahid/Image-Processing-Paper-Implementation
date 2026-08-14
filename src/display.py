"""
Display / saving utilities for visually comparing original, noisy and
denoised images -- mirrors the subjective/visual comparisons the paper
shows in Fig. 1 and Table 1.
"""

import os
import matplotlib.pyplot as plt


def show_comparison(images: dict, suptitle: str = "", save_path: str | None = None):
    """Display (and optionally save) a row of grayscale images side by side.

    Parameters
    ----------
    images : dict[str, np.ndarray]
        Mapping of subplot title -> grayscale image (uint8, 0-255).
    suptitle : str
        Overall figure title.
    save_path : str, optional
        If given, the figure is saved to this path instead of shown
        interactively (useful when running headless / from a script).
    """
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (title, img) in zip(axes, images.items()):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=13)

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close(fig)
