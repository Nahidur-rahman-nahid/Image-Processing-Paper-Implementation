"""
Objective image-quality metrics used in the paper (Eqs. 2-4).

PSNR, MSE and IEF are implemented directly from their formulas. SSIM uses
scikit-image's reference implementation (Wang et al., 2004), since the
paper's Eq. (5) is the standard SSIM formula with its terms omitted in the
OCR'd text. FOM and VIF (Eqs. 6-7) are left for a later step.
"""

import numpy as np
from skimage.metrics import structural_similarity as sk_ssim


def mse(original: np.ndarray, processed: np.ndarray) -> float:
    """Mean Squared Error between two images, Eq. (3)."""
    original = original.astype(np.float64)
    processed = processed.astype(np.float64)
    return float(np.mean((original - processed) ** 2))


def psnr(original: np.ndarray, processed: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio in dB, Eq. (2).

    PSNR = 10 * log10(MAX^2 / MSE). Returns +inf for a pixel-perfect match.
    """
    error = mse(original, processed)
    if error == 0:
        return float("inf")
    return 10 * np.log10((max_val ** 2) / error)


def ssim(original: np.ndarray, processed: np.ndarray) -> float:
    """Structural Similarity Index in [0, 1], Eq. (5)."""
    return float(sk_ssim(original, processed, data_range=255))


def ief(original: np.ndarray, noisy: np.ndarray, denoised: np.ndarray) -> float:
    """Image Enhancement Factor, Eq. (4).

    IEF = sum((noisy - original)^2) / sum((denoised - original)^2)

    A larger IEF means the filter removed proportionally more noise energy
    than what remains after denoising (higher is better).
    """
    original = original.astype(np.float64)
    noisy = noisy.astype(np.float64)
    denoised = denoised.astype(np.float64)

    numerator = np.sum((noisy - original) ** 2)
    denominator = np.sum((denoised - original) ** 2)
    if denominator == 0:
        return float("inf")
    return float(numerator / denominator)


def all_metrics(original: np.ndarray, noisy: np.ndarray, denoised: np.ndarray) -> dict:
    """Convenience wrapper returning PSNR, MSE, IEF and SSIM together."""
    return {
        "PSNR": psnr(original, denoised),
        "MSE": mse(original, denoised),
        "IEF": ief(original, noisy, denoised),
        "SSIM": ssim(original, denoised),
    }
