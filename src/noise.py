"""
Noise injection utilities.

Implements the salt-and-pepper impulse noise model described in Eq. (1) of
Ullah et al., "A new hybrid image denoising algorithm using adaptive and
modified decision-based filters for enhanced image quality"
(Scientific Reports, 2025):

    D_i = 0    with probability Pn   (pepper)
        = 255  with probability Pm   (salt)
        = Px   with probability 1 - (Pn + Pm)   (unchanged / clean pixel)
"""

import numpy as np


def add_salt_pepper_noise(image: np.ndarray, density: float, salt_ratio: float = 0.5,
                           seed: int | None = None) -> np.ndarray:
    """Corrupt a grayscale image with salt-and-pepper noise.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image, dtype uint8 (values 0-255).
    density : float
        Overall fraction of pixels to corrupt, in [0, 1] (e.g. 0.3 for 30%).
        This matches the paper's noise densities of 10% to 90%.
    salt_ratio : float
        Fraction of the corrupted pixels that become salt (255) rather than
        pepper (0). 0.5 gives balanced/bipolar noise (Pn == Pm), which is
        what the paper uses.
    seed : int, optional
        Random seed for reproducibility between runs/methods.

    Returns
    -------
    np.ndarray
        Noisy image, same shape/dtype as input.
    """
    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image")
    if not (0.0 <= density <= 1.0):
        raise ValueError("density must be in [0, 1]")

    rng = np.random.default_rng(seed)
    noisy = image.copy()

    Pn = density * (1 - salt_ratio)  # pepper probability
    Pm = density * salt_ratio        # salt probability

    rand_vals = rng.random(image.shape)
    noisy[rand_vals < Pn] = 0
    noisy[(rand_vals >= Pn) & (rand_vals < Pn + Pm)] = 255

    return noisy
