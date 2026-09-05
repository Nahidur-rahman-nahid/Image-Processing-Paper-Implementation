"""
Gaussian and mixed (salt-and-pepper + Gaussian) noise models.

Added specifically to correct the noise-type mismatch caught during
implementation: the base paper (Ullah et al. 2025, AMF+MDBMF) targets
salt-and-pepper/impulse noise exclusively, while HDRNet -- "A
computationally efficient and lightweight hybrid deep residual network
for fundus image denoising" (2025), the technique this extension combines
it with -- was validated on Gaussian and speckle noise, NEVER
salt-and-pepper. Training/testing the CNN purely on salt-and-pepper noise
(as an earlier version of this experiment did) doesn't actually exercise
HDRNet's proven strength.

Real fundus camera sensor noise realistically includes BOTH an impulse
component (sensor/transmission faults) and an additive component (thermal
sensor noise) simultaneously. That gives a properly motivated reason to
combine two noise-type specialists:

    AMF+MDBMF  -- proven specialist at the impulse (salt-and-pepper) component
    HDRNet-CNN -- proven specialist at the Gaussian component
    Combined   -- AMF+MDBMF strips impulse outliers first, CNN cleans the
                  residual Gaussian component

This module adds Gaussian noise (Eq. analogous to standard additive
white Gaussian noise) and a mixed noise function layering both on top of
each other, on top of the existing add_salt_pepper_noise() from noise.py.
"""

import numpy as np

from noise import add_salt_pepper_noise


def add_gaussian_noise(image: np.ndarray, sigma: float, seed: int | None = None) -> np.ndarray:
    """Additive white Gaussian noise, sigma in 0-255 pixel-intensity units."""
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float64) + rng.normal(0.0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_mixed_noise(image: np.ndarray, sp_density: float, gaussian_sigma: float,
                     seed: int | None = None) -> np.ndarray:
    """Salt-and-pepper impulse noise followed by additive Gaussian noise,
    simulating realistic combined sensor noise. Either component can be
    zero to recover pure salt-and-pepper or pure Gaussian noise."""
    noisy = image
    if sp_density > 0:
        noisy = add_salt_pepper_noise(noisy, sp_density, seed=seed)
    if gaussian_sigma > 0:
        noisy = add_gaussian_noise(noisy, gaussian_sigma, seed=seed)
    return noisy
