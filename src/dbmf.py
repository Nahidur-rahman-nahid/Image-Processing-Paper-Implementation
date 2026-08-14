"""
Decision-Based Median Filter (DBMF).

Implements the classic single-pass decision filter described in the
paper's "Decision-based median filter" section: for every pixel, check
whether its value lies strictly between the local window's min and max.

    - If it does -> the pixel is treated as noise-free and left untouched
      (this is what makes DBMF better than SMF: it doesn't touch clean
      pixels).
    - If it doesn't (i.e. the pixel itself is an extreme value, 0 or 255)
      -> it's treated as corrupted and replaced with the window's median.

Unlike AMF, DBMF uses a single FIXED window size (3x3, matching the
paper's "3x3 filter template") and never grows it. This is exactly the
paper's stated weakness of DBMF: "the biggest disadvantage of this
approach is that making effective decisions is not easy... when noise
density is high, these filters may not successfully protect local
characteristics." At high noise density most of a 3x3 window is itself
corrupted, so the "median" DBMF falls back to is often unreliable.

This limitation is exactly what MDBMF (the paper's actual contribution,
next step) fixes, by growing the window from 3x3 to 5x5 whenever the
whole window turns out to be corrupted, and by excluding 0s/255s from the
median calculation.
"""

import numpy as np


def decision_based_median_filter(image: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Apply the (single-pass, fixed-window) Decision-Based Median Filter.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image, dtype uint8.
    window_size : int
        Fixed square window size (paper uses 3x3).

    Returns
    -------
    np.ndarray
        Filtered image, same shape/dtype as input.
    """
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd")

    pad = window_size // 2
    padded = np.pad(image, pad, mode="edge").astype(np.int32)
    out = np.empty_like(image, dtype=np.uint8)

    rows, cols = image.shape
    for i in range(rows):
        for j in range(cols):
            pi, pj = i + pad, j + pad
            window = padded[pi - pad:pi + pad + 1, pj - pad:pj + pad + 1]

            z_min = window.min()
            z_max = window.max()
            z_xy = padded[pi, pj]

            if z_min < z_xy < z_max:
                result = z_xy          # decided clean -> unchanged
            else:
                result = np.median(window)  # decided noisy -> replace with median

            out[i, j] = np.clip(result, 0, 255)

    return out
