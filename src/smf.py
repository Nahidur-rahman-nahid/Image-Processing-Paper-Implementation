"""
Standard Median Filter (SMF).

Classic fixed-window median filter (Tukey, 1971 -- see the paper's
"Standard median filter" section): every pixel, noisy or not, is replaced
by the median value of its local window. This is the weakest baseline in
the paper: it treats every pixel equally, so it blurs edges and fine
details, and its noise-removal power collapses once noise density passes
roughly 50-60% (Table 1/2 observations in the paper).

Implemented from scratch (sliding window + np.median) rather than calling
cv2.medianBlur, so its behavior/limits are fully transparent and it can be
validated against cv2.medianBlur as a correctness check.
"""

import numpy as np


def standard_median_filter(image: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Apply a fixed-window median filter to a grayscale image.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image, dtype uint8.
    window_size : int
        Size of the square, odd sliding window. The paper's benchmark
        tables use a 3x3 template.

    Returns
    -------
    np.ndarray
        Filtered image, same shape/dtype as input.
    """
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd")

    pad = window_size // 2
    # Edge padding (replicate border pixels) so windows near the border
    # are still full-sized, matching typical median filter implementations.
    padded = np.pad(image, pad, mode="edge")
    out = np.empty_like(image)

    rows, cols = image.shape
    for i in range(rows):
        for j in range(cols):
            window = padded[i:i + window_size, j:j + window_size]
            out[i, j] = np.median(window)

    return out.astype(np.uint8)
