"""
Untrimmed Median Filter (UMF).

Per the paper's "Un-trimmed median filter" section: pixel values are
checked against the window's min/max to decide clean vs. noisy (same
decision rule as DBMF), but when a pixel IS judged noisy, its replacement
median is computed only from the window's non-extreme values (0 and 255
are "eliminated" before taking the median) -- this is the "untrimmed"
step referenced in the paper's own text: "The image's median value is
determined after the pixel values 0 and 255 have been eliminated. The
noisy pixel is swapped out with this median value... The processing pixel
is labelled noisy and processed with an untrimmed decision-based median
filter if it yields the upper or lower boundaries of the gray level."

This makes UMF strictly better-informed than plain DBMF (which uses the
raw window median, extremes included) but, like DBMF, it still uses a
single FIXED 3x3 window with no adaptive growth -- so it should sit
between DBMF and the proposed AMF+MDBMF hybrid in performance, especially
at high noise density.
"""

import numpy as np


def untrimmed_median_filter(image: np.ndarray, window_size: int = 3) -> np.ndarray:
    """Apply the Untrimmed Median Filter to a grayscale image.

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
                result = z_xy  # decided clean -> unchanged
            else:
                clean = window[(window != 0) & (window != 255)]
                if clean.size > 0:
                    result = np.median(clean)  # median after eliminating 0s/255s
                else:
                    result = np.median(window)  # fallback: no clean pixels in window

            out[i, j] = np.clip(result, 0, 255)

    return out
