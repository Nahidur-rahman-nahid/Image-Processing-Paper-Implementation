"""
Adaptive Median Filter (AMF).

Implements the classical two-level adaptive median filtering algorithm
described narratively in the paper's "Adaptive median filter" section and
"Advantages of AMF" (i): unlike SMF's fixed window, AMF grows the window
size for each pixel until it finds a "trustworthy" median (one that is not
itself an extreme value 0/255), then decides whether the *current* pixel
is noisy and needs replacing at all. This lets small windows handle
lightly-noised regions (preserving detail) while noisier regions
automatically get a larger window.

Per-pixel algorithm, window size S starting at S=3 (paper's Step 1: Window
Size=3, Max Window Size=21):

    Level A:
        Zmin, Zmed, Zmax = min / median / max of the S x S window
        if Zmin < Zmed < Zmax:
            -> go to Level B
        else:
            S = S + 2
            if S <= Smax: repeat Level A with the bigger window
            else: output Zmed (window exhausted -- best available guess)

    Level B:
        Zxy = the pixel currently being processed
        if Zmin < Zxy < Zmax:
            output Zxy unchanged      # not an extreme value -> treated as clean
        else:
            output Zmed               # extreme value -> treated as noisy, replaced

This is the standard reference algorithm (Hwang & Haddad) that the paper's
AMF baseline is built on, and it is also literally the first half of the
paper's own hybrid pipeline (Fig. 3: noisy image -> AMF -> threshold ->
MDBMF), so amf_filter() here will be reused as the first stage of MDBMF.
"""

import numpy as np


def adaptive_median_filter(image: np.ndarray, s_max: int = 21) -> np.ndarray:
    """Apply the Adaptive Median Filter to a grayscale image.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image, dtype uint8.
    s_max : int
        Maximum window size the algorithm may grow to (paper's Step 1:
        Max Window Size = 21).

    Returns
    -------
    np.ndarray
        Filtered image, same shape/dtype as input.
    """
    if s_max % 2 == 0:
        raise ValueError("s_max must be odd")

    pad = s_max // 2
    padded = np.pad(image, pad, mode="edge").astype(np.int32)
    out = np.empty_like(image, dtype=np.uint8)

    rows, cols = image.shape

    for i in range(rows):
        for j in range(cols):
            pi, pj = i + pad, j + pad
            window_size = 3
            z_xy = padded[pi, pj]
            result = z_xy  # fallback if something goes wrong

            while True:
                half = window_size // 2
                window = padded[pi - half:pi + half + 1, pj - half:pj + half + 1]

                z_min = window.min()
                z_max = window.max()
                z_med = np.median(window)

                if z_min < z_med < z_max:
                    # Level B: decide if the CURRENT pixel is noisy
                    if z_min < z_xy < z_max:
                        result = z_xy   # clean pixel -> leave untouched
                    else:
                        result = z_med  # noisy pixel -> replace with median
                    break

                window_size += 2
                if window_size > s_max:
                    result = z_med  # ran out of room -> best available guess
                    break

            out[i, j] = np.clip(result, 0, 255)

    return out
