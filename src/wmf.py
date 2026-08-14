"""
Weighted Median Filter (WMF).

Per the paper's "Weighted median filter" section: "The only difference
between WMF and SMF is that WMF assigns weight to each filtering
component. The median is computed using these weights."

Concretely: instead of a plain median over the window, each window
position is replicated a number of times equal to its weight, and the
median is taken over that (larger) multiset. This gives pixels closer to
the window's center more "votes" in the median than pixels at the edges/
corners, which is the standard way to build a weighted median filter.

The paper does not specify an exact weight matrix, so we use the common
pyramidal 3x3 weighting scheme (center weighted highest, corners lowest):

        1 2 1
        2 4 2
        1 2 1
"""

import numpy as np

DEFAULT_WEIGHTS = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1],
])


def weighted_median_filter(image: np.ndarray, weights: np.ndarray = None) -> np.ndarray:
    """Apply a weighted median filter to a grayscale image.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale image, dtype uint8.
    weights : np.ndarray, optional
        Square, odd-sized weight matrix. Defaults to the 3x3 pyramidal
        weights above.

    Returns
    -------
    np.ndarray
        Filtered image, same shape/dtype as input.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    window_size = weights.shape[0]
    if weights.shape[0] != weights.shape[1] or window_size % 2 == 0:
        raise ValueError("weights must be a square, odd-sized matrix")

    pad = window_size // 2
    padded = np.pad(image, pad, mode="edge")
    out = np.empty_like(image)

    flat_weights = weights.flatten()
    rows, cols = image.shape

    for i in range(rows):
        for j in range(cols):
            window = padded[i:i + window_size, j:j + window_size].flatten()
            # Replicate each pixel value by its position's weight, then
            # take the median of the resulting (larger) multiset.
            replicated = np.repeat(window, flat_weights)
            out[i, j] = np.median(replicated)

    return out.astype(np.uint8)
