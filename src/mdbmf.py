"""
Modified Decision-Based Median Filter (MDBMF).

This is the paper's actual novel contribution (Section "Modified
decision-based median filter", page 6, and the "second phase" of Fig. 4's
flowchart / Steps 8-10 of the paper's pseudocode, page 9-10).

MDBMF is designed to run AFTER AMF, as a cleanup pass on whatever residual
noise AMF could not resolve (see "Justification for hybrid denoising
approach", page 8: "AMF achieves fine detail preservation in effective
initial suppression. Then MDBMF ensures residual correction without
harming the structural information."). So its input here is AMF's output,
not the raw noisy image.

Per-pixel algorithm (processed in raster-scan / left-to-right, top-to-
bottom order, since the paper's "previous pixel" fallback only makes sense
with a defined processing order -- Step 10: "Move window to Pxiyj"):

    If the pixel is already clean (not 0 and not 255):
        leave it untouched.

    Else (the pixel is still an extreme value 0/255 after AMF):
        Try a 3x3 window around it.
          - If the window contains at least one non-extreme (clean) pixel,
            replace this pixel with the median of ONLY those clean values
            (0s and 255s excluded from the median -- paper's Step 8:
            "replaced with Median PixVal after excluding 0's and 255's").
          - Else (the whole 3x3 window is itself all 0s/255s), grow the
            window to 5x5 and repeat the same check (paper: "If all
            processed pixels in the current processing window were
            discovered to be corrupted, the window size was extended from
            3x3 to 5x5").
        If even the 5x5 window is entirely 0s/255s, there is no reliable
        local information left, so fall back to the previously processed
        (already-denoised) pixel's value (paper: "If a whole pixel within
        the 5x5 window is also determined to be corrupted, the previous
        pixel replacement value is considered").

Note on interpretation: the paper's own pseudocode (Steps 1-11) and Fig. 4
flowchart are inconsistently OCR'd/edited (e.g. Step 8's condition text
literally reads the opposite of what the surrounding logic requires). This
implementation follows the paper's clear PROSE description (page 6 and
page 8) plus the parts of Fig. 4 that are unambiguous, rather than a
literal transcription of the garbled pseudocode.
"""

import numpy as np


def _median_excluding_extremes(window: np.ndarray):
    """Median of the window's non-extreme values (excludes 0 and 255).

    Returns None if the window has no clean values at all (i.e. every
    pixel in it is 0 or 255).
    """
    clean = window[(window != 0) & (window != 255)]
    if clean.size == 0:
        return None
    return float(np.median(clean))


def modified_decision_based_median_filter(amf_image: np.ndarray) -> np.ndarray:
    """Apply MDBMF as a residual-noise cleanup pass on AMF's output.

    Parameters
    ----------
    amf_image : np.ndarray
        2D grayscale image that has already been through adaptive_median_filter().

    Returns
    -------
    np.ndarray
        Further-refined image, same shape/dtype as input.
    """
    rows, cols = amf_image.shape
    out = amf_image.astype(np.int32).copy()

    prev_value = int(out[0, 0]) if out[0, 0] not in (0, 255) else 128  # neutral fallback

    for i in range(rows):
        for j in range(cols):
            pixel = int(out[i, j])

            if pixel != 0 and pixel != 255:
                # Already clean after AMF -> leave untouched.
                prev_value = pixel
                continue

            # Still an extreme value after AMF -> needs residual cleanup.
            resolved = False
            for half in (1, 2):  # 3x3 window (half=1), then 5x5 (half=2)
                r0, r1 = max(0, i - half), min(rows, i + half + 1)
                c0, c1 = max(0, j - half), min(cols, j + half + 1)
                window = out[r0:r1, c0:c1]

                median_val = _median_excluding_extremes(window)
                if median_val is not None:
                    out[i, j] = median_val
                    prev_value = int(median_val)
                    resolved = True
                    break

            if not resolved:
                # Even the 5x5 window is entirely 0s/255s -> no reliable
                # local information, fall back to the previously
                # processed (already-denoised) pixel value.
                out[i, j] = prev_value

    return np.clip(out, 0, 255).astype(np.uint8)
