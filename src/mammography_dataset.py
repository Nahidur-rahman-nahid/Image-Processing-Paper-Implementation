"""
Real MIAS mammography dataset loader.

The user downloaded the MIAS Mammography Dataset (Kaggle: orvile/mias-dataset)
and placed it at ../mammography/MIAS/MIAS/ (322 PNG files, mdb001.png ...
mdb322.png, 1024x1024 uint8 grayscale).

IMPORTANT finding checked before running any experiment: raw MIAS scans
have a huge PURE BLACK background around the breast tissue (the scanner
format places the breast against a black backdrop) -- 34-61% of pixels in
a resized 256x256 raw image are exactly 0. That is the same failure mode
that broke MDBMF on the Shepp-Logan phantom in full_experiment.py: every
filter here treats "pixel == 0 or 255" as injected noise, so a legitimate
black background gets misidentified as corrupted.

This loader therefore provides BOTH:
    load_raw()   -- full scan resized to 256x256 (includes the black
                     background as-is; expected to reproduce the
                     phantom-style failure mode)
    load_roi()   -- cropped to the bounding box of non-background pixels
                     (threshold >15) before resizing to 256x256 (still has
                     some black corners since the breast silhouette isn't
                     rectangular, but far less than the raw scan -- this
                     is the fairer, more realistic way to apply an
                     impulse-noise filter to a mammogram in practice,
                     since you'd never denoise the scanner background)
"""

import cv2
import numpy as np

MIAS_DIR = "../mammography/MIAS/MIAS"
IMG_SIZE = 256

# Spread across the 322-image set for tissue-density/case diversity.
SAMPLE_IDS = [1, 20, 40, 60, 80, 100, 150, 200]


def _filename(idx: int) -> str:
    return f"{MIAS_DIR}/mdb{idx:03d}.png"


def load_raw() -> dict:
    """Full mammogram scans, resized to 256x256, background untouched."""
    out = {}
    for idx in SAMPLE_IDS:
        img = cv2.imread(_filename(idx), cv2.IMREAD_GRAYSCALE)
        out[f"Mammo_raw_mdb{idx:03d}"] = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return out


def load_roi(threshold: int = 15) -> dict:
    """Mammogram scans cropped to the breast-tissue bounding box, then
    resized to 256x256 -- removes most (not all) of the black background."""
    out = {}
    for idx in SAMPLE_IDS:
        img = cv2.imread(_filename(idx), cv2.IMREAD_GRAYSCALE)
        mask = img > threshold
        ys, xs = np.where(mask)
        cropped = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out[f"Mammo_roi_mdb{idx:03d}"] = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE))
    return out


if __name__ == "__main__":
    raw = load_raw()
    roi = load_roi()
    print(f"{'Image':<22}{'raw extreme%':<15}{'roi extreme%':<15}")
    for idx in SAMPLE_IDS:
        r = raw[f"Mammo_raw_mdb{idx:03d}"]
        c = roi[f"Mammo_roi_mdb{idx:03d}"]
        fr = np.mean((r == 0) | (r == 255)) * 100
        fc = np.mean((c == 0) | (c == 255)) * 100
        print(f"mdb{idx:03d}{'':<15}{fr:<15.1f}{fc:<15.1f}")
