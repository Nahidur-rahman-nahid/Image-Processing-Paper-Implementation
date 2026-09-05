"""
Second independent retina dataset loader, for validating the extension
work (AMF+MDBMF + HDRNet-style CNN refiner) generalizes beyond DRIVE.

This is the HRF (High-Resolution Fundus) Image Database (Fraunhofer/FAU),
placed by the user at ../images/Image dataset2/ -- 45 real color fundus
photographs (3504x2336), covering three conditions in equal numbers:

    *_h.jpg   15 healthy
    *_g.jpg   15 glaucoma
    *_dr.JPG  15 diabetic retinopathy

Mirrors drive_dataset.py exactly: grayscale, resized to 256x256, same
IMG_SIZE, so results are directly comparable to the DRIVE experiment
(same noise scenarios, same trained CNN models -- no retraining needed).
"""

import glob
import os

import cv2
import numpy as np

DATASET2_DIR = "../images/Image dataset2"
IMG_SIZE = 256


def load_dataset2() -> dict:
    """Return {name: 256x256 uint8 grayscale image} for all 45 HRF images."""
    paths = sorted(glob.glob(f"{DATASET2_DIR}/*.jpg")) + \
            sorted(glob.glob(f"{DATASET2_DIR}/*.JPG"))
    paths = sorted(set(paths))
    out = {}
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        out[f"Dataset2_{name}"] = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return out


if __name__ == "__main__":
    ds = load_dataset2()
    print(f"Loaded {len(ds)} Dataset2 (HRF) images")
    fracs = []
    for name, img in ds.items():
        frac = np.mean((img == 0) | (img == 255)) * 100
        fracs.append(frac)
    fracs = np.array(fracs)
    print(f"Extreme-pixel fraction (clean images): mean={fracs.mean():.2f}%  "
          f"min={fracs.min():.2f}%  max={fracs.max():.2f}%")
