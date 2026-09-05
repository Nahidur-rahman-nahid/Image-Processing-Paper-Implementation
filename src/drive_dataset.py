"""
DRIVE (Digital Retinal Images for Vessel Extraction) dataset loader.

User downloaded from Kaggle (andrewmvd/drive-digital-retinal-images-for-
vessel-extraction) and placed at
../images/DRIVE dataset/DRIVE/{training,test}/images/ -- 40 real color
fundus photographs (584x565), 20 in each split.

Unlike the MIAS mammography scans, these are NOT expected to have the
large-flat-background problem (see full_experiment.py's Shepp-Logan
phantom finding, mammography_dataset.py's MIAS finding): fundus
photographs are circular, continuous-tone images that fill most of the
frame with actual tissue, not a black scanner backdrop. This loader
verifies that assumption directly (see __main__ block) before any
experiment relies on it.

We use all 40 images (both splits combined -- there's no train/test
leakage concern here since the CNN models in train_cnn.py were trained
exclusively on the 7 natural images from dataset.py, never on retina
data of any kind).
"""

import glob

import cv2
import numpy as np

DRIVE_DIR = "../images/DRIVE dataset/DRIVE"
IMG_SIZE = 256


def load_drive_dataset() -> dict:
    """Return {name: 256x256 uint8 grayscale image} for all 40 DRIVE images."""
    paths = sorted(glob.glob(f"{DRIVE_DIR}/training/images/*.tif")) + \
            sorted(glob.glob(f"{DRIVE_DIR}/test/images/*.tif"))
    out = {}
    for path in paths:
        name = path.split("/")[-1].split("\\")[-1].replace(".tif", "")
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        out[f"DRIVE_{name}"] = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return out


if __name__ == "__main__":
    ds = load_drive_dataset()
    print(f"Loaded {len(ds)} DRIVE images")
    fracs = []
    for name, img in ds.items():
        frac = np.mean((img == 0) | (img == 255)) * 100
        fracs.append(frac)
    fracs = np.array(fracs)
    print(f"Extreme-pixel fraction (clean images): mean={fracs.mean():.2f}%  "
          f"min={fracs.min():.2f}%  max={fracs.max():.2f}%")
