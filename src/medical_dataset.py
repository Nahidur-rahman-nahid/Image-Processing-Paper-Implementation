"""
Real medical / biomedical image set, used to test the domain-suitability
claim made in discussion with the user: that AMF+MDBMF should perform
best on continuous-tone medical images (X-ray/CT/mammography/fundus-like)
rather than on images with large flat 0/255 regions (see the
Medical_Phantom finding in full_experiment.py / summarize_results.py).

Unlike dataset.py's Medical_Retina and Medical_Phantom (which ship
directly with scikit-image, no download needed), the images here require
scikit-image's optional `pooch` dependency to fetch from scikit-image's
public data repository on first run (cached locally afterwards):

    Medical_Mitosis         -- fluorescence microscopy, mitotic cells
                                (real biomedical imaging, continuous tone)
    Medical_Microaneurysms  -- retinal microaneurysm crop (diabetic
                                retinopathy pathology -- directly relevant
                                to the fundus/retina domain claim)
    Medical_Cell            -- cell microscopy image

None of these are literally X-ray/CT/mammography (those require Kaggle
datasets with licensing/auth -- see the dataset recommendations in
paper_understanding+implementation.md for those), but they are genuine,
unmodified biomedical images, which is what matters for testing whether
"continuous-tone medical imaging" as a class is a good fit for this
filter family.
"""

import cv2
import numpy as np
from skimage import data

IMG_SIZE = 256


def _to_gray_uint8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.dtype != np.uint8:
        img = img.astype(np.float64)
        img = (img - img.min()) / (img.max() - img.min() + 1e-9)
        img = (img * 255).round().astype(np.uint8)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)


def load_medical_dataset() -> dict:
    """Return {name: 256x256 uint8 grayscale image} for 4 real medical/
    biomedical images (downloads ~3 small files on first run)."""
    raw = {
        "Medical_Retina": data.retina(),
        "Medical_Mitosis": data.human_mitosis(),
        "Medical_Microaneurysms": data.microaneurysms(),
        "Medical_Cell": data.cell(),
    }
    return {name: _to_gray_uint8(img) for name, img in raw.items()}
