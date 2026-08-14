"""
Benchmark image dataset for the full experimental sweep (Step 7).

The paper's own dataset (Barbara, Living Room, Mandrill, Boats, Parrot,
House, Horses, Liver, Chest -- Section "Construction of training and
testing sets") is sourced from Kaggle / USC-SIPI and needs to be
downloaded separately; that's not available in this offline environment.

As a structural substitute -- 7 natural/textured images + 2 medical
images, matching the paper's own description of images that "vary in
their textures, edges, and structural patterns" plus dedicated medical
imagery -- we use 9 grayscale images bundled with scikit-image:

    Natural / textured (analogous to Barbara, Boat, Parrot, Mandrill...):
        Cameraman, Coins, Astronaut, Chelsea (cat), Moon, Page, Coffee

    Medical (analogous to Chest, Liver):
        Retina  -- a real fundus (back-of-eye) photograph
        Phantom -- the Shepp-Logan phantom, the standard synthetic test
                   image used throughout CT/medical-imaging research

If you obtain the paper's actual images, drop them in ../images/ and load
them with load_image_from_file() instead -- the rest of the pipeline
(noise injection, all 6 filters, metrics) is unchanged either way.
"""

import cv2
import numpy as np
from skimage import data

IMG_SIZE = 256


def _to_gray_uint8(img: np.ndarray) -> np.ndarray:
    """Convert any image (color or float) to 256x256 uint8 grayscale."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.dtype != np.uint8:
        img = img.astype(np.float64)
        img = (img - img.min()) / (img.max() - img.min() + 1e-9)
        img = (img * 255).round().astype(np.uint8)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def load_image_from_file(path: str) -> np.ndarray:
    """Load and resize a local image file to the benchmark size (grayscale)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def load_dataset() -> dict:
    """Return {name: 256x256 uint8 grayscale image} for all 9 benchmark images."""
    raw = {
        "Cameraman": data.camera(),
        "Coins": data.coins(),
        "Astronaut": data.astronaut(),
        "Chelsea": data.chelsea(),
        "Moon": data.moon(),
        "Page": data.page(),
        "Coffee": data.coffee(),
        "Medical_Retina": data.retina(),
        "Medical_Phantom": data.shepp_logan_phantom(),
    }
    return {name: _to_gray_uint8(img) for name, img in raw.items()}
