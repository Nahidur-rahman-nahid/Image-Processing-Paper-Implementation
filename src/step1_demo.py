"""
Step 1 demo: noise injection + PSNR/MSE/SSIM + display, run on a couple of
test images at several noise densities.

This does NOT implement AMF or MDBMF yet -- it only proves the noise model
(noise.py) and the evaluation pipeline (metrics.py, display.py) are correct,
by comparing (original vs noisy) against (original vs a plain OpenCV median
filter) as a throwaway sanity baseline. AMF and MDBMF get built on top of
this exact same pipeline in the next steps.
"""

import cv2
import numpy as np
from skimage import data

from noise import add_salt_pepper_noise
from metrics import all_metrics
from display import show_comparison


def load_test_images() -> dict:
    """Two grayscale 256x256 test images bundled with scikit-image (no
    download needed, good enough to validate the pipeline). Swap these for
    the paper's actual dataset (Barbara, Mandrill, Chest, Liver, ...) later
    via load_image_from_file()."""
    cameraman = cv2.resize(data.camera(), (256, 256))  # sharp edges, natural image
    coins = cv2.resize(data.coins(), (256, 256))        # textured, many small objects
    return {"Cameraman": cameraman, "Coins": coins}


def load_image_from_file(path: str) -> np.ndarray:
    """Load and resize any grayscale image to 256x256, matching the paper's
    experimental setup (Section 'Experimental environments')."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.resize(img, (256, 256))


def main():
    images = load_test_images()
    noise_densities = [0.1, 0.3, 0.5, 0.7, 0.9]  # 10%, 30%, 50%, 70%, 90%

    print(f"{'Image':<12}{'Noise %':<10}{'PSNR(dB)':<12}{'MSE':<12}{'IEF':<12}{'SSIM':<10}")
    print("-" * 66)

    for name, img in images.items():
        for density in noise_densities:
            noisy = add_salt_pepper_noise(img, density, seed=42)

            # Sanity-check baseline only: plain OpenCV median filter.
            # This is NOT the paper's method -- AMF/MDBMF replace this in
            # the next implementation step. Its only job here is to prove
            # metrics improve vs. the raw noisy image, confirming the
            # pipeline itself (noise -> filter -> metrics) is wired correctly.
            denoised_baseline = cv2.medianBlur(noisy, 3)

            m_noisy = all_metrics(img, noisy, noisy)
            m_denoised = all_metrics(img, noisy, denoised_baseline)

            print(f"{name:<12}{int(density*100):<10}{m_denoised['PSNR']:<12.4f}"
                  f"{m_denoised['MSE']:<12.4f}{m_denoised['IEF']:<12.4f}{m_denoised['SSIM']:<10.4f}")

            # Save a visual comparison for a couple of representative densities
            if density in (0.3, 0.7):
                show_comparison(
                    {
                        "Original": img,
                        f"Noisy ({int(density*100)}%)": noisy,
                        "Median Filter (baseline)": denoised_baseline,
                    },
                    suptitle=f"{name} - {int(density*100)}% Salt & Pepper Noise",
                    save_path=f"../outputs/{name}_{int(density*100)}pct.png",
                )


if __name__ == "__main__":
    main()
