"""
Step 5 demo: full six-method comparison, matching the exact column layout
the paper itself uses in Tables 2-9 (Images | Noise% | AMF | MF | WMF |
UMF | DBMF | Proposed). All six filters are implemented from scratch:

    MF   (smf.py)    -- fixed-window median filter
    AMF  (amf.py)    -- adaptive window growth, two-level decision
    WMF  (wmf.py)    -- weighted (center-emphasized) median filter
    UMF  (umf.py)    -- decision filter, median excludes 0s/255s
    DBMF (dbmf.py)   -- decision filter, fixed 3x3, plain median
    Proposed (hybrid.py) -- AMF -> MDBMF

This produces a table directly comparable in structure to the paper's
Table 4 / Fig. 7-10, and saves a full side-by-side visual comparison for
representative noise densities.
"""

import cv2
import numpy as np
from skimage import data

from noise import add_salt_pepper_noise
from metrics import all_metrics
from display import show_comparison
from smf import standard_median_filter
from amf import adaptive_median_filter
from wmf import weighted_median_filter
from umf import untrimmed_median_filter
from dbmf import decision_based_median_filter
from mdbmf import modified_decision_based_median_filter


def load_test_images() -> dict:
    cameraman = cv2.resize(data.camera(), (256, 256))
    coins = cv2.resize(data.coins(), (256, 256))
    return {"Cameraman": cameraman, "Coins": coins}


def run_all_methods(noisy: np.ndarray) -> dict:
    """Run all six methods on one noisy image and return {name: output}."""
    amf_out = adaptive_median_filter(noisy, s_max=21)
    return {
        "AMF": amf_out,
        "MF": standard_median_filter(noisy, window_size=3),
        "WMF": weighted_median_filter(noisy),
        "UMF": untrimmed_median_filter(noisy, window_size=3),
        "DBMF": decision_based_median_filter(noisy, window_size=3),
        "Proposed": modified_decision_based_median_filter(amf_out),  # reuse AMF output
    }


def main():
    images = load_test_images()
    noise_densities = [0.1, 0.3, 0.5, 0.7, 0.9]
    method_order = ["AMF", "MF", "WMF", "UMF", "DBMF", "Proposed"]

    header = f"{'Image':<12}{'Noise %':<9}{'Method':<10}{'PSNR(dB)':<11}{'MSE':<11}{'IEF':<10}{'SSIM':<8}"
    print(header)
    print("-" * len(header))

    for name, img in images.items():
        for density in noise_densities:
            noisy = add_salt_pepper_noise(img, density, seed=42)
            outputs = run_all_methods(noisy)

            pct = int(density * 100)
            for k, method in enumerate(method_order):
                m = all_metrics(img, noisy, outputs[method])
                label_img = name if k == 0 else ""
                label_pct = pct if k == 0 else ""
                print(f"{str(label_img):<12}{str(label_pct):<9}{method:<10}"
                      f"{m['PSNR']:<11.4f}{m['MSE']:<11.4f}{m['IEF']:<10.4f}{m['SSIM']:<8.4f}")

            if density in (0.3, 0.7, 0.9):
                show_comparison(
                    {
                        "Original": img,
                        f"Noisy ({pct}%)": noisy,
                        **{m: outputs[m] for m in method_order},
                    },
                    suptitle=f"{name} - {pct}% Noise: AMF/MF/WMF/UMF/DBMF/Proposed",
                    save_path=f"../outputs/{name}_{pct}pct_SIX_METHODS.png",
                )


if __name__ == "__main__":
    main()
