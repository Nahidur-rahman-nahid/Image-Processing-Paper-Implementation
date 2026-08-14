"""
Step 4 demo: full comparison -- SMF vs AMF vs DBMF vs Proposed (AMF+MDBMF),
all implemented from scratch, evaluated on the validated noise + metrics
pipeline.

Goal: reproduce the paper's central claim -- that the hybrid AMF+MDBMF
outperforms all standalone methods, with the gap being most visible at
high noise densities (60-90%), because MDBMF mops up the residual 0/255
pixels that AMF's window-based operation alone could not resolve.

We also report how many pixels MDBMF actually changed relative to AMF's
own output, as a direct sanity check that MDBMF is doing genuine residual
cleanup (not just leaving AMF's output untouched, and not rewriting the
whole image either).
"""

import cv2
import numpy as np
from skimage import data

from noise import add_salt_pepper_noise
from metrics import all_metrics
from display import show_comparison
from smf import standard_median_filter
from amf import adaptive_median_filter
from dbmf import decision_based_median_filter
from mdbmf import modified_decision_based_median_filter


def load_test_images() -> dict:
    cameraman = cv2.resize(data.camera(), (256, 256))
    coins = cv2.resize(data.coins(), (256, 256))
    return {"Cameraman": cameraman, "Coins": coins}


def main():
    images = load_test_images()
    noise_densities = [0.1, 0.3, 0.5, 0.7, 0.9]

    header = f"{'Image':<12}{'Noise %':<9}{'Method':<10}{'PSNR(dB)':<11}{'MSE':<11}{'IEF':<10}{'SSIM':<8}"
    print(header)
    print("-" * len(header))

    for name, img in images.items():
        for density in noise_densities:
            noisy = add_salt_pepper_noise(img, density, seed=42)

            smf_out = standard_median_filter(noisy, window_size=3)
            amf_out = adaptive_median_filter(noisy, s_max=21)
            dbmf_out = decision_based_median_filter(noisy, window_size=3)
            proposed_out = modified_decision_based_median_filter(amf_out)  # AMF -> MDBMF

            pixels_changed_by_mdbmf = int(np.sum(proposed_out != amf_out))
            remaining_extremes_before = int(np.sum((amf_out == 0) | (amf_out == 255)))
            remaining_extremes_after = int(np.sum((proposed_out == 0) | (proposed_out == 255)))

            results = {
                "SMF": all_metrics(img, noisy, smf_out),
                "AMF": all_metrics(img, noisy, amf_out),
                "DBMF": all_metrics(img, noisy, dbmf_out),
                "Proposed": all_metrics(img, noisy, proposed_out),
            }

            pct = int(density * 100)
            for k, (method, m) in enumerate(results.items()):
                label_img = name if k == 0 else ""
                label_pct = pct if k == 0 else ""
                print(f"{str(label_img):<12}{str(label_pct):<9}{method:<10}"
                      f"{m['PSNR']:<11.4f}{m['MSE']:<11.4f}{m['IEF']:<10.4f}{m['SSIM']:<8.4f}")

            print(f"{'':<12}{'':<9}   -> MDBMF changed {pixels_changed_by_mdbmf} px "
                  f"| residual 0/255 pixels: {remaining_extremes_before} (after AMF) "
                  f"-> {remaining_extremes_after} (after MDBMF)")

            if density in (0.3, 0.7, 0.9):
                show_comparison(
                    {
                        "Original": img,
                        f"Noisy ({pct}%)": noisy,
                        "SMF": smf_out,
                        "AMF": amf_out,
                        "DBMF": dbmf_out,
                        "Proposed (AMF+MDBMF)": proposed_out,
                    },
                    suptitle=f"{name} - {pct}% Salt & Pepper Noise: All Methods",
                    save_path=f"../outputs/{name}_{pct}pct_ALL_METHODS.png",
                )


if __name__ == "__main__":
    main()
