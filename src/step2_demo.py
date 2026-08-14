"""
Step 2 demo: Standard Median Filter (SMF) vs Adaptive Median Filter (AMF),
both implemented from scratch, evaluated with the same noise + metrics
pipeline validated in step1_demo.py.

Goal: reproduce the paper's own observation (see "Observations based on
Table 1" -- moderate/high noise density sections) that AMF clearly
outperforms SMF once noise density climbs past ~30-40%, while at very low
density (10%) they are closer together.

This replaces step1_demo.py's throwaway cv2.medianBlur baseline with our
own validated SMF implementation, and adds the real AMF algorithm. MDBMF
(the paper's actual contribution) is built on top of AMF's output in the
next step.
"""

import time

import cv2
import numpy as np
from skimage import data

from noise import add_salt_pepper_noise
from metrics import all_metrics
from display import show_comparison
from smf import standard_median_filter
from amf import adaptive_median_filter


def load_test_images() -> dict:
    cameraman = cv2.resize(data.camera(), (256, 256))
    coins = cv2.resize(data.coins(), (256, 256))
    return {"Cameraman": cameraman, "Coins": coins}


def main():
    images = load_test_images()
    noise_densities = [0.1, 0.3, 0.5, 0.7, 0.9]

    header = f"{'Image':<12}{'Noise %':<9}{'Method':<8}{'PSNR(dB)':<11}{'MSE':<11}{'IEF':<10}{'SSIM':<8}"
    print(header)
    print("-" * len(header))

    for name, img in images.items():
        for density in noise_densities:
            noisy = add_salt_pepper_noise(img, density, seed=42)

            t0 = time.time()
            smf_out = standard_median_filter(noisy, window_size=3)
            t_smf = time.time() - t0

            t0 = time.time()
            amf_out = adaptive_median_filter(noisy, s_max=21)
            t_amf = time.time() - t0

            m_smf = all_metrics(img, noisy, smf_out)
            m_amf = all_metrics(img, noisy, amf_out)

            pct = int(density * 100)
            print(f"{name:<12}{pct:<9}{'SMF':<8}{m_smf['PSNR']:<11.4f}{m_smf['MSE']:<11.4f}"
                  f"{m_smf['IEF']:<10.4f}{m_smf['SSIM']:<8.4f}  ({t_smf:.2f}s)")
            print(f"{'':<12}{'':<9}{'AMF':<8}{m_amf['PSNR']:<11.4f}{m_amf['MSE']:<11.4f}"
                  f"{m_amf['IEF']:<10.4f}{m_amf['SSIM']:<8.4f}  ({t_amf:.2f}s)")

            if density in (0.3, 0.7):
                show_comparison(
                    {
                        "Original": img,
                        f"Noisy ({pct}%)": noisy,
                        "SMF": smf_out,
                        "AMF": amf_out,
                    },
                    suptitle=f"{name} - {pct}% Salt & Pepper Noise: SMF vs AMF",
                    save_path=f"../outputs/{name}_{pct}pct_SMF_vs_AMF.png",
                )


if __name__ == "__main__":
    main()
