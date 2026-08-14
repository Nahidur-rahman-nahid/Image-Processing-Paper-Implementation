"""
Step 3 demo: SMF vs AMF vs DBMF, all implemented from scratch, evaluated on
the same validated noise + metrics pipeline.

Goal: reproduce the paper's claim that DBMF preserves detail better than
SMF at low/moderate noise (it doesn't touch clean pixels) but, because it
uses a single fixed 3x3 window with no adaptive growth, it degrades sharply
at high noise density -- often worse than AMF once density passes ~50-60%
(see the paper's own Table 4: at 90% noise, AMF PSNR=31.02 dB but DBMF
PSNR=8.87 dB).

MDBMF (the paper's actual contribution) is built next, on top of AMF's
output, to fix exactly this weakness.
"""

import cv2
from skimage import data

from noise import add_salt_pepper_noise
from metrics import all_metrics
from display import show_comparison
from smf import standard_median_filter
from amf import adaptive_median_filter
from dbmf import decision_based_median_filter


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

            smf_out = standard_median_filter(noisy, window_size=3)
            amf_out = adaptive_median_filter(noisy, s_max=21)
            dbmf_out = decision_based_median_filter(noisy, window_size=3)

            results = {
                "SMF": all_metrics(img, noisy, smf_out),
                "AMF": all_metrics(img, noisy, amf_out),
                "DBMF": all_metrics(img, noisy, dbmf_out),
            }

            pct = int(density * 100)
            for k, (method, m) in enumerate(results.items()):
                label_img = name if k == 0 else ""
                label_pct = pct if k == 0 else ""
                print(f"{str(label_img):<12}{str(label_pct):<9}{method:<8}"
                      f"{m['PSNR']:<11.4f}{m['MSE']:<11.4f}{m['IEF']:<10.4f}{m['SSIM']:<8.4f}")

            if density in (0.3, 0.7, 0.9):
                show_comparison(
                    {
                        "Original": img,
                        f"Noisy ({pct}%)": noisy,
                        "SMF": smf_out,
                        "AMF": amf_out,
                        "DBMF": dbmf_out,
                    },
                    suptitle=f"{name} - {pct}% Salt & Pepper Noise: SMF vs AMF vs DBMF",
                    save_path=f"../outputs/{name}_{pct}pct_SMF_AMF_DBMF.png",
                )


if __name__ == "__main__":
    main()
