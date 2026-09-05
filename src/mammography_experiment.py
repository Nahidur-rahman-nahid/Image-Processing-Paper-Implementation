"""
Real-domain validation: MIAS mammography images (user-downloaded, see
mammography_dataset.py) run through the same noise + 6-method pipeline
used in full_experiment.py.

Two variants, both necessary given the raw-background finding:
  ROI (cropped)  -- 8 images x 5 noise densities (10/30/50/70/90%)
                     the fair way to apply this filter to a mammogram
  RAW (uncropped)-- same 8 images x 3 densities (30/70/90%) only, since
                     we already expect (from the extreme-pixel-fraction
                     check) this to reproduce the phantom-style failure
                     mode -- fewer densities is enough to confirm/quantify
                     it without spending extra runtime on a predictable
                     result.

Outputs: ../outputs/mammography_roi_results.csv, mammography_raw_results.csv,
         plus average-by-method summaries for both.
"""

import time

import pandas as pd

from mammography_dataset import load_roi, load_raw
from noise import add_salt_pepper_noise
from metrics import all_metrics
from smf import standard_median_filter
from amf import adaptive_median_filter
from wmf import weighted_median_filter
from umf import untrimmed_median_filter
from dbmf import decision_based_median_filter
from mdbmf import modified_decision_based_median_filter

METHOD_ORDER = ["AMF", "MF", "WMF", "UMF", "DBMF", "Proposed"]
OUT_DIR = "../outputs"


def run_all_methods(noisy):
    amf_out = adaptive_median_filter(noisy, s_max=21)
    return {
        "AMF": amf_out,
        "MF": standard_median_filter(noisy, window_size=3),
        "WMF": weighted_median_filter(noisy),
        "UMF": untrimmed_median_filter(noisy, window_size=3),
        "DBMF": decision_based_median_filter(noisy, window_size=3),
        "Proposed": modified_decision_based_median_filter(amf_out),
    }


def run_sweep(dataset: dict, densities: list, label: str) -> pd.DataFrame:
    rows = []
    total = len(dataset) * len(densities)
    done = 0
    t0 = time.time()

    for img_name, img in dataset.items():
        for density in densities:
            noisy = add_salt_pepper_noise(img, density, seed=42)
            outputs = run_all_methods(noisy)
            for method in METHOD_ORDER:
                m = all_metrics(img, noisy, outputs[method])
                rows.append({
                    "Image": img_name, "NoiseDensity": int(density * 100),
                    "Method": method, **m,
                })
            done += 1
            print(f"[{label} {done}/{total}] {img_name} @ {int(density*100)}% "
                  f"(elapsed {time.time()-t0:.1f}s)", flush=True)

    return pd.DataFrame(rows)


def main():
    roi_dataset = load_roi()
    raw_dataset = load_raw()

    df_roi = run_sweep(roi_dataset, [0.1, 0.3, 0.5, 0.7, 0.9], "ROI")
    df_roi.to_csv(f"{OUT_DIR}/mammography_roi_results.csv", index=False)

    df_raw = run_sweep(raw_dataset, [0.3, 0.7, 0.9], "RAW")
    df_raw.to_csv(f"{OUT_DIR}/mammography_raw_results.csv", index=False)

    avg_roi = df_roi.groupby("Method")[["PSNR", "MSE", "IEF", "SSIM"]].mean().reindex(METHOD_ORDER)
    avg_raw = df_raw.groupby("Method")[["PSNR", "MSE", "IEF", "SSIM"]].mean().reindex(METHOD_ORDER)

    avg_roi.to_csv(f"{OUT_DIR}/mammography_roi_avg_by_method.csv")
    avg_raw.to_csv(f"{OUT_DIR}/mammography_raw_avg_by_method.csv")

    print("\n=== MIAS Mammography -- ROI (cropped), 8 images x 5 densities ===")
    print(avg_roi.round(4).to_string())
    print("\n=== MIAS Mammography -- RAW (uncropped), 8 images x 3 densities ===")
    print(avg_raw.round(4).to_string())
    print("\nDone.")


if __name__ == "__main__":
    main()
