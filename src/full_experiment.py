"""
Step 7: Full experimental sweep across the 9-image benchmark dataset,
matching the paper's overall evaluation structure (Tables 2-11, Figs 7-18):

  - all 9 images x several salt-and-pepper noise densities
  - all 6 methods: AMF, MF, WMF, UMF, DBMF, Proposed (AMF+MDBMF)
  - PSNR, MSE, IEF, SSIM for every (image, density, method) combination

Outputs (written to ../outputs/):
  full_results.csv        raw per-image, per-density, per-method metrics
  avg_by_method.csv        metrics averaged over ALL images/densities per
                            method (reproduces the paper's Table 11 style
                            "Comparative Evaluation (Average values)")
  avg_vs_noise__*.png       metric vs noise density, one line per method,
                            averaged across all 9 images (paper's Fig 7-10
                            style)
  avg_bar__*.png           bar chart of the single average value per
                            method (paper's Fig 13-18 style)

Note: the paper sweeps noise density in 10% increments (10-90%, 9 levels).
We use 5 representative levels (10/30/50/70/90%) here to keep the full
9-image sweep's runtime reasonable -- the AMF/UMF loops are pure-Python
and the slowest part of the pipeline. Change NOISE_DENSITIES below to
range(10, 100, 10) for the exact 9-level sweep if you have time to spare.
"""

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataset import load_dataset
from noise import add_salt_pepper_noise
from metrics import all_metrics
from smf import standard_median_filter
from amf import adaptive_median_filter
from wmf import weighted_median_filter
from umf import untrimmed_median_filter
from dbmf import decision_based_median_filter
from mdbmf import modified_decision_based_median_filter

NOISE_DENSITIES = [0.1, 0.3, 0.5, 0.7, 0.9]
METHOD_ORDER = ["AMF", "MF", "WMF", "UMF", "DBMF", "Proposed"]
OUT_DIR = "../outputs"


def run_all_methods(noisy: np.ndarray) -> dict:
    amf_out = adaptive_median_filter(noisy, s_max=21)
    return {
        "AMF": amf_out,
        "MF": standard_median_filter(noisy, window_size=3),
        "WMF": weighted_median_filter(noisy),
        "UMF": untrimmed_median_filter(noisy, window_size=3),
        "DBMF": decision_based_median_filter(noisy, window_size=3),
        "Proposed": modified_decision_based_median_filter(amf_out),
    }


def run_sweep() -> pd.DataFrame:
    dataset = load_dataset()
    rows = []
    total_combos = len(dataset) * len(NOISE_DENSITIES)
    done = 0
    t_start = time.time()

    for img_name, img in dataset.items():
        for density in NOISE_DENSITIES:
            noisy = add_salt_pepper_noise(img, density, seed=42)
            outputs = run_all_methods(noisy)

            for method in METHOD_ORDER:
                m = all_metrics(img, noisy, outputs[method])
                rows.append({
                    "Image": img_name,
                    "NoiseDensity": int(density * 100),
                    "Method": method,
                    "PSNR": m["PSNR"],
                    "MSE": m["MSE"],
                    "IEF": m["IEF"],
                    "SSIM": m["SSIM"],
                })

            done += 1
            elapsed = time.time() - t_start
            print(f"[{done}/{total_combos}] {img_name} @ {int(density*100)}% done "
                  f"(elapsed {elapsed:.1f}s)", flush=True)

    return pd.DataFrame(rows)


def save_average_table(df: pd.DataFrame):
    avg = df.groupby("Method")[["PSNR", "MSE", "IEF", "SSIM"]].mean()
    avg = avg.reindex(METHOD_ORDER)
    avg.to_csv(f"{OUT_DIR}/avg_by_method.csv")
    print("\n=== Average metrics across all 9 images x 5 noise densities ===")
    print(avg.round(4).to_string())
    return avg


def plot_metric_vs_noise(df: pd.DataFrame, metric: str):
    grouped = df.groupby(["Method", "NoiseDensity"])[metric].mean().reset_index()

    plt.figure(figsize=(7, 5))
    for method in METHOD_ORDER:
        sub = grouped[grouped["Method"] == method].sort_values("NoiseDensity")
        style = "--o" if method == "Proposed" else "-o"
        linewidth = 2.5 if method == "Proposed" else 1.5
        plt.plot(sub["NoiseDensity"], sub[metric], style, label=method, linewidth=linewidth)

    plt.xlabel("Noise Density (%)")
    plt.ylabel(metric)
    plt.title(f"Average {metric} vs Noise Density (across 9 benchmark images)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = f"{OUT_DIR}/avg_vs_noise__{metric}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_average_bar(avg: pd.DataFrame, metric: str):
    plt.figure(figsize=(7, 5))
    colors = ["tab:red" if m == "Proposed" else "tab:blue" for m in avg.index]
    plt.bar(avg.index, avg[metric], color=colors)
    plt.ylabel(metric)
    plt.title(f"Average {metric} by Method (all images/densities)")
    plt.xticks(rotation=20)
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    path = f"{OUT_DIR}/avg_bar__{metric}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def main():
    print(f"Running full sweep: 9 images x {len(NOISE_DENSITIES)} densities x {len(METHOD_ORDER)} methods...")
    df = run_sweep()
    df.to_csv(f"{OUT_DIR}/full_results.csv", index=False)
    print(f"\nSaved raw results: {OUT_DIR}/full_results.csv ({len(df)} rows)")

    avg = save_average_table(df)

    for metric in ["PSNR", "MSE", "IEF", "SSIM"]:
        plot_metric_vs_noise(df, metric)
        plot_average_bar(avg, metric)

    print("\nDone.")


if __name__ == "__main__":
    main()
