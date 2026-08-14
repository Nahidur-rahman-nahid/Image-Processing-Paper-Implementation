"""
Post-processing for the full_experiment.py sweep.

Finding uncovered during the sweep: the Shepp-Logan phantom
(Medical_Phantom) has 61% of its CLEAN pixels already exactly at 0 or
255 (checked directly against dataset.py's output), versus 0.0-1.3% for
every other one of the 9 benchmark images. Every filter implemented here
-- SMF/AMF/WMF/UMF/DBMF and especially MDBMF -- fundamentally assumes a
pixel value of exactly 0 or 255 means INJECTED noise, never legitimate
image content (that assumption is baked directly into every filter's
decision rule, and into MDBMF's whole strategy of "replace any 0/255
pixel using neighbors, excluding 0/255 values from the replacement").
That assumption is safe for ordinary photographs but is badly violated by
the phantom's huge flat black background plus saturated bright ellipses,
so MDBMF actively HURTS quality there: it keeps trying to "fix" pixels
that were never noise, runs out of genuinely clean neighbors, and falls
back to propagating incorrect values.

This script reports BOTH:
  1. The full 9-image average (as already saved by full_experiment.py to
     avg_by_method.csv) -- includes this known-bad-fit case.
  2. An 8-image average EXCLUDING Medical_Phantom -- the fair,
     apples-to-apples comparison for images that actually satisfy the
     noise model's assumptions, matching the spirit of the paper's own
     benchmark set (ordinary photographs + Chest/Liver -- none of which
     have large flat 0/255 regions).
"""

import pandas as pd
import matplotlib.pyplot as plt

METHOD_ORDER = ["AMF", "MF", "WMF", "UMF", "DBMF", "Proposed"]
OUT_DIR = "../outputs"


def summarize(df: pd.DataFrame, label: str, suffix: str) -> pd.DataFrame:
    avg = df.groupby("Method")[["PSNR", "MSE", "IEF", "SSIM"]].mean().reindex(METHOD_ORDER)
    avg.to_csv(f"{OUT_DIR}/avg_by_method_{suffix}.csv")
    print(f"\n=== {label} ===")
    print(avg.round(4).to_string())
    return avg


def plot_metric_vs_noise(df: pd.DataFrame, metric: str, suffix: str, title_suffix: str):
    grouped = df.groupby(["Method", "NoiseDensity"])[metric].mean().reset_index()
    plt.figure(figsize=(7, 5))
    for method in METHOD_ORDER:
        sub = grouped[grouped["Method"] == method].sort_values("NoiseDensity")
        style = "--o" if method == "Proposed" else "-o"
        lw = 2.5 if method == "Proposed" else 1.5
        plt.plot(sub["NoiseDensity"], sub[metric], style, label=method, linewidth=lw)
    plt.xlabel("Noise Density (%)")
    plt.ylabel(metric)
    plt.title(f"Average {metric} vs Noise Density {title_suffix}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = f"{OUT_DIR}/avg_vs_noise__{metric}__{suffix}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def main():
    df = pd.read_csv(f"{OUT_DIR}/full_results.csv")

    df_all9 = df
    df_excl_phantom = df[df["Image"] != "Medical_Phantom"]

    summarize(df_all9, "All 9 images (includes Shepp-Logan phantom)", "all9")
    summarize(df_excl_phantom, "8 images, excluding Medical_Phantom (fair comparison)", "excl_phantom")

    for metric in ["PSNR", "MSE", "IEF", "SSIM"]:
        plot_metric_vs_noise(df_excl_phantom, metric, "excl_phantom", "(8 natural/photographic images)")

    # Make the Proposed vs AMF gap explicit at the noise levels the paper
    # emphasizes most (70%, 90%), across all 9 images including the phantom.
    high_noise = df[df["NoiseDensity"].isin([70, 90])]
    pivot = high_noise[high_noise["Method"].isin(["AMF", "Proposed"])].pivot_table(
        index=["Image", "NoiseDensity"], columns="Method", values="PSNR"
    )
    pivot["Proposed_minus_AMF"] = pivot["Proposed"] - pivot["AMF"]
    pivot.to_csv(f"{OUT_DIR}/amf_vs_proposed_highnoise.csv")
    print("\n=== Proposed vs AMF at 70%/90% noise, PSNR (dB) ===")
    print(pivot.round(3).to_string())


if __name__ == "__main__":
    main()
