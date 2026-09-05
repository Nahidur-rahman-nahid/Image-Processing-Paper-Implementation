"""
The core experiment for the new proposed method: evaluates, on the Retina
domain (held out entirely from CNN training -- see train_cnn.py),

    AMF+MDBMF alone        (the base paper's method, Ullah et al. 2025)
    CNN alone               ("current best" domain-specific approach,
                             emulating HDRNet, Optik 2025)
    Combined (proposed)     AMF+MDBMF -> CNN refinement (this extension's
                             new contribution)

across all 5 noise densities, to test whether the combination beats both
components individually.
"""

import pandas as pd

from dataset import load_dataset
from noise import add_salt_pepper_noise
from metrics import all_metrics
from hybrid import hybrid_denoise
from combined_hybrid import cnn_alone_denoise, combined_denoise

DENSITIES = [0.1, 0.3, 0.5, 0.7, 0.9]
METHOD_ORDER = ["AMF+MDBMF (base paper)", "CNN alone (HDRNet-style)", "Combined (proposed)"]
OUT_DIR = "../outputs"


def main():
    dataset = load_dataset()
    retina = dataset["Medical_Retina"]

    rows = []
    for density in DENSITIES:
        noisy = add_salt_pepper_noise(retina, density, seed=42)

        amf_mdbmf_out = hybrid_denoise(noisy)
        cnn_out = cnn_alone_denoise(noisy)
        combined_out = combined_denoise(noisy)

        for method, output in zip(METHOD_ORDER, [amf_mdbmf_out, cnn_out, combined_out]):
            m = all_metrics(retina, noisy, output)
            rows.append({"NoiseDensity": int(density * 100), "Method": method, **m})
            print(f"{int(density*100)}%  {method:<28} PSNR={m['PSNR']:.3f}  "
                  f"MSE={m['MSE']:.3f}  IEF={m['IEF']:.3f}  SSIM={m['SSIM']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/retina_combined_results.csv", index=False)

    avg = df.groupby("Method")[["PSNR", "MSE", "IEF", "SSIM"]].mean().reindex(METHOD_ORDER)
    avg.to_csv(f"{OUT_DIR}/retina_combined_avg.csv")
    print("\n=== Average across all 5 noise densities (Retina domain) ===")
    print(avg.round(4).to_string())


if __name__ == "__main__":
    main()
