"""
Generalization check: repeats the DRIVE combined-method experiment
(drive_combined_experiment.py) on the second, independent HRF retina
dataset (dataset2_dataset.py) -- same 8 noise scenarios, same 3 methods,
same trained models (no retraining). If the win pattern found on DRIVE
(AMF+MDBMF wins pure low/mid S&P, Combined wins everything else,
Combined beats CNN-alone everywhere) also holds here, that is real
evidence the method generalizes rather than being an artifact of one
dataset.
"""

import time

import pandas as pd

from dataset2_dataset import load_dataset2
from mixed_noise import add_mixed_noise
from metrics import all_metrics
from hybrid import hybrid_denoise
from combined_hybrid import cnn_alone_denoise, combined_denoise

SCENARIOS = {
    "SP_30": (0.3, 0.0),
    "SP_70": (0.7, 0.0),
    "SP_90": (0.9, 0.0),
    "Gaussian_15": (0.0, 15.0),
    "Gaussian_25": (0.0, 25.0),
    "Mixed_30sp_15g": (0.3, 15.0),
    "Mixed_50sp_20g": (0.5, 20.0),
    "Mixed_70sp_25g": (0.7, 25.0),
}
METHOD_ORDER = ["AMF+MDBMF (base paper)", "CNN alone (HDRNet-style)", "Combined (proposed)"]
OUT_DIR = "../outputs"


def main():
    dataset = load_dataset2()
    image_names = list(dataset.keys())  # all 45 HRF images

    rows = []
    total = len(image_names) * len(SCENARIOS)
    done = 0
    t0 = time.time()

    for img_name in image_names:
        img = dataset[img_name]
        for scenario_name, (sp, g) in SCENARIOS.items():
            noisy = add_mixed_noise(img, sp, g, seed=42)

            amf_mdbmf_out = hybrid_denoise(noisy)
            cnn_out = cnn_alone_denoise(noisy)
            combined_out = combined_denoise(noisy)

            for method, output in zip(METHOD_ORDER, [amf_mdbmf_out, cnn_out, combined_out]):
                m = all_metrics(img, noisy, output)
                rows.append({"Image": img_name, "Scenario": scenario_name,
                             "Method": method, **m})

            done += 1
            print(f"[{done}/{total}] {img_name} / {scenario_name} "
                  f"(elapsed {time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/dataset2_combined_results.csv", index=False)

    avg = df.groupby(["Scenario", "Method"])[["PSNR", "MSE", "IEF", "SSIM"]].mean()
    avg = avg.reindex(SCENARIOS.keys(), level="Scenario").reindex(METHOD_ORDER, level="Method")
    avg.to_csv(f"{OUT_DIR}/dataset2_combined_avg_by_scenario.csv")
    print(f"\n=== Average across {len(image_names)} Dataset2 (HRF) images, per scenario ===")
    print(avg.round(4).to_string())


if __name__ == "__main__":
    main()
