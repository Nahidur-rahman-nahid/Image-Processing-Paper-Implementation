"""
The core experiment for the new proposed method: evaluates, on 10 real
DRIVE fundus photographs (held out from CNN training entirely -- see
train_cnn.py), across THREE noise regimes:

    Pure salt-and-pepper  -- AMF+MDBMF's proven specialty (base paper)
    Pure Gaussian         -- HDRNet's proven specialty (the paper this
                             extension combines with)
    Mixed (both at once)  -- the realistic condition motivating this
                             extension in the first place

three methods:

    AMF+MDBMF alone        (Ullah et al. 2025)
    CNN alone               (HDRNet-style, this reimplementation)
    Combined (proposed)     AMF+MDBMF -> CNN refinement

Expected/hypothesis being tested: AMF+MDBMF should win under pure S&P,
CNN should win under pure Gaussian, and Combined should win (or at least
match the best of the two) under the mixed condition -- if that holds,
it's a properly-motivated result for the "new paper" extension, not
just noise thrown at three methods hoping one wins.
"""

import time

import pandas as pd

from drive_dataset import load_drive_dataset
from mixed_noise import add_mixed_noise
from metrics import all_metrics
from hybrid import hybrid_denoise
from combined_hybrid import cnn_alone_denoise, combined_denoise

# name -> (sp_density, gaussian_sigma)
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
N_IMAGES = 10  # sample of the 40 DRIVE images, for manageable runtime


def main():
    dataset = load_drive_dataset()
    image_names = list(dataset.keys())[:N_IMAGES]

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
    df.to_csv(f"{OUT_DIR}/drive_combined_results.csv", index=False)

    avg = df.groupby(["Scenario", "Method"])[["PSNR", "MSE", "IEF", "SSIM"]].mean()
    avg = avg.reindex(SCENARIOS.keys(), level="Scenario").reindex(METHOD_ORDER, level="Method")
    avg.to_csv(f"{OUT_DIR}/drive_combined_avg_by_scenario.csv")
    print(f"\n=== Average across {len(image_names)} DRIVE images, per scenario ===")
    print(avg.round(4).to_string())


if __name__ == "__main__":
    main()
