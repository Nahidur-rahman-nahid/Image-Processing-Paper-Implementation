"""
Visual comparison grids for the extension work, repeated on the second
independent retina dataset (HRF, see dataset2_dataset.py) to check the
DRIVE findings generalize to unseen images from a totally different
source. Same layout, same scenarios, same trained models as
drive_visual_comparison.py -- no retraining, this is a pure
generalization check.

One representative image per HRF condition (healthy / glaucoma /
diabetic retinopathy) x the 4 scenarios that best tell the story:

  SP_90            -- Combined edges out AMF+MDBMF even in its own specialty
  Gaussian_25       -- Combined wins clearly, CNN alone is weak
  Mixed_50sp_20g    -- the core hypothesis: Combined wins decisively
  Mixed_70sp_25g    -- most extreme mixed condition, AMF+MDBMF collapses
"""

from dataset2_dataset import load_dataset2
from mixed_noise import add_mixed_noise
from hybrid import hybrid_denoise
from combined_hybrid import cnn_alone_denoise, combined_denoise
from display import show_comparison

SCENARIOS = {
    "SP_70": (0.7, 0.0),
    "SP_80": (0.8, 0.0),
    "SP_90": (0.9, 0.0),
    "Gaussian_25": (0.0, 25.0),
    "Mixed_40sp_20g": (0.4, 20.0),
    "Mixed_50sp_20g": (0.5, 20.0),
    "Mixed_70sp_25g": (0.7, 25.0),
}
IMAGE_NAMES = ["Dataset2_01_h", "Dataset2_01_g", "Dataset2_01_dr"]


def main():
    dataset = load_dataset2()

    for img_name in IMAGE_NAMES:
        img = dataset[img_name]
        for scenario_name, (sp, g) in SCENARIOS.items():
            noisy = add_mixed_noise(img, sp, g, seed=42)

            amf_mdbmf_out = hybrid_denoise(noisy)
            cnn_out = cnn_alone_denoise(noisy)
            combined_out = combined_denoise(noisy)

            show_comparison(
                {
                    "Original": img,
                    "Noisy": noisy,
                    "AMF+MDBMF": amf_mdbmf_out,
                    "CNN alone (HDRNet-style)": cnn_out,
                    "Combined (proposed)": combined_out,
                },
                suptitle=f"{img_name} - {scenario_name}: AMF+MDBMF vs CNN vs Combined",
                save_path=f"../outputs/{img_name}_{scenario_name}_EXTENSION.png",
            )
            print(f"saved {img_name}_{scenario_name}_EXTENSION.png", flush=True)


if __name__ == "__main__":
    main()
