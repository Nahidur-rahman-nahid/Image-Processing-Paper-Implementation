"""
Trains two HDRNetLite models on our 7 "natural" training images
(Cameraman, Coins, Astronaut, Chelsea, Moon, Page, Coffee -- dataset.py,
Medical_Retina and Medical_Phantom deliberately held out so the DRIVE
retina domain evaluation is a genuine, unseen test set):

  cnn_alone.pt    -- trained on (mixed_noisy, clean) patch pairs.
                     Represents the CNN specialist applied on its own.

  cnn_refiner.pt  -- trained on (AMF+MDBMF(mixed_noisy), clean) patch pairs.
                     This is the new proposed method's second stage: the
                     CNN learns to clean up the residual Gaussian-type
                     noise left after AMF+MDBMF has stripped the impulse
                     (salt-and-pepper) component.

Training noise is sampled across THREE regimes per (image, sample) draw --
pure salt-and-pepper, pure Gaussian, and mixed -- so both models see and
can handle all three conditions the evaluation will test (see
mixed_noise.py for the reasoning behind testing all three rather than
only salt-and-pepper).
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

torch.set_num_threads(os.cpu_count())

from dataset import load_dataset
from mixed_noise import add_mixed_noise
from hybrid import hybrid_denoise
from cnn_denoiser import HDRNetLite

PATCH_SIZE = 64
PATCHES_PER_PAIR = 20
SAMPLES_PER_IMAGE = 8
EPOCHS = 12
BATCH_SIZE = 32
LR = 1e-3
TRAIN_IMAGE_NAMES = ["Cameraman", "Coins", "Astronaut", "Chelsea", "Moon", "Page", "Coffee"]


def sample_noise_params(rng: np.random.Generator):
    """Randomly draw (sp_density, gaussian_sigma) covering pure S&P, pure
    Gaussian, and mixed regimes with roughly equal representation."""
    regime = rng.choice(["sp", "gaussian", "mixed"])
    if regime == "sp":
        return float(rng.uniform(0.1, 0.9)), 0.0
    elif regime == "gaussian":
        return 0.0, float(rng.uniform(10, 35))
    else:
        return float(rng.uniform(0.1, 0.7)), float(rng.uniform(10, 30))


def extract_random_patches(input_img: np.ndarray, clean_img: np.ndarray, n: int, rng: np.random.Generator):
    h, w = clean_img.shape
    patches_in, patches_out = [], []
    for _ in range(n):
        y = rng.integers(0, h - PATCH_SIZE + 1)
        x = rng.integers(0, w - PATCH_SIZE + 1)
        patches_in.append(input_img[y:y + PATCH_SIZE, x:x + PATCH_SIZE])
        patches_out.append(clean_img[y:y + PATCH_SIZE, x:x + PATCH_SIZE])
    return patches_in, patches_out


def build_dataset(variant: str, seed: int = 0):
    """variant: 'noisy' (CNN-alone input) or 'amf_mdbmf' (CNN-refiner input)."""
    rng = np.random.default_rng(seed)
    dataset = load_dataset()
    inputs, targets = [], []

    t0 = time.time()
    for name in TRAIN_IMAGE_NAMES:
        clean = dataset[name]
        for _ in range(SAMPLES_PER_IMAGE):
            sp_density, gaussian_sigma = sample_noise_params(rng)
            noisy = add_mixed_noise(clean, sp_density, gaussian_sigma, seed=int(rng.integers(0, 2**31)))
            model_input = noisy if variant == "noisy" else hybrid_denoise(noisy)
            p_in, p_out = extract_random_patches(model_input, clean, PATCHES_PER_PAIR, rng)
            inputs.extend(p_in)
            targets.extend(p_out)
        print(f"  [{variant}] {name} done (elapsed {time.time()-t0:.1f}s)", flush=True)

    inputs = np.stack(inputs).astype(np.float32) / 255.0
    targets = np.stack(targets).astype(np.float32) / 255.0
    inputs = torch.from_numpy(inputs).unsqueeze(1)   # (N,1,H,W)
    targets = torch.from_numpy(targets).unsqueeze(1)
    return inputs, targets


def train_model(inputs: torch.Tensor, targets: torch.Tensor, save_path: str, label: str):
    model = HDRNetLite()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    n = inputs.shape[0]
    t0 = time.time()
    for epoch in range(EPOCHS):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            batch_in, batch_out = inputs[idx], targets[idx]

            optimizer.zero_grad()
            pred = model(batch_in)
            loss = loss_fn(pred, batch_out)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)

        epoch_loss /= n
        if (epoch + 1) % 3 == 0 or epoch == 0:
            print(f"  [{label}] epoch {epoch+1}/{EPOCHS}  MSE={epoch_loss:.6f}  "
                  f"(elapsed {time.time()-t0:.1f}s)", flush=True)

    torch.save(model.state_dict(), save_path)
    print(f"Saved: {save_path}")
    return model


def main():
    print("Building training data (CNN-alone: raw mixed-noisy input)...")
    inputs_alone, targets_alone = build_dataset("noisy", seed=1)
    print(f"  {inputs_alone.shape[0]} patches\n")

    print("Building training data (CNN-refiner: AMF+MDBMF-preprocessed input)...")
    inputs_refiner, targets_refiner = build_dataset("amf_mdbmf", seed=1)
    print(f"  {inputs_refiner.shape[0]} patches\n")

    print("Training CNN-alone model...")
    train_model(inputs_alone, targets_alone, "../outputs/cnn_alone.pt", "cnn_alone")

    print("\nTraining CNN-refiner model...")
    train_model(inputs_refiner, targets_refiner, "../outputs/cnn_refiner.pt", "cnn_refiner")

    print("\nDone.")


if __name__ == "__main__":
    main()
