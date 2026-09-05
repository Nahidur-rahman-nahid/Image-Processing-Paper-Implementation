"""
HDRNet-lite: a small, from-scratch PyTorch reimplementation of the core
architectural idea in "A computationally efficient and lightweight hybrid
deep residual network for fundus image denoising" (Optik / ScienceDirect,
2025, PII S0030399225012472).

That paper's own description (no public code/weights found): a "hybrid
layer block" combining standard convolution + dilated convolution +
separable convolution with batch normalization, using RESIDUAL LEARNING
-- the network predicts the noise map itself, which is then subtracted
from the noisy input to recover the clean image (the same core idea as
DnCNN, Zhang et al. 2017, but with a more efficient block design).

This is a faithful-in-spirit but much smaller reimplementation (no
pretrained weights exist publicly for the original), sized to be
trainable on CPU in a few minutes for a course-project-scale
proof-of-concept -- not a reproduction of the original paper's reported
numbers.

IMPORTANT noise-type correction: the original HDRNet paper was validated
on Gaussian and speckle noise ONLY -- never salt-and-pepper. Training this
network purely on salt-and-pepper noise (an earlier version of this
experiment did exactly that) would not actually exercise HDRNet's proven
strength, and would just ask a CNN to redo a job AMF+MDBMF already does
well. See mixed_noise.py: training and evaluation here use a MIXED noise
model (salt-and-pepper + Gaussian together, plus the pure forms of each),
matching realistic combined sensor noise and giving each component a
noise type it is actually good at.

Used two ways in this project:
  1. Standalone ("CNN alone") -- trained directly on (mixed_noisy, clean)
     pairs, representing the CNN specialist applied on its own.
  2. As a refiner on top of AMF+MDBMF's output ("Combined") -- trained on
     (AMF+MDBMF(mixed_noisy), clean) pairs, i.e. it learns to clean up the
     residual Gaussian-type noise left after AMF+MDBMF has stripped the
     impulse (salt-and-pepper) component. This is the new method being
     proposed: classical impulse-noise rejection first (something CNNs
     handle poorly without heavy training), then learned Gaussian-noise
     refinement (HDRNet's actual proven strength).
"""

import torch
import torch.nn as nn


class SeparableConv2d(nn.Module):
    def __init__(self, channels, kernel_size=3, padding=1, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel_size, padding=padding,
                                    dilation=dilation, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class HybridBlock(nn.Module):
    """conv + dilated conv + separable conv, fused, batch-normed, with a
    residual (skip) connection -- the "hybrid layer block" from HDRNet."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.dilated = nn.Conv2d(channels, channels, 3, padding=2, dilation=2)
        self.sep = SeparableConv2d(channels, 3, padding=1)
        self.fuse = nn.Conv2d(channels * 3, channels, 1)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        a = self.conv(x)
        b = self.dilated(x)
        c = self.sep(x)
        out = self.fuse(torch.cat([a, b, c], dim=1))
        out = self.bn(out)
        return self.relu(out) + x


class HDRNetLite(nn.Module):
    """Predicts the noise residual; output = input - residual (DnCNN-style
    residual learning, matching HDRNet's own description)."""

    def __init__(self, channels=32, num_blocks=4):
        super().__init__()
        self.in_conv = nn.Conv2d(1, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[HybridBlock(channels) for _ in range(num_blocks)])
        self.out_conv = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, x):
        feat = torch.relu(self.in_conv(x))
        feat = self.blocks(feat)
        residual = self.out_conv(feat)
        return x - residual

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    model = HDRNetLite()
    print(f"HDRNetLite parameters: {model.num_params():,}")
    dummy = torch.randn(1, 1, 256, 256)
    out = model(dummy)
    print(f"Input shape: {tuple(dummy.shape)}  Output shape: {tuple(out.shape)}")
