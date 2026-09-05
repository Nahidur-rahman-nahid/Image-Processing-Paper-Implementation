"""
The new proposed method for this extension: AMF+MDBMF (Ullah et al. 2025)
followed by an HDRNet-inspired residual CNN refinement stage
(Emmanuel-style hybrid deep residual network, 2025 -- see cnn_denoiser.py
for the full citation/reasoning).

    combined_denoise(noisy_image) = cnn_refiner( hybrid_denoise(noisy_image) )

Also exposes cnn_alone_denoise() for the "current best approach applied on
its own" comparison point, using the same architecture trained directly on
raw noisy input instead of AMF+MDBMF's output.
"""

import numpy as np
import torch

from hybrid import hybrid_denoise
from cnn_denoiser import HDRNetLite

_cnn_alone_model = None
_cnn_refiner_model = None


def _load_model(path: str) -> HDRNetLite:
    model = HDRNetLite()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def _run_cnn(model: HDRNetLite, image: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
    out = out.squeeze().numpy()
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def cnn_alone_denoise(noisy_image: np.ndarray) -> np.ndarray:
    """'Current best approach' applied directly to the raw noisy image."""
    global _cnn_alone_model
    if _cnn_alone_model is None:
        _cnn_alone_model = _load_model("../outputs/cnn_alone.pt")
    return _run_cnn(_cnn_alone_model, noisy_image)


def combined_denoise(noisy_image: np.ndarray) -> np.ndarray:
    """New proposed method: AMF+MDBMF -> CNN residual refinement."""
    global _cnn_refiner_model
    if _cnn_refiner_model is None:
        _cnn_refiner_model = _load_model("../outputs/cnn_refiner.pt")
    amf_mdbmf_output = hybrid_denoise(noisy_image)
    return _run_cnn(_cnn_refiner_model, amf_mdbmf_output)
