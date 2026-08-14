"""
Proposed Hybrid Denoising Algorithm: AMF + MDBMF.

Implements the sequential pipeline shown in Fig. 3 of the paper:

    noisy image -> AMF (initial noise removal)
                -> threshold adjustment (pixels outside 0-255 handled;
                   in practice this means: identify which pixels are
                   still stuck at the extreme values 0/255 after AMF)
                -> MDBMF (refinement / residual noise cleanup)
                -> denoised image

Note on a paper inconsistency worth flagging explicitly: the "Architecture
diagram" section (Fig. 5) describes AMF and MDBMF as two PARALLEL paths
whose outputs are combined/averaged, which contradicts Fig. 3's sequential
pipeline and the paper's own step-by-step algorithm description (Steps
1-11 + Fig. 4 flowchart, which describe ONE continuous per-pixel process,
not two independent filters being averaged). We implement the SEQUENTIAL
version (AMF first, MDBMF cleans up AMF's leftovers) because:
  1. It is the version specified with actual procedural detail (Fig. 3,
     Fig. 4, Steps 1-11), while the "parallel + averaging" description in
     the architecture section is a one-line prose claim with no formula.
  2. It matches the "Justification for hybrid denoising approach" section
     (page 8): "AMF achieves fine detail preservation in effective initial
     suppression. Then MDBMF ensures residual correction."
"""

from amf import adaptive_median_filter
from mdbmf import modified_decision_based_median_filter


def hybrid_denoise(noisy_image, s_max: int = 21):
    """Run the full AMF -> MDBMF hybrid pipeline on a noisy grayscale image.

    Parameters
    ----------
    noisy_image : np.ndarray
        2D grayscale image corrupted with salt-and-pepper noise.
    s_max : int
        Maximum AMF window size (see amf.adaptive_median_filter).

    Returns
    -------
    np.ndarray
        Denoised image, same shape/dtype as input.
    """
    amf_output = adaptive_median_filter(noisy_image, s_max=s_max)
    denoised = modified_decision_based_median_filter(amf_output)
    return denoised
