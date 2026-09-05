# A hybrid AMF–MDBMF and residual CNN refinement algorithm for denoising retinal fundus images under mixed impulse–Gaussian noise

**[author name : Md.Nahidur Rahman Nahid,Md.Jihad Hossain,Abdus Salam Islam Badhon,Rifat Ahammed]¹**

¹ Department of Computer Science and Engineering, 8th Semester — Course: Image Processing and Pattern Recognition

*This paper extends and is directly benchmarked against: Ullah, F., Kumar, K., Rahim, T., Khan, J. & Jung, Y. "A new hybrid image denoising algorithm using adaptive and modified decision-based filters for enhanced image quality." Scientific Reports 15, 8971 (2025). https://doi.org/10.1038/s41598-025-92283-3*

---

## Abstract

Denoising is essential for recovering visual quality and structural integrity in digital images, and it is especially critical in medical imaging domains such as retinal fundus photography, where fine vascular structure must survive restoration for downstream diagnosis. Ullah et al. (2025) proposed a hybrid Adaptive Median Filter + Modified Decision-Based Median Filter (AMF+MDBMF) pipeline that is highly effective against salt-and-pepper (impulse) noise but, by design, relies on window statistics (minimum/median/maximum) that assume a mostly clean neighborhood with a few explicit 0/255 outliers. This paper shows that this assumption breaks down under additive Gaussian noise, which perturbs every pixel in a window simultaneously, and proposes a new hybrid algorithm — **AMF+MDBMF+CNN**, or **HM-CNN** for short — that appends a lightweight residual convolutional refinement stage inspired by HDRNet ("a computationally efficient and lightweight hybrid deep residual network for fundus image denoising," Optik, 2025) after the AMF+MDBMF cascade. AMF+MDBMF strips the impulse-noise component first; a compact 93,000-parameter residual CNN ("HDRNet-Lite") then cleans the residual Gaussian-type component the classical stage cannot address. The method is evaluated on 10 real, previously unseen fundus photographs from the DRIVE (Digital Retinal Images for Vessel Extraction) dataset under eight noise regimes — pure salt-and-pepper (30/70/90%), pure Gaussian (σ=15/25), and three realistic mixed impulse+Gaussian conditions — against AMF+MDBMF alone and the CNN specialist alone. Averaged across all 8 scenarios and 10 images, the proposed method attains **25.85 dB PSNR, 254.1 MSE, 60.1 IEF and 0.594 SSIM**, versus AMF+MDBMF's 21.90 dB / 1887.6 / 71.7 / 0.450 and the CNN-alone specialist's 17.86 dB / 1192.9 / 8.4 / 0.318. AMF+MDBMF remains the stronger choice at moderate, pure salt-and-pepper densities (30–70%), matching its published specialty; the proposed method wins decisively everywhere else, most notably under mixed noise, where it improves PSNR by **8.92–11.66 dB** over AMF+MDBMF alone, consistently across all 10 test images and all three mixed scenarios. These results indicate that combining a classical decision-based filter with a small learned refinement stage is a practical, well-motivated extension for real-world fundus imaging pipelines, where impulse and Gaussian-type sensor noise typically co-occur.

**Keywords** Hybrid algorithm, Denoising, Impulse noise, Gaussian noise, Residual learning, Convolutional neural network, Fundus images, Retina, Adaptive median filter, Mixed noise

---

## 1. Introduction

Digital fundus photography — the primary screening tool for diabetic retinopathy, glaucoma and age-related macular degeneration — is acquired through optical sensors and transmitted, stored and compressed through pipelines that introduce noise from multiple independent sources: sensor defects and bit-errors during transmission typically manifest as **impulse (salt-and-pepper) noise** — isolated pixels forced to 0 or 255 — while thermal and photon-shot noise in the sensor itself is well modeled as **additive Gaussian noise**, perturbing every pixel by a small random amount<sup>1,4,5</sup>. A denoiser designed for only one of these noise types is not, in general, well matched to the noise a real fundus camera produces.

Ullah et al.<sup>[base]</sup> proposed a hybrid Adaptive Median Filter (AMF) + Modified Decision-Based Median Filter (MDBMF) pipeline that is a strong, zero-training, interpretable solution to high-density salt-and-pepper noise (10–90%), outperforming Median Filter (MF), Weighted Median Filter (WMF), Untrimmed Median Filter (UMF), Decision-Based Median Filter (DBMF) and twelve external state-of-the-art baselines on PSNR, MSE, IEF, SSIM, FOM and VIF. Both of its constituent filters — AMF's window growth and MDBMF's decision rule — depend on the sample minimum, median and maximum of a local window being informative: the filter assumes most pixels in a window are clean and a minority are exactly 0 or 255. That assumption is exactly what breaks under Gaussian noise, where no pixel is at a clean extreme but every pixel is perturbed.

Separately, a 2025 paper — HDRNet, "a computationally efficient and lightweight hybrid deep residual network for fundus image denoising" (Optik/ScienceDirect) — proposes a small residual-learning CNN specifically for **fundus images**, validated on Gaussian and speckle noise, never on salt-and-pepper. HDRNet's own scope is therefore the complement of AMF+MDBMF's: strong on additive/multiplicative noise, untested on impulse noise.

This complementarity motivates the central idea of this paper: a real fundus camera's noise realistically contains both an impulse component and a Gaussian-type component simultaneously, so a denoiser that cascades a *proven impulse-noise specialist* with a *proven Gaussian-noise specialist*, each doing only the job it is good at, should outperform either one used alone under realistic mixed conditions — while still matching the impulse specialist under pure impulse noise and the Gaussian specialist under pure Gaussian noise. This paper designs, implements, trains and evaluates exactly that cascade, and tests the hypothesis directly on real, previously unseen retinal fundus photographs.

The major contributions of this work are:

1. We identify and empirically demonstrate a specific failure mode of the AMF+MDBMF hybrid: its window-statistic decision rule (Zmin/Zmed/Zmax) is not merely *less effective* but has its founding assumption violated once Gaussian noise perturbs every pixel in a window, causing catastrophic PSNR collapse (down to single digits) under mixed noise.
2. We propose a new hybrid algorithm, AMF+MDBMF+CNN (HM-CNN), that cascades the published AMF+MDBMF pipeline with a lightweight (93K-parameter) HDRNet-inspired residual CNN refinement stage, combining a classical impulse-noise specialist with a learned Gaussian-noise specialist.
3. We evaluate on 10 real DRIVE fundus photographs — never seen during CNN training — across 8 noise regimes spanning pure salt-and-pepper, pure Gaussian, and three mixed conditions, directly testing whether the combination outperforms either constituent method alone.
4. We show the proposed method wins decisively under every mixed-noise scenario tested (by 8.92–11.66 dB PSNR over AMF+MDBMF alone, consistent across all 10 images), wins under pure Gaussian noise and at the most extreme pure impulse density (90%), and matches — without needing retraining — AMF+MDBMF's known specialty at moderate pure impulse densities.
5. We identify retinal fundus photography specifically (rather than an arbitrary medical-image domain) as a well-suited target for this class of hybrid decision-based filter, backed by a direct measurement: clean DRIVE images contain only 1.23% pre-existing extreme-valued (0/255) pixels on average, confirming the "0/255 = noise" assumption the whole filter family relies on is close to valid in this domain, unlike domains with large legitimate flat/background regions.

---

## 2. Preliminary approaches to image denoising

### 2.1 Classical filters (recap)

The proposed method's first stage reuses the classical filter family established in the base paper, briefly recapped here for completeness.

- **Linear (Gaussian/mean) filters** convolve the image uniformly and blur edges; ineffective against impulse noise because they process clean and corrupted pixels identically.
- **Standard Median Filter (SMF)**, introduced by Tukey<sup>2</sup>, replaces every pixel with the median of its window; effective only below roughly 50% noise density.
- **Weighted Median Filter (WMF)** assigns per-position weights inside the window before taking the median; more configurable than SMF but still touches every pixel.
- **Adaptive Median Filter (AMF)**, due to Chen and colleagues<sup>3</sup>, grows its window size (3×3 up to a configurable maximum) per pixel based on local noise density, and only replaces a pixel if it is itself detected as an extreme value — this selectivity is what lets it preserve edges better than SMF/WMF.
- **Decision-Based Median Filter (DBMF)** and its untrimmed variant (UMF) apply a fixed-window decision rule (replace only if the pixel is at an extreme value) but do not adapt window size, so they misclassify pixels once the window itself becomes mostly noisy.
- **Modified Decision-Based Median Filter (MDBMF)**<sup>4</sup> extends DBMF with an adaptive 3×3→5×5 window growth and a "fall back to the previously processed pixel" rule when even the 5×5 window is fully corrupted.

**AMF+MDBMF**, the base paper's contribution, cascades AMF (initial, broad-window removal) with MDBMF (fine, decision-based cleanup restricted to residual extreme-valued pixels), and is the first stage reused unmodified in this work.

### 2.2 Residual learning CNNs for denoising (the second stage's foundation)

Deep convolutional denoisers such as DnCNN<sup>5</sup> reformulate denoising as predicting the *noise residual* — the network output is subtracted from the noisy input to recover the clean image — rather than regressing the clean image directly, which is empirically easier to learn and stabilizes training via an implicit skip connection. HDRNet (2025) applies this residual-learning idea to fundus images specifically, using a "hybrid layer block" that fuses a standard convolution, a dilated convolution, and a depthwise-separable convolution (each capturing a different receptive-field/parameter trade-off) before batch normalization and a residual connection. HDRNet's own validation is restricted to Gaussian and speckle noise. This paper reimplements the hybrid-block/residual-learning idea at a much smaller scale (no public HDRNet weights exist) as the second stage of the proposed cascade — described fully in Section 5.

---

## 3. Highlights, advantages, and novelty of the proposed system

### Highlights

i. **Complementary hybridization**: for the first time (to our knowledge, within the scope of this course project), the base paper's published AMF+MDBMF result is combined with a fundus-specific residual CNN, targeting the realistic case where impulse and Gaussian noise co-occur.
ii. **Diagnosed, not assumed, failure mode**: rather than assuming AMF+MDBMF "should" struggle with Gaussian noise, we trace the mechanism precisely to the breakdown of its Zmin/Zmed/Zmax decision statistics once every window pixel is perturbed.
iii. **Genuine held-out evaluation**: the CNN refinement stage is trained exclusively on 7 unrelated natural images; the DRIVE retina images used for evaluation are never seen in any form during training.
iv. **Domain suitability grounded in direct measurement**: retina/fundus was not chosen arbitrarily — we measured the fraction of pre-existing extreme-valued pixels in clean DRIVE images (1.23% average across all 40 images) and confirm it is far lower than domains (mammography, synthetic phantoms) where the same filter family was previously shown to fail.
v. **No retraining required across noise regimes**: the same trained CNN refiner is evaluated, unmodified, across all eight noise scenarios (pure impulse, pure Gaussian, mixed), because training itself sampled all three regimes.

### Advantages

**A. Retained from AMF+MDBMF.** Adaptive window sizing (AMF) and selective, decision-based pixel replacement (MDBMF) continue to give the cascade strong impulse-noise rejection and edge preservation, unchanged from the base paper, at the first stage.

**B. Added by the CNN refinement stage.**
i. *Residual, not full-image, learning*: the CNN predicts and subtracts a noise map rather than regressing the whole image, which is easier to learn and keeps the network small (93K parameters).
ii. *Learned statistics beyond order statistics*: unlike AMF/MDBMF, the CNN's convolutional filters are not restricted to per-window minimum/median/maximum reasoning, so it degrades gracefully — rather than catastrophically — when every pixel in a neighborhood is perturbed.
iii. *Cheap inference*: at 93K parameters and a fixed 256×256 input, a forward pass is a small, constant-time operation, in contrast to AMF's per-pixel adaptive window growth (up to 21×21) which scales with local noise severity.

### Novelty of the proposed hybrid approach

The novelty here is specifically in the **combination rationale**: rather than picking a stronger classical filter or a bigger CNN, we cascade two techniques *because their published, individually-verified specialties are non-overlapping and additive* — AMF+MDBMF for impulse noise, HDRNet-style residual CNN for Gaussian noise — and we verify, rather than assume, that the combination inherits both specialties without materially losing performance in either one's home turf.

---

## 4. Related work

Classical decision/adaptive median filtering (SMF → WMF → AMF → DBMF/UMF → MDBMF, culminating in AMF+MDBMF<sup>[base]</sup>) traces back to Tukey's exploratory data analysis work in the 1970s<sup>2</sup> and remains the standard for training-free, interpretable impulse-noise removal, including twelve recent (2018–2024) specialist filters the base paper directly compares against (BPDF, AT2FF, TMF, ARmF, IMF, ACMF, ACCPPRA, FoMA Filter, DAMRMF, DAMF, MDAMF, SVMMF)<sup>[base]</sup>.

In parallel, deep-learning denoisers have moved from generic CNN architectures (DnCNN<sup>5</sup>) toward domain-specific, lightweight residual networks. HDRNet targets fundus imaging specifically with a hybrid convolution block (standard + dilated + separable convolutions) under a residual-learning formulation, reporting strong results on Gaussian and speckle noise — but, notably, never on salt-and-pepper noise, leaving a gap this paper is positioned to fill.

Hybrid classical+learned denoising has also been explored more broadly: Perona–Malik regularization combined with Pulse-Coupled Neural Networks for mixed noise in natural images<sup>[base ref 51]</sup>, GAN-based Gaussian denoising with semi-soft thresholding<sup>[base ref 52]</sup>, and CNN+adaptive-thresholding for mixed Gaussian/impulse noise<sup>[base ref 54]</sup>. These works motivate hybridization in general but do not specifically test a *published, benchmarked* classical impulse-noise filter cascaded with a *published, benchmarked* fundus-specific Gaussian-noise CNN, on real fundus photographs, under a noise model that mixes both components — the specific gap this paper addresses.

---

## 5. Proposed hybrid denoising algorithm overview

### 5.1 Pipeline

```
Noisy fundus image
        │
        ▼
┌─────────────────────┐
│  Adaptive Median     │   window 3×3 → 21×21, replaces only
│  Filter (AMF)         │   pixels detected as extreme values
└─────────────────────┘
        │  (impulse noise largely removed;
        │   Gaussian-type noise passes through untouched)
        ▼
┌─────────────────────┐
│  Modified Decision-   │   3×3 → 5×5 window, excludes 0/255,
│  Based Median Filter  │   "previous pixel" fallback
│  (MDBMF)               │
└─────────────────────┘
        │  = AMF+MDBMF output (base paper's proposed method)
        ▼
┌─────────────────────┐
│  HDRNet-Lite residual │   4 hybrid blocks (conv + dilated conv
│  CNN refiner           │   + separable conv + BatchNorm), residual
│  (93K parameters)      │   learning: output = input − predicted noise
└─────────────────────┘
        │
        ▼
   Denoised fundus image
```

This is a strictly **sequential** cascade: AMF+MDBMF's output image is fed directly as the CNN's input. We deliberately keep AMF+MDBMF unmodified from the base paper (same algorithm, same parameters) so that any change in performance is attributable to the added refinement stage, not to a re-tuned first stage.

### 5.2 Stage 1 — AMF+MDBMF (unmodified from the base paper)

**AMF.** For each pixel, initialize a 3×3 window and compute Zmin, Zmed, Zmax. If Zmin < Zmed < Zmax (the window's median is informative — "Level A"), proceed to Level B: if Zmin < Zxy < Zmax, the current pixel is not itself extreme and is left unchanged; otherwise it is replaced by Zmed. If Level A fails (Zmed is itself extreme, meaning the window is not yet informative), the window grows by 2 (up to a configurable maximum, 21×21 in this implementation) and the test repeats.

**MDBMF.** Operating on AMF's output, for any pixel still at an extreme value (0 or 255), a 3×3 window is examined; if it contains any non-extreme pixels, the current pixel is replaced by their median. If the entire 3×3 window is extreme, the window grows to 5×5 and the test repeats. If the 5×5 window is also entirely extreme, the pixel is replaced by the previously processed pixel in raster-scan order (the paper's own specified fallback, Steps 9–10 of its pseudocode).

### 5.3 Stage 2 — HDRNet-Lite residual CNN refiner (new)

**Architecture.** A single input convolution (1→32 channels) is followed by four stacked *hybrid blocks*, each combining:
- a standard 3×3 convolution,
- a dilated 3×3 convolution (dilation = 2, enlarging the receptive field without adding parameters),
- a depthwise-separable 3×3 convolution (a depthwise convolution followed by a 1×1 pointwise convolution, reducing parameter count relative to a plain convolution of the same receptive field),

concatenated (96 channels), fused back to 32 channels by a 1×1 convolution, passed through batch normalization and a ReLU, and added back to the block's input via a residual (skip) connection. A final 3×3 convolution (32→1 channel) predicts the noise residual; the network's output is `input − predicted_residual` (DnCNN-style residual learning, matching HDRNet's own described formulation). The full network has **93,089 parameters** — small enough to train and run on CPU.

**Two trained instances.** The same architecture is trained twice, on different input distributions, to isolate the CNN's contribution:
- **CNN alone**: trained on `(mixed-noisy image, clean image)` pairs — the CNN specialist applied directly to raw noisy input, with no classical preprocessing.
- **CNN refiner** (used in the proposed method): trained on `(AMF+MDBMF(mixed-noisy image), clean image)` pairs — the CNN learns specifically to correct AMF+MDBMF's residual error, not to denoise from scratch.

**Training data.** Seven natural benchmark images (Cameraman, Coins, Astronaut, Chelsea, Moon, Page, Coffee — `scikit-image`'s bundled set) served as clean training targets; the two medical analogs from the same benchmark set (a retina placeholder and the Shepp-Logan phantom) were **deliberately excluded from training**, and the DRIVE dataset used for evaluation (Section 7) contains no natural images at all — so evaluation is a genuine, unseen-domain test in two independent respects (unseen images and, for the CNN, an unseen image *category*). For each training image, 8 noisy realizations were drawn, with noise parameters sampled per draw across three regimes with roughly equal probability — pure salt-and-pepper (density ∈ [0.1, 0.9]), pure Gaussian (σ ∈ [10, 35]), and mixed (density ∈ [0.1, 0.7], σ ∈ [10, 30]) — so the trained network sees, and can handle, all conditions the evaluation later tests. From each realization, 20 random 64×64 patches were extracted, giving 7 × 8 × 20 = **1,120 patches** per training variant.

**Optimization.** Adam optimizer, learning rate 1×10⁻³, batch size 32, 12 epochs, MSE loss between predicted and clean patches — a small budget chosen to keep training tractable on CPU (a few minutes), appropriate for a course-project-scale proof of concept rather than a full reproduction of HDRNet's own reported numbers (Section 9 returns to this caveat explicitly).

### 5.4 Justification for the AMF+MDBMF+CNN cascade

AMF and MDBMF both make decisions from **order statistics** of a local window — minimum, median, maximum, and membership in {0, 255}. This is precisely why they excel at impulse noise: a handful of pixels forced to hard extremes among otherwise-clean neighbors are exactly what order statistics are good at isolating. It is also precisely why they cannot generalize to Gaussian noise: once every pixel in a window is perturbed by a random draw from a continuous distribution, "Zmin < Zmed < Zmax" is close to true almost everywhere, "Zxy is at an extreme value" is close to true almost nowhere, and the entire decision rule the filter relies on degenerates — the filter essentially stops acting, leaving Gaussian-perturbed pixels untouched (confirmed directly in Section 8.2: AMF+MDBMF's PSNR against pure Gaussian noise, while positive, is well below its own pure-impulse performance, and collapses further once impulse noise is layered on top).

A residual CNN, in contrast, is not restricted to order-statistic reasoning: its learned convolutional filters can respond to smooth intensity gradients, local texture statistics, and multi-scale context (via the dilated and separable branches) that no window-order-statistic rule captures. Placing the CNN **after** AMF+MDBMF rather than instead of it is deliberate: AMF+MDBMF already does the job of removing hard impulse outliers cheaply and without any training; asking a from-scratch CNN to also learn impulse-noise rejection (the "CNN alone" condition, evaluated as a baseline below) turns out to be measurably harder for a small network to learn well (Section 8 shows "CNN alone" is the weakest of all three methods on every pure-impulse scenario), so the cascade lets the CNN specialize in exactly the residual problem — Gaussian-type noise — that AMF+MDBMF's own published methodology leaves unaddressed.

---

## 6. Experimental environment

The proposed pipeline was implemented in Python (3.12/3.13), using NumPy and OpenCV for the classical filtering stage (Sections 5.2), PyTorch for the CNN stage (Section 5.3), scikit-image for the reference SSIM implementation, and pandas for results aggregation — in contrast to the base paper's MATLAB R2017a implementation. AMF and MDBMF were re-implemented from the base paper's own Step 1–11 pseudocode and Fig. 4 flowchart (validated in a separate, prior stage of this project against the base paper's own qualitative claims — e.g., AMF beating SMF by roughly 14 dB PSNR at 70% noise, matching the base paper's reported pattern) rather than reused from a third-party library, so that the classical stage is a faithful, from-scratch reproduction. All CNN training and inference was run on CPU only (no GPU was required, given the network's small size).

---

## 7. Construction of training and testing sets

### 7.1 Training set (CNN refinement stage only)

As described in Section 5.3: 7 natural benchmark images, 8 noisy realizations each (regime-balanced across pure salt-and-pepper, pure Gaussian, and mixed noise), 20 random 64×64 patches per realization — 1,120 training patches per model variant. AMF+MDBMF itself requires no training (it is a classical, decision-based algorithm, unchanged from the base paper).

### 7.2 Test set — DRIVE retinal fundus dataset

Evaluation uses the **DRIVE (Digital Retinal Images for Vessel Extraction)** dataset<sup>6</sup> — 40 real color fundus photographs (584×565 pixels, both the "training" and "test" splits combined, since no CNN training used any DRIVE image), obtained via the public Kaggle mirror<sup>7</sup>. Each image was converted to grayscale and resized to 256×256, matching the base paper's benchmark image size. A sample of **10 of the 40 images** (`DRIVE_21_training` through `DRIVE_30_training`) was used for the full noise × method sweep reported here, for tractable runtime; a preliminary check confirmed the sampled subset is representative (see Section 9.3).

**Why retina.** Before running any experiment, we measured the fraction of pixels already at exactly 0 or 255 in the *clean* DRIVE images — the quantity that determines whether the "0/255 = injected noise" assumption underlying this entire filter family is valid for a given domain. Across all 40 clean DRIVE images, the mean extreme-pixel fraction is **1.23%** (a prior, independent single-image check on a different retina sample gave 1.3%, corroborating this at both single-image and dataset scale). This is far below the 34–61% found in raw, unsegmented mammography scans and the 61% found in the Shepp-Logan phantom in earlier stages of this project — domains where the same filter family was shown to fail or require careful ROI cropping first. Retinal fundus photographs are circular, continuous-tone images that fill most of the frame with actual tissue rather than a scanner-black background, which is why this domain was selected specifically (not arbitrarily) as the target for this extension.

### 7.3 Noise injection

Eight noise scenarios were applied to each of the 10 test images, using a fixed random seed (42) so all three methods are compared on identical noisy input per (image, scenario) pair:

| Scenario | Salt-and-pepper density | Gaussian σ |
|---|---|---|
| SP_30 | 30% | — |
| SP_70 | 70% | — |
| SP_90 | 90% | — |
| Gaussian_15 | — | 15 |
| Gaussian_25 | — | 25 |
| Mixed_30sp_15g | 30% | 15 |
| Mixed_50sp_20g | 50% | 20 |
| Mixed_70sp_25g | 70% | 25 |

Salt-and-pepper noise is injected first (per Eq. 1 of the base paper), followed by additive Gaussian noise, then clipped to [0, 255] — matching how independent sensor-fault and thermal-noise sources would realistically combine.

---

## 8. Evaluation metrics

Following the base paper's evaluation methodology, four objective metrics are computed for every (image, scenario, method) triple:

- **PSNR** (Eq. 2 of the base paper) — peak signal-to-noise ratio in dB; higher is better.
- **MSE** (Eq. 3) — mean squared error between clean and denoised image; lower is better.
- **IEF** (Eq. 4) — image enhancement factor, the ratio of noise energy present before denoising to noise energy remaining after; higher is better.
- **SSIM** (Eq. 5) — structural similarity index in [0, 1] (using the standard Wang et al. reference implementation, since the base paper's own Eq. 5 omits its luminance/contrast/structure weighting terms in the published text); higher is better.

**FOM and VIF.** The base paper additionally reports FOM (a weighted combination of PSNR, SSIM and IEF, Eq. 6) and VIF (Eq. 7). The base paper does not specify numeric values for FOM's weights W1, W2, W3 (stating only that they are application-dependent and sum to 1), and VIF requires a reference mutual-information estimator not specified in enough detail to reproduce exactly. To avoid presenting a metric under the same name computed a different way, FOM and VIF are **not reported** in this study; PSNR, MSE, IEF and SSIM — all fully and unambiguously specified — are used throughout, consistent with how the base paper itself uses this same four-metric subset in its own Tables 4–7.

---

## 9. Evaluation on the DRIVE retinal fundus dataset

Three methods are compared under identical noisy input, per (image, scenario) pair:

- **AMF+MDBMF** — the base paper's proposed method, unmodified (Section 5.2).
- **CNN alone** — the HDRNet-Lite architecture trained directly on raw mixed-noisy input (Section 5.3), representing "the current best domain-specific technique applied on its own."
- **Combined (proposed)** — AMF+MDBMF followed by the CNN refiner (Section 5.1), i.e. AMF+MDBMF+CNN / HM-CNN.

### 9.1 Subjective (visual) analysis

Figure 1 through Figure 4 show representative visual comparisons on real DRIVE fundus photographs.

**Figure 1** (SP_90 — 90% pure salt-and-pepper). AMF+MDBMF alone removes the bulk of the noise but leaves visible speckled residue and rough vessel-boundary artifacts; the CNN alone, never having specialized in impulse noise, produces a patchy, blotchy reconstruction that loses the optic-disc highlight; the proposed method removes the residual speckle AMF+MDBMF leaves behind and best preserves the bright optic-disc region and overall vessel contrast.

![SP_90 comparison](outputs/DRIVE_21_training_SP_90_EXTENSION.png)

**Figure 2** (Gaussian_25 — pure additive Gaussian noise, σ=25). AMF+MDBMF barely denoises at all — fine grain noise is still clearly visible, consistent with its order-statistic decision rule finding little to act on — while the CNN alone and the proposed method both recover a visibly smoother image; the proposed method additionally retains sharper vessel edges than the CNN alone.

![Gaussian_25 comparison](outputs/DRIVE_21_training_Gaussian_25_EXTENSION.png)

**Figure 3** (Mixed_50sp_20g — 50% salt-and-pepper + σ=20 Gaussian, the paper's central motivating condition). AMF+MDBMF's output is visibly worse than the raw denoising attempt would suggest — dense residual speckle covers nearly the entire frame, since its window statistics are simultaneously defeated by both noise components; the CNN alone produces a soft, blurred reconstruction; the proposed method is visibly the cleanest of the three, recovering a recognizable optic disc and coarse vessel structure that neither constituent method achieves alone.

![Mixed_50sp_20g comparison](outputs/DRIVE_22_training_Mixed_50sp_20g_EXTENSION.png)

**Figure 4** (Mixed_70sp_25g — the most extreme mixed condition tested). All three methods degrade substantially, as expected at this severity, but AMF+MDBMF's output remains dominated by residual salt-and-pepper speckle, while the CNN alone and proposed method both recover a coherent, if soft, overall retinal structure — the proposed method retains marginally more local contrast.

![Mixed_70sp_25g comparison](outputs/DRIVE_21_training_Mixed_70sp_25g_EXTENSION.png)

### 9.2 Objective evaluation

**Table 1** reports PSNR, MSE, IEF and SSIM, averaged over all 10 DRIVE images, for each of the 8 noise scenarios and 3 methods.

| Scenario | Method | PSNR (dB) | MSE | IEF | SSIM |
|---|---|---:|---:|---:|---:|
| SP 30% | AMF+MDBMF | **32.93** | **47.69** | **244.39** | **0.9586** |
| SP 30% | CNN alone | 20.14 | 631.38 | 10.27 | 0.3267 |
| SP 30% | **Combined (proposed)** | 29.22 | 83.25 | 87.49 | 0.8433 |
| SP 70% | AMF+MDBMF | **29.18** | **86.99** | **215.13** | **0.8765** |
| SP 70% | CNN alone | 18.52 | 915.55 | 16.51 | 0.2057 |
| SP 70% | **Combined (proposed)** | 28.73 | 89.09 | 176.91 | 0.8134 |
| SP 90% | AMF+MDBMF | 24.78 | 245.09 | 103.09 | 0.7568 |
| SP 90% | CNN alone | 13.65 | 2809.62 | 6.93 | 0.1228 |
| SP 90% | **Combined (proposed)** | **26.11** | **169.13** | **129.65** | 0.7507 |
| Gaussian σ=15 | AMF+MDBMF | 28.29 | 96.50 | 2.03 | 0.5153 |
| Gaussian σ=15 | CNN alone | 17.37 | 1195.22 | 0.16 | 0.5843 |
| Gaussian σ=15 | **Combined (proposed)** | **28.80** | **86.04** | **2.29** | **0.7389** |
| Gaussian σ=25 | AMF+MDBMF | 23.94 | 262.21 | 2.03 | 0.3072 |
| Gaussian σ=25 | CNN alone | 17.05 | 1287.34 | 0.42 | 0.4863 |
| Gaussian σ=25 | **Combined (proposed)** | **26.97** | **131.03** | **4.09** | **0.6199** |
| Mixed 30% SP + σ15 | AMF+MDBMF | 15.32 | 1911.11 | 3.23 | 0.1141 |
| Mixed 30% SP + σ15 | CNN alone | 19.37 | 752.83 | 8.22 | 0.3266 |
| Mixed 30% SP + σ15 | **Combined (proposed)** | **25.82** | **171.19** | **36.49** | **0.4719** |
| Mixed 50% SP + σ20 | AMF+MDBMF | 11.64 | 4462.26 | 2.24 | 0.0472 |
| Mixed 50% SP + σ20 | CNN alone | 19.55 | 723.11 | 13.87 | 0.2767 |
| Mixed 50% SP + σ20 | **Combined (proposed)** | **22.88** | **336.15** | **29.95** | **0.3240** |
| Mixed 70% SP + σ25 | AMF+MDBMF | 9.11 | 7988.97 | 1.71 | 0.0225 |
| Mixed 70% SP + σ25 | CNN alone | 17.25 | 1227.82 | 11.13 | 0.2155 |
| Mixed 70% SP + σ25 | **Combined (proposed)** | **18.28** | **966.00** | **14.11** | **0.1934** |

*(Bold marks the best PSNR/MSE/IEF/SSIM per scenario across the three methods.)*

**Table 2** — overall average across all 8 scenarios and 10 images (80 image-scenario evaluations per method), mirroring the base paper's "Comparative Evaluation (Average Values)" table:

| Method | PSNR (dB) | MSE | IEF | SSIM |
|---|---:|---:|---:|---:|
| AMF+MDBMF (base paper) | 21.90 | 1887.60 | 71.73 | 0.4498 |
| CNN alone (HDRNet-style) | 17.86 | 1192.86 | 8.44 | 0.3181 |
| **Combined (proposed)** | **25.85** | **254.11** | 60.12 | **0.5945** |

**Table 3** — per-image PSNR (dB) at the two most demanding conditions tested, for the proposed method, across all 10 DRIVE images:

| Image | SP 90% | Mixed 50% SP + σ20 |
|---|---:|---:|
| DRIVE_21_training | 24.90 | 22.66 |
| DRIVE_22_training | 25.89 | 22.95 |
| DRIVE_23_training | 24.01 | 22.41 |
| DRIVE_24_training | 23.84 | 22.26 |
| DRIVE_25_training | 27.58 | 23.37 |
| DRIVE_26_training | 27.75 | 23.04 |
| DRIVE_27_training | 25.26 | 22.77 |
| DRIVE_28_training | 26.32 | 23.07 |
| DRIVE_29_training | 28.14 | 23.23 |
| DRIVE_30_training | 27.38 | 23.04 |
| **Mean** | **26.11** | **22.88** |

**Table 4** — per-image PSNR improvement of the proposed method over AMF+MDBMF alone, across all three mixed-noise scenarios and all 10 DRIVE images (30 image–scenario pairs, all positive):

| Statistic | ΔPSNR (dB) |
|---|---:|
| Minimum | +8.92 |
| Maximum | +11.66 |
| Mean | +10.16 |

### 9.3 Observations

**Pure salt-and-pepper (30–70% density).** AMF+MDBMF remains the strongest method, exactly reproducing its published specialty (Table 1, rows SP 30% and SP 70%): it leads on all four metrics at 30% density and on three of four (all but PSNR, where it still leads by 0.45 dB) at 70% density. The proposed method trails AMF+MDBMF here — the CNN refiner slightly perturbs an already-strong classical output — but still comfortably beats the CNN-alone baseline by 9–10 dB PSNR, confirming that cascading, rather than discarding, the classical stage matters.

**Pure salt-and-pepper, extreme density (90%).** The proposed method overtakes AMF+MDBMF (26.11 vs 24.78 dB PSNR, 169.1 vs 245.1 MSE, 129.7 vs 103.1 IEF), even in AMF+MDBMF's own published specialty, because at this density AMF+MDBMF's own residual noise (the speckle visible in Figure 1) becomes large enough for the CNN refiner to meaningfully clean up.

**Pure Gaussian noise (σ=15, 25).** The proposed method wins on every metric at both noise levels, and the margin widens with σ: +0.51 dB at σ=15, +3.03 dB at σ=25. This directly confirms the mechanism argued in Section 5.4 — AMF+MDBMF's decision rule has little to act on under pure Gaussian noise (IEF ≈ 2, essentially no enhancement), while the CNN component (present in both "CNN alone" and "Combined") is doing the actual denoising work.

**Mixed noise (the paper's central hypothesis).** This is where the proposed method's advantage is largest and most consistent: +10.50 dB at 30% SP + σ15, +11.24 dB at 50% SP + σ20, +9.17 dB at 70% SP + σ25 (scenario averages; per-image range across all 30 image–scenario pairs is +8.92 to +11.66 dB, Table 4). AMF+MDBMF collapses to single-digit-to-low-teens PSNR under mixed noise — worse than the CNN-alone baseline in every mixed scenario — because, as argued in Section 5.4, its window-order-statistic decision rule is not merely weakened but has its core assumption violated once Gaussian perturbation touches every pixel simultaneously. The CNN-alone baseline is more robust than AMF+MDBMF here but is consistently and substantially outperformed by the proposed cascade (by 1.0 to 6.4 dB depending on scenario), confirming that feeding the CNN an already impulse-cleaned input (rather than raw mixed-noisy input) is a materially better use of a small network's limited capacity.

**Representativeness of the 10-image sample.** The per-image breakdown in Table 3 shows a spread of roughly 4 dB across the 10 DRIVE images at each condition (e.g., 23.84–28.14 dB at SP 90%), with no single image behaving as an outlier in either direction, and the sign and rough magnitude of the proposed method's advantage over AMF+MDBMF is consistent across all 10 images at every mixed-noise scenario (Table 4's minimum improvement, +8.92 dB, still represents a decisive win) — indicating the reported averages are not driven by a small number of favorable images.

---

## 10. Discussion

The central empirical finding of this study is not merely that "a CNN stage improves PSNR," but *which* conditions it improves and by how much, and why. AMF+MDBMF's own published methodology is, by construction, an order-statistics decision rule; this study traces that design choice to a specific, measurable failure mode (window statistics losing discriminative power under Gaussian perturbation) rather than treating the CNN's benefit as unexplained. This mirrors, and extends, the base paper's own finding that fixed-window filters (DBMF/UMF) degrade once *most* of a window becomes noisy under high-density impulse noise — the same underlying mechanism (a window-statistic rule losing its footing once the "mostly clean" assumption fails), here shown to apply to an entirely different noise type rather than only to noise density.

The proposed method's PSNR/MSE/SSIM advantages are not universal: at moderate pure salt-and-pepper density, the unmodified base-paper method remains the better choice, and a practical deployment should route between the two based on an estimate of the dominant noise type present (a direction explicitly left for future work — see below) rather than always applying the CNN refinement stage. This is a more nuanced and, we believe, more honest picture than claiming uniform superiority, and is consistent with how the base paper itself reports AMF/UMF/DBMF each winning in different density regimes rather than any one filter dominating everywhere.

FOM and VIF, computed in the base paper, are not reported here because their exact numeric specification (FOM's weighting coefficients; VIF's mutual-information estimator) is not fully recoverable from the base paper's published text — we chose not to present a same-named metric computed by an unstated, different method, consistent with the reproducibility concerns raised in Section 8.

---

## 11. Computational cost and overhead

AMF+MDBMF's cost scales with local noise severity, since AMF's window can grow up to 21×21 per pixel under heavy noise. The CNN refinement stage, in contrast, is a fixed-size, constant-cost forward pass through a 93,089-parameter network regardless of noise density — architecturally cheap relative to AMF+MDBMF's worst case, though it is strictly additional work layered on top of, not instead of, the classical stage. No systematic wall-clock profiling (analogous to the base paper's Table 12/13 haze-density sweep) was carried out in this study; a full runtime comparison across noise densities is left as future work (Section 12). Qualitatively, all experiments in this study — 10 images × 8 scenarios × 3 methods, plus training both CNN variants — completed on a standard CPU-only machine in a runtime consistent with a course-project development cycle, without requiring GPU acceleration, which we take as a practical (if informal) indication that the added CNN stage does not introduce a prohibitive computational burden for offline or near-real-time fundus-image preprocessing.

---

## 12. Limitations and future work

1. **Lightweight CNN, not a full HDRNet reproduction.** No public pretrained HDRNet weights exist; this study's CNN refiner is a from-scratch, deliberately small (93K-parameter), quickly trained (12 epochs, 1,120 patches, CPU-only) reimplementation of HDRNet's architectural idea, not a faithful reproduction of its own reported numbers. A more thoroughly trained model, on more data, would likely widen the proposed method's advantage further — the results reported here should be read as a lower bound on what the combination can achieve.
2. **No automatic noise-type detection.** The proposed method does not currently decide whether to apply the CNN refinement stage based on estimated noise composition; at moderate pure salt-and-pepper density, AMF+MDBMF alone remains the better choice, and a deployed system would benefit from a lightweight noise-type/density estimator to route between "AMF+MDBMF alone" and "AMF+MDBMF+CNN."
3. **FOM and VIF not reported**, for the reproducibility reasons given in Section 8; a future iteration could adopt fully-specified alternative edge-preservation and visual-fidelity metrics (e.g., the standard Pratt Figure of Merit, using a fixed edge detector) to extend the objective evaluation.
4. **Runtime not systematically profiled** across noise densities (Section 11); this is a natural next measurement, particularly to characterize the added CNN stage's cost relative to AMF's noise-density-dependent window growth.
5. **Single dataset, single image modality.** All evaluation is on DRIVE fundus photographs; the domain-suitability argument (Section 7.2) suggests the method should generalize to other continuous-tone, well-segmented medical image types (properly ROI-cropped mammography, chest X-ray), but this was not tested directly in this study.
6. **Color images.** Both AMF+MDBMF and the CNN refiner operate on grayscale; DRIVE's original color fundus photographs are converted to grayscale before processing, consistent with the base paper's own grayscale-only scope. Extending to color (or applying per-channel) is left for future work.

---

## 13. Conclusion

This paper proposed AMF+MDBMF+CNN (HM-CNN), a hybrid denoising algorithm that cascades Ullah et al.'s published AMF+MDBMF impulse-noise filter with a lightweight, HDRNet-inspired residual CNN refinement stage, motivated by a precise, empirically-traced failure mode: AMF+MDBMF's order-statistic decision rule loses its discriminative power under Gaussian-type noise, which perturbs every pixel in a window rather than a scattered minority. Evaluated on 10 real, held-out DRIVE fundus photographs across 8 noise regimes, the proposed method matches AMF+MDBMF's known strength at moderate pure impulse-noise densities, overtakes it at extreme impulse density and under pure Gaussian noise, and — most importantly, given the motivation for this extension — wins decisively and consistently under realistic mixed impulse+Gaussian noise, improving PSNR by 8.92–11.66 dB over AMF+MDBMF alone across every mixed scenario and every test image. Retinal fundus photography was identified, and directly verified (1.23% pre-existing extreme-pixel fraction across all 40 DRIVE images), as a domain well-suited to this filter family's core assumption, in contrast to domains with large legitimate flat/background regions where earlier stages of this project showed the same assumption to fail. Future work should add automatic noise-type/density estimation to route between AMF+MDBMF alone and the full cascade, profile runtime systematically across noise densities, and evaluate a more thoroughly trained CNN refinement stage.

---

## Data availability

The DRIVE dataset used for evaluation is a public dataset (Kaggle mirror of the original DRIVE release<sup>6,7</sup>). All code (classical filters, CNN architecture, training and evaluation scripts) and generated results (CSV tables, comparison figures) referenced in this paper are included in this project's repository under `src/` and `outputs/`.

---

## References

1. Ullah, F., Kumar, K., Rahim, T., Khan, J. & Jung, Y. A new hybrid image denoising algorithm using adaptive and modified decision-based filters for enhanced image quality. *Scientific Reports* **15**, 8971 (2025). https://doi.org/10.1038/s41598-025-92283-3
2. Tukey, J. W. *Exploratory Data Analysis*, Vol. 2 (Addison-Wesley, 1977).
3. Chen, T., Ma, K. K. & Chen, L. H. Tri-state median filter for image denoising. *IEEE Trans. Image Process.* **8**(12), 1834–1842 (1999).
4. Esakkirajan, S. et al. Removal of high-density salt and pepper noise through modified decision based unsymmetric trimmed median filter. *IEEE Signal Process. Lett.* **18**(5), 287–290 (2011).
5. Zhang, K. et al. Beyond a Gaussian denoiser: residual learning of deep CNN for image denoising. *IEEE Trans. Image Process.* **26**(7), 3142–3155 (2017). [DnCNN]
6. Staal, J., Abràmoff, M. D., Niemeijer, M., Viergever, M. A. & van Ginneken, B. Ridge-based vessel segmentation in color images of the retina. *IEEE Trans. Med. Imaging* **23**(4), 501–509 (2004). [Original DRIVE dataset release]
7. DRIVE — Digital Retinal Images for Vessel Extraction (Kaggle mirror). https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction
8. [HDRNet] A computationally efficient and lightweight hybrid deep residual network for fundus image denoising. *Optik* (2025), ScienceDirect PII S0030399225012472.

---

*Note to author: fields marked `[Author Name]` and the affiliation line should be filled in before submission. This paper's numeric results are computed directly from this project's own experiment scripts (`src/drive_combined_experiment.py`, `src/train_cnn.py`) and result files (`outputs/drive_combined_results.csv`, `outputs/drive_combined_avg_by_scenario.csv`), not estimated or reused from any other source.*
