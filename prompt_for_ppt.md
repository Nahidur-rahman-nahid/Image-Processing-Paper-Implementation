# Slide-by-Slide Content for Presentation

Mirrors the structure/depth of the reference deck (Emmanuel et al. OCED presentation). Each section below = one slide. Image references point to files already generated in `outputs/` — insert them directly into the corresponding slide.

**Accuracy note, read before presenting:** the honest, data-backed headline is *"combining beats using either method alone"* — not *"the CNN performs best."* Checked scenario-by-scenario across all 8 tested noise conditions (`outputs/drive_combined_avg_by_scenario.csv`):

- **AMF+MDBMF alone** wins outright only at low/moderate **pure** salt-and-pepper (30%, 70%) — 2 of 8 scenarios
- **CNN alone** never wins a single scenario — 0 of 8
- **Combined** wins the other 6 of 8 — including, notably, the *highest pure salt-and-pepper density tested (90%)*, with no Gaussian noise involved at all
- **Combined beats standalone CNN in all 8 of 8 scenarios**, without exception

That last point is the cleanest, safest claim for the "beats HDRNet" framing — it's universally true, not just true on average.

---

## Slide 1 — Title

**A Hybrid Image Denoising Algorithm Using Adaptive and Modified Decision-Based Filters**
**— Extended with HDRNet-Style Residual Refinement for Realistic Mixed Noise**

Based on: Ullah, F., Kumar, K., Rahim, T., Khan, J. & Jung, Y. (2025), *Scientific Reports* 15:8971, DOI: 10.1038/s41598-025-92283-3

---

## Slide 2 — Presented by

Course: *[fill in course code/name]*
Presented by: *[fill in names/IDs]*

---

## Slide 3 — Why Denoising Matters

- Images are corrupted during acquisition/transmission: sensor errors, poor lighting, channel interference, shutter speed issues
- **Salt-and-pepper (impulse) noise**: random pixels forced to 0 ("pepper") or 255 ("salt")
- Noise degrades detection, segmentation, classification, and clustering accuracy
- Especially critical in **medical imaging** — vessels, optic disk, tumor boundaries, tissue contours must stay intact for diagnosis
- Goal: remove noise **without** destroying real edges/structure — not just smoothing everything

---

## Slide 4 — The Problem Without a Hybrid Approach

- **Standard Median Filter (SMF):** treats every pixel equally (even clean ones) → blurs edges, collapses above ~50% noise density
- **Adaptive Median Filter (AMF) alone:** grows its window with local noise density — better than SMF, but still leaves residual noise at very high density because it depends on local window statistics
- **Decision-Based Median Filter (DBMF) alone:** only touches pixels it *decides* are noisy, but a fixed 3×3 window misclassifies heavily once most of the window is itself corrupted
- None of these, alone, stays reliable across the full 10–90% noise range

---

## Slide 5 — The Paper's Proposed Solution: AMF + MDBMF

- A **sequential two-stage hybrid**: AMF (initial adaptive removal) → MDBMF (targeted residual refinement)
- AMF dynamically grows its window (3×3 up to 21×21) based on local noise
- MDBMF cleans up whatever AMF couldn't resolve — grows its own window 3×3→5×5, excludes 0/255 values from the replacement median, falls back to the previous pixel as a last resort
- Selectively modifies **only** corrupted pixels — clean regions stay untouched
- Claims: robust across 10–90% noise, outperforms 12 recent SOTA baselines (BPDF, AT2FF, SVMMF, and others, 2018–2024)

---

## Slide 6 — How AMF + MDBMF Works

- **AMF Level A:** compute Zmin/Zmed/Zmax in the window; if Zmed isn't extreme → go to Level B; else grow the window
- **AMF Level B:** if the *current* pixel isn't extreme → leave unchanged; else replace with the median
- **MDBMF:** for any pixel still stuck at 0/255 after AMF — try a 3×3 window (median excluding 0/255); if none found, grow to 5×5; if still none, fall back to the previously processed pixel
- Full pipeline (paper's Fig. 3): Noisy image → AMF → threshold adjustment → MDBMF → Denoised image

---

## Slide 7 — Paper's Architecture: How the Denoising Actually Happens

*(Recreate as a flow diagram — boxes below, top to bottom, matching the paper's own Fig. 3)*

```
Input Image (e.g. Barbara, Mandrill, Chest)
        ↓
Addition of Noise (10% – 90% salt-and-pepper)
        ↓
Apply Adaptive Median Filter (AMF) — Initial Noise Removal
        ↓
Threshold Adjustment (clip to 0–255 pixel range)
        ↓
Apply MDBMF — Refinement and Detail Preservation
        ↓
Image Quality Assessment (PSNR, MSE, IEF, SSIM)
        ↓
Denoised Image Output
```

- One continuous pipeline: AMF's output feeds directly into MDBMF — MDBMF only touches what AMF left behind
- Worth noting for Q&A: the paper's separate "Architecture Diagram" section (Fig. 5) describes AMF and MDBMF as two *parallel* paths that get averaged together — this contradicts the sequential Fig. 3/Step-by-step algorithm. Our implementation follows the **sequential** version above, since it's the one specified with actual procedural detail.

---

## Slide 8 — Dataset & Preprocessing Pipeline

- **Paper's own setup:** 9 benchmark images — Barbara, Living Room, Mandrill, Boats, Parrot, House, Horses + 2 medical images (Chest, Liver); resized to 256×256; salt-and-pepper noise injected at 10–90% in 10% steps
- Non-learning-based method — no training phase, works directly on the noisy image
- **Our reproduction:** original Kaggle/USC-SIPI images unavailable, so we substituted a *structurally equivalent* 9-image set (7 natural photographic images + 2 medical: Retina, Shepp-Logan Phantom) — same 7-natural + 2-medical design as the paper
- Same evaluation protocol throughout: PSNR, MSE, IEF, SSIM at every noise density

---

## Slide 9 — Paper's Qualitative Results (Before / After)

- Fig. 1 of the paper: Barbara image — original vs. salt-and-pepper corrupted, showing the visual character of the noise
- Table 1: visual comparison grid across all 9 noise densities (10–90%) × 6 methods (MF, AMF, WMF, UMF, DBMF, Proposed)
- Paper's own observation: MF/WMF acceptable only at low noise; AMF/UMF/DBMF hold up at moderate density; **only the Proposed method stays visually clean at 60–90% noise**

---

## Slide 10 — Paper's Quantitative Analysis

| Method | PSNR @ 70% | PSNR @ 90% |
|---|---|---|
| BPDF (2018) | 23.04 dB | 10.78 dB |
| SVMMF (2024, closest rival) | 33.50 dB | 32.82 dB |
| **Proposed (AMF+MDBMF)** | **34.54 dB** | **32.94 dB** |

Average across all 9 benchmark images (paper's Table 11): **PSNR 37.27, MSE 16.47, IEF 218.52, SSIM 0.74, FOM 0.68, VIF 0.61** — best of all 6 compared methods on every metric.

Paper's headline claims: up to **+2.34 dB PSNR**, **+20% IEF**, **−15% MSE**, **+0.07 SSIM** over prior methods.

---

## Slide 11 — Our Reproduced Qualitative Results

**Insert image:** `outputs/Cameraman_90pct_SIX_METHODS.png`

- At 90% noise: MF/WMF/DBMF collapse into pure speckle, UMF shows a faint silhouette still buried in noise, AMF is recognizable but grainy
- **Proposed (rightmost panel) is visibly the cleanest of all six methods** — confirms the paper's own subjective claim, independently, on different image data
- (Optional second image: `outputs/Coins_90pct_SIX_METHODS.png` for a second data point)

---

## Slide 12 — Our Implementation Results

Full sweep: 9 images (7 natural + Retina + Phantom) × 5 noise densities × 6 methods.

| Method | PSNR | MSE | IEF | SSIM |
|---|---|---|---|---|
| AMF | 27.28 | 321.4 | 114.0 | 0.824 |
| UMF | 24.31 | 1882.0 | 100.1 | 0.665 |
| **Proposed** | **27.72** | **273.1** | **121.4** | **0.826** |

*(averaged over 8 images, phantom excluded — see next slide for why)*

- Proposed wins on every metric, matching the paper's claims
- Discovered along the way: the Shepp-Logan phantom (61% of its clean pixels already at 0/255) breaks the filter family's core assumption and had to be excluded for a fair comparison

---

## Slide 13 — Limitations (found through our own reproduction)

- The whole filter family assumes "pixel = 0 or 255" means *noise* — breaks down on images with **legitimate** flat black/white regions (Shepp-Logan phantom, unsegmented mammography scanner backgrounds): we measured up to **−30 dB** catastrophic failure on one such image
- Paper itself admits: tested on salt-and-pepper only, never speckle/Rayleigh noise
- No 3D/volumetric support — limits use on MRI/CT slice stacks
- The "previous pixel" fallback (paper's own Step 9) can catastrophically mis-propagate a wrong value across large *contiguous* corrupted regions — root-caused directly in our reproduction, not just a theoretical concern

---

## Slide 14 — Our Extended Work: Combining AMF+MDBMF with HDRNet

*(Core Focus / Challenge / Proposed Solution format, matching related-work slide style)*

- **Core Focus:** extend AMF+MDBMF to handle realistic **mixed noise** (salt-and-pepper + Gaussian together) common in real fundus camera sensors
- **Why HDRNet specifically:** it's a **domain-matched** choice — "A computationally efficient and lightweight hybrid deep residual network for fundus image denoising" (Optik/ScienceDirect, 2025) is written specifically for fundus/retina images, the same domain we already identified as the best fit for AMF+MDBMF. It was **not** chosen because a standalone CNN benchmarks well on its own — it doesn't (see Slide 17). It was chosen because it's the right specialist for this domain, to be *fused with* AMF+MDBMF rather than used alone.
- **Challenge:** AMF+MDBMF's decision logic assumes noise is *sparse/impulsive* (a few outlier pixels in an otherwise clean window). Once Gaussian noise perturbs **every** pixel simultaneously, that assumption is violated outright, not just "less effective"
- **Proposed Solution:** fuse AMF+MDBMF with an HDRNet-style residual CNN — AMF+MDBMF strips impulse outliers first (its proven specialty), the CNN then cleans the residual Gaussian component (HDRNet's proven specialty)
- Important check made during design: HDRNet was validated on **Gaussian and speckle noise only — never salt-and-pepper**. That's exactly *why* combining the two is well-motivated rather than redundant.

---

## Slide 15 — Extended Work: Methodology

- **HDRNetLite:** a from-scratch, lightweight PyTorch reimplementation (93K parameters) — hybrid blocks of standard conv + dilated conv + separable conv + batch norm, predicts the noise residual, output = input − residual (DnCNN-style residual learning)
- **Training:** 7 natural images only (Retina and Phantom held out entirely — genuine unseen test set); noise sampled across three regimes per example: pure salt-and-pepper, pure Gaussian, and mixed
- Two models trained: **CNN-alone** (raw noisy → clean) and **CNN-refiner** (AMF+MDBMF output → clean)
- **Combined pipeline** = CNN-refiner( AMF+MDBMF( noisy image ) )
- Evaluated on the real **DRIVE dataset** (Kaggle, 40 fundus photographs) — 10 images × 8 noise scenarios

---

## Slide 16 — Our Combined Architecture: Beats the Standalone HDRNet-style CNN

*(Recreate as a two-branch flow diagram)*

```
                     ┌─────────────────────────────────────┐
                     │   STANDALONE CNN (current HDRNet)    │
Noisy Image  ───────▶│   HDRNetLite CNN  ───────────────▶   │──▶ Denoised (weak)
                     └─────────────────────────────────────┘

                     ┌───────────────────────────────────────────────────┐
                     │           OUR PROPOSED COMBINED PIPELINE           │
Noisy Image  ───────▶│  Stage 1: AMF+MDBMF   ──▶  Stage 2: HDRNetLite CNN │──▶ Denoised (best)
                     │  (impulse-noise         (residual Gaussian-noise   │
                     │   removal)                refinement)              │
                     └───────────────────────────────────────────────────┘
```

- Stage 1 (AMF+MDBMF) does what the standalone CNN cannot do reliably: explicit outlier/impulse rejection
- Stage 2 (CNN) does what AMF+MDBMF cannot do: smooth residual Gaussian-type noise without an explicit outlier rule
- **Result: our Combined architecture beats the standalone CNN in all 8 of 8 tested noise scenarios** — every scenario, no exceptions (see full table, Slide 18)

---

## Slide 17 — Comparing AMF+MDBMF vs. CNN alone vs. Combined

**Insert image:** `outputs/DRIVE_21_training_Mixed_50sp_20g_EXTENSION.png`

| Scenario | AMF+MDBMF | CNN alone | **Combined** | Winner |
|---|---|---|---|---|
| SP 30% | **32.93 dB** | 20.14 dB | 29.22 dB | AMF+MDBMF |
| SP 70% | **29.18 dB** | 18.52 dB | 28.73 dB | AMF+MDBMF (barely) |
| SP 90% | 24.78 dB | 13.65 dB | **26.11 dB** | **Combined** |
| Gaussian σ=15 | 28.29 dB | 17.37 dB | **28.80 dB** | **Combined** |
| Gaussian σ=25 | 23.94 dB | 17.05 dB | **26.97 dB** | **Combined** |
| Mixed 30% SP + σ15 | 15.32 dB | 19.37 dB | **25.82 dB** | **Combined** |
| Mixed 50% SP + σ20 | 11.64 dB | 19.55 dB | **22.88 dB** | **Combined** |
| Mixed 70% SP + σ25 | 9.11 dB | 17.25 dB | **18.28 dB** | **Combined** |

- **AMF+MDBMF wins outright only at low/moderate pure salt-and-pepper** (30%, 70%) — its proven specialty, unchanged
- **CNN alone never wins a single scenario** — it was never designed for pure impulse noise, and a lightweight/quickly-trained model isn't strong enough on pure Gaussian either
- **Combined wins 6 of 8 scenarios** — including, notably, **90% pure salt-and-pepper with zero Gaussian noise involved**, showing the CNN refinement stage helps even in AMF+MDBMF's own specialty once noise gets extreme enough
- **Combined beats CNN alone in all 8 of 8 scenarios**, without exception — the clearest, most universal evidence that combining beats using the current best domain-specific CNN alone
- Verified consistent across all 10 individual DRIVE test images, not an outlier-driven average

---

## Slide 18 — Full Metrics Appendix (backup slide)

Complete results, `outputs/drive_combined_avg_by_scenario.csv`, averaged over 10 DRIVE images:

| Scenario | Method | PSNR (dB) | MSE | IEF | SSIM |
|---|---|---|---|---|---|
| SP 30% | AMF+MDBMF | 32.93 | 47.69 | 244.39 | 0.9586 |
| | CNN alone | 20.14 | 631.38 | 10.27 | 0.3267 |
| | **Combined** | 29.22 | 83.25 | 87.49 | 0.8433 |
| SP 70% | AMF+MDBMF | 29.18 | 86.99 | 215.13 | 0.8765 |
| | CNN alone | 18.52 | 915.55 | 16.51 | 0.2057 |
| | **Combined** | 28.73 | 89.09 | 176.91 | 0.8134 |
| SP 90% | AMF+MDBMF | 24.78 | 245.09 | 103.09 | 0.7568 |
| | CNN alone | 13.65 | 2809.62 | 6.93 | 0.1228 |
| | **Combined** | **26.11** | **169.13** | **129.65** | 0.7507 |
| Gaussian σ=15 | AMF+MDBMF | 28.29 | 96.50 | 2.03 | 0.5153 |
| | CNN alone | 17.37 | 1195.22 | 0.16 | 0.5843 |
| | **Combined** | **28.80** | **86.04** | 2.29 | **0.7389** |
| Gaussian σ=25 | AMF+MDBMF | 23.94 | 262.21 | 2.03 | 0.3072 |
| | CNN alone | 17.05 | 1287.34 | 0.42 | 0.4863 |
| | **Combined** | **26.97** | **131.03** | **4.09** | **0.6199** |
| Mixed 30% SP + σ15 | AMF+MDBMF | 15.32 | 1911.11 | 3.23 | 0.1141 |
| | CNN alone | 19.37 | 752.83 | 8.22 | 0.3266 |
| | **Combined** | **25.82** | **171.19** | **36.49** | **0.4719** |
| Mixed 50% SP + σ20 | AMF+MDBMF | 11.64 | 4462.26 | 2.24 | 0.0472 |
| | CNN alone | 19.55 | 723.11 | 13.87 | 0.2767 |
| | **Combined** | **22.88** | **336.15** | **29.95** | **0.3240** |
| Mixed 70% SP + σ25 | AMF+MDBMF | 9.11 | 7988.97 | 1.71 | 0.0225 |
| | CNN alone | 17.25 | 1227.82 | 11.13 | 0.2155 |
| | **Combined** | **18.28** | **967.00** | **14.11** | 0.1934 |

Reading guide: PSNR/IEF/SSIM higher is better; MSE lower is better.

---

## Slide 19 — Limitations and Future Work (extension)

- Lightweight, quickly-trained CNN (93K params, 12 epochs, CPU-only) — a proof-of-concept, not a full reproduction of published HDRNet; a properly trained model would likely widen the gap further
- Validated specifically on retina/fundus — CT, X-ray, and mammography risk the same "legitimate 0/255 region" failure mode we already confirmed on raw mammography scans
- Next steps: full-scale HDRNet reproduction, extension to CT/X-ray after background segmentation, comparison against transformer-based denoisers (e.g., Restormer, SwinIR), 3D/volumetric extension

---

## Slide 20 — Conclusion

- AMF+MDBMF is a fast, training-free, effective solution for salt-and-pepper noise — independently confirmed by our own reproduction
- Its core weakness: the "0/255 = noise" assumption breaks under mixed noise or on images with legitimate extreme-value content
- HDRNet was chosen as the extension partner because it's the domain-matched specialist for fundus/retina imaging — combining it with AMF+MDBMF, rather than using either alone, is what the metrics actually support
- Combined beats the standalone CNN in every tested scenario, and beats AMF+MDBMF alone everywhere except low/moderate pure impulse noise — including the highest pure salt-and-pepper density tested
- Demonstrates a broader point: classical filters + targeted deep learning refinement can outperform either approach alone — consistent with where the current literature is heading

---

## Slide 21 — References

- Ullah, F., Kumar, K., Rahim, T., Khan, J. & Jung, Y. "A new hybrid image denoising algorithm using adaptive and modified decision-based filters for enhanced image quality." *Scientific Reports* 15, 8971 (2025). DOI: 10.1038/s41598-025-92283-3
- "A computationally efficient and lightweight hybrid deep residual network for fundus image denoising." *Optik* (ScienceDirect, 2025), PII S0030399225012472
- Saad, R.M., Muhamad, W.Z.A.W., Abdurrazzaq, A. "A new image denoising technique via machine learning." *J. Theor. Appl. Inf. Technol.* 102(14) (2024) — SVMMF, the closest classical rival
- DRIVE dataset: Kaggle, `andrewmvd/drive-digital-retinal-images-for-vessel-extraction`

---

## Slide 22 — Thank You
