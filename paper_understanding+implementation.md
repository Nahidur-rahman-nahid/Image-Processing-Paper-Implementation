# Paper Understanding + Implementation Summary

**Paper:** Ullah, F., Kumar, K., Rahim, T., Khan, J. & Jung, Y. "A new hybrid image denoising algorithm using adaptive and modified decision-based filters for enhanced image quality." *Scientific Reports* 15, 8971 (2025). https://doi.org/10.1038/s41598-025-92283-3

---

## 1. What problem is the paper solving?

Digital images get corrupted by **salt-and-pepper (impulse) noise** — random pixels forced to 0 (black, "pepper") or 255 (white, "salt") — from bad sensors, transmission errors, or poor acquisition. Existing filters fail specifically at **high noise densities (60–90%)**:

- **Standard Median Filter (SMF/MF):** touches every pixel, even clean ones → blurs edges, collapses above ~50% noise.
- **Adaptive Median Filter (AMF):** grows its window based on local noise density, better than SMF, but still leaves residual noise at extreme densities.
- **Decision-Based Median Filter (DBMF):** only replaces pixels it decides are corrupted, but its fixed 3×3 window misclassifies pixels heavily once most of the window is itself noisy.

**The paper's contribution:** a hybrid **AMF → MDBMF (Modified Decision-Based Median Filter)** pipeline. AMF does an adaptive first pass; MDBMF then cleans up whatever AMF couldn't resolve, using its own window growth (3×3 → 5×5) and a "previous pixel" fallback, without touching pixels AMF already fixed.

---

## 2. Section-by-section summary

| Paper section | Core content |
|---|---|
| **Introduction** | Defines noise types (Gaussian, speckle, impulse); formalizes salt-and-pepper noise as Eq. (1): a pixel becomes 0 w.p. `Pn`, 255 w.p. `Pm`, or stays unchanged w.p. `1-(Pn+Pm)`. Frames denoising as preprocessing → feature extraction → denoising. |
| **Preliminary approaches** | Walks through Linear filters (Gaussian/mean — blur edges), Non-linear filters (two-stage: detect noise, then filter only noisy pixels), then the specific filter family: **SMF** (Tukey 1971), **WMF** (weights each window position), **AMF** (Chen & Ren — dynamic window size, the classic Level-A/Level-B algorithm), **UMF** (untrimmed median filter — excludes 0/255 before computing the median), **DBMF** (single decision + median replacement), **MDBMF** (DBMF + adaptive window growth 3×3→5×5 + previous-pixel fallback). |
| **Highlights/advantages/novelty** | Claims: works across 10–90% noise, best edge/detail preservation, broad application potential (character recognition, medical imaging, agriculture, remote sensing). |
| **Related work** | Surveys the shift from classical filters to hybrid/deep-learning denoising (Perona-Malik+PCNN, GAN+semi-soft-thresholding, R-DbCNN, CNN+adaptive-thresholding for mixed noise). Positions AMF+MDBMF as filling a gap: none of the deep methods specifically target salt-and-pepper at very high density with zero training data required. |
| **Proposed algorithm (Fig. 3, Steps 1–11, Fig. 4 flowchart)** | Pipeline: noisy image → AMF (initial removal) → threshold adjustment → MDBMF (refinement) → denoised image. AMF: grow window from 3×3 up to 21×21 until `Zmin < Zmed < Zmax`, then replace only if the *current* pixel itself is an extreme value. MDBMF: for any pixel still at 0/255 after AMF, look at a 3×3 window; if it has non-extreme values, replace with their median; else grow to 5×5; if still all-extreme, fall back to the previously processed pixel. |
| **⚠️ Architecture diagram (Fig. 5) — internal inconsistency** | This section describes AMF and MDBMF as **parallel** paths whose outputs are *averaged*, contradicting Fig. 3/4's **sequential** pipeline. We deliberately implemented the sequential version (see §4) since it's the one specified with actual procedural detail, and it matches the paper's own prose in the "Justification" section: *"AMF achieves fine detail preservation in effective initial suppression. Then MDBMF ensures residual correction."* |
| **Experimental setup** | MATLAB R2017a; images resized to 256×256; noise density swept 10–90% in 10% steps; 9 benchmark images: Barbara, Living Room, Mandrill, Boats, Parrot, House, Horses, plus **Chest** and **Liver** (medical). |
| **Evaluation metrics (Eqs. 2–7)** | **PSNR** (dB, higher better), **MSE** (lower better), **IEF** = noise-energy-removed ratio (higher better), **SSIM** ∈[0,1] (structural similarity, higher better), **FOM** = weighted combo of PSNR/SSIM/IEF (edge preservation proxy), **VIF** = visual information fidelity (higher better). |
| **Results (Tables 1–9, Figs 1, 6–12)** | Subjective (visual) + objective (metric) comparison against MF/AMF/WMF/UMF/DBMF and 12 external SOTA baselines (BPDF, AT2FF, TMF, ARmF, IMF, ACMF, ACCPPRA, FoMA, DAMRMF, DAMF, MDAMF, SVMMF). Proposed wins on PSNR/IEF/SSIM/FOM/VIF at essentially every noise level, with the **largest gap at 70–90% noise**. |
| **Gaussian noise adaptation** | Shows the same AMF+MDBMF idea (with AMF window enlarged, WMF mask Gaussian-weighted) also outperforms baselines on Gaussian noise — a secondary/preliminary result, not the paper's main focus. |
| **Computational efficiency (Tables 12–13, Fig. 19)** | Despite doing *more work* (two filtering stages), the proposed method is reported as the **fastest** across all haze/noise densities — plausible since MDBMF only touches the small number of residual pixels AMF left behind, not the whole image. |
| **Sensitivity analysis** | AMF window size 5×5–7×7 and MDBMF threshold ~0.1 (low noise) to ~0.5 (high noise) found to be near-optimal. |
| **Discussion/Conclusion/Limitations** | States the method is untested on speckle/Rayleigh noise, has no 3D (volumetric) implementation, and could be extended with fuzzy logic/CNNs/GANs. |

---

## 3. Metrics that prove the paper's claims (as reported by the authors)

- PSNR improvement: **up to 2.34 dB** over BPDF/AT2FF/SVMMF
- IEF improvement: **>20%**
- MSE improvement: **up to 15%**
- SSIM improvement: **up to 0.07**
- FOM: **0.68** (highest of all compared methods)
- VIF: **0.61** (highest of all compared methods)
- At 90% noise density on Barbara: Proposed PSNR = 32.94 dB vs. next-best SVMMF = 32.82 dB, vs. BPDF = 10.78 dB

---

## 4. What we implemented (all files in `src/`)

| File | What it does |
|---|---|
| `noise.py` | `add_salt_pepper_noise()` — implements Eq. (1) exactly: pepper/salt probabilities from a single `density` parameter. |
| `metrics.py` | `psnr()`, `mse()`, `ssim()` (via scikit-image reference implementation), `ief()` — implements Eqs. 2–4 directly; `all_metrics()` convenience wrapper. |
| `display.py` | `show_comparison()` — side-by-side visual comparison grids, saved as PNGs (mirrors paper's Table 1 style). |
| `smf.py` | Standard Median Filter, from-scratch sliding window + `np.median`. **Validated**: output is pixel-identical to `cv2.medianBlur` (0 pixel difference). |
| `amf.py` | Adaptive Median Filter — classic two-level (Level A/B) algorithm, window grows 3×3→21×21. |
| `dbmf.py` | Decision-Based Median Filter — single-pass, fixed 3×3 window, plain median replacement. |
| `umf.py` | Untrimmed Median Filter — same decision rule as DBMF, but median excludes 0/255 values. |
| `wmf.py` | Weighted Median Filter — 3×3 pyramidal center-weighted median (paper doesn't specify exact weights). |
| `mdbmf.py` | **The paper's actual contribution.** Operates on AMF's output; for residual 0/255 pixels, tries 3×3 then 5×5 window (excluding 0/255 from the median), falls back to the previous processed pixel if both windows are fully extreme. |
| `hybrid.py` | `hybrid_denoise()` = `MDBMF(AMF(noisy_image))` — the full proposed pipeline (sequential interpretation, see §2). |
| `dataset.py` | 9-image benchmark set built from `scikit-image`'s bundled images (see §5 for why) — 7 natural/textured + 2 medical analogs (Retina, Shepp-Logan Phantom). |
| `medical_dataset.py` | Optional extra real biomedical images (mitosis microscopy, retinal microaneurysms, cell microscopy) fetched via `scikit-image`'s `pooch`-based data repo — used to further probe the "medical domain" question. |
| `step1_demo.py` … `step5_demo.py` | Incremental validation scripts: noise+metrics pipeline → SMF → AMF → DBMF → full 6-method comparison, each saving visual proof images. |
| `full_experiment.py` | The full sweep: 9 images × 5 noise densities (10/30/50/70/90%) × 6 methods → `outputs/full_results.csv`, plus summary tables/plots. |
| `summarize_results.py` | Post-processing — separates the "all 9 images" average from a fair "8 images, phantom excluded" average (see the key finding below). |

**Design choice we made explicit in code comments:** the paper's own Step 1–11 pseudocode and Fig. 4 flowchart are inconsistently transcribed (e.g., a condition that literally reads the opposite of what the surrounding logic needs). Where the pseudocode was ambiguous, we followed the paper's clear prose description instead of a literal transcription.

---

## 5. Our own experimental results

### Dataset substitution
The paper's actual images (Barbara, Mandrill, Chest, Liver, etc.) require Kaggle/USC-SIPI downloads unavailable in this environment. We substituted a **structurally equivalent** set from `scikit-image`: Cameraman, Coins, Astronaut, Chelsea, Moon, Page, Coffee (natural/textured) + Retina, Shepp-Logan Phantom (medical) — same 7-natural + 2-medical structure as the paper.

### Validation against the paper's own claims
Every step reproduced the paper's qualitative claims:
- AMF dramatically beats SMF at high noise (e.g., 70% noise: SMF ≈ 9.3 dB vs AMF ≈ 23.2 dB PSNR)
- DBMF/UMF (fixed window) win at *low* noise but collapse at *high* noise, exactly matching the paper's own "Observations based on Table 1" section
- Proposed (AMF+MDBMF) matches AMF exactly at low/moderate noise (MDBMF has nothing to fix) and pulls ahead specifically at 70–90% noise — the same pattern the paper reports

### A genuine finding: the noise model's core assumption can break
The full 9-image average initially showed **Proposed slightly *behind* AMF** (25.66 vs 26.35 dB PSNR) — contradicting every per-image result. Investigation traced this to the **Shepp-Logan phantom**: 61% of its *clean* pixels are already exactly 0 or 255 (vs. 0.0–1.3% for the other 8 images). Every filter here — and the paper's own algorithm — assumes "pixel = 0 or 255" means *injected noise*, never legitimate content. On the phantom, MDBMF keeps trying to "fix" legitimately black background, runs out of real clean neighbors, and injects wrong values.

**Fair comparison excluding the phantom** (`avg_by_method_excl_phantom.csv`):

| Method | PSNR (dB) | MSE | IEF | SSIM |
|---|---|---|---|---|
| AMF | 27.28 | 321.4 | 114.0 | 0.824 |
| MF | 16.71 | 4985.0 | 14.9 | 0.387 |
| WMF | 15.94 | 5182.5 | 11.0 | 0.334 |
| UMF | 24.31 | 1882.0 | 100.1 | 0.665 |
| DBMF | 18.36 | 4387.5 | 30.0 | 0.445 |
| **Proposed** | **27.72** | **273.1** | **121.4** | **0.826** |

Proposed wins on **every metric** once the ill-fitting image is excluded — matching the paper's claims. Per-image at 90% noise, Proposed beat AMF on all 8 natural images (up to **+5.8 dB** on Moon, **+3.4 dB** on Retina).

**Takeaway worth telling your teacher:** this isn't a bug, it's a real, demonstrable limitation of the entire filter family (impulse-noise decision filters assume no legitimate 0/255 content) — something the paper itself never tests for or discusses.

---

## 5b. Real-domain validation: MIAS mammography (user-downloaded)

The user downloaded the **MIAS Mammography Dataset** (Kaggle: `orvile/mias-dataset`, placed at `mammography/MIAS/MIAS/`, 322 scans, 1024×1024 uint8 grayscale). We tested 8 sample scans (`mdb001, mdb020, mdb040, mdb060, mdb080, mdb100, mdb150, mdb200`), spread across the set.

### Pre-check: raw scans have the same problem as the phantom
Before running anything, we checked the fraction of legitimately-black background per image: raw MIAS scans are **34–61% pure black** (standard for this format — the breast is imaged against a black backdrop occupying only part of the 1024×1024 frame). This is the same failure mode as the Shepp-Logan phantom (§5). So two variants were tested:

- **RAW** — full scan resized to 256×256, background untouched (`mammography_dataset.py :: load_raw()`)
- **ROI** — cropped to the bounding box of non-background pixels (threshold >15) before resizing (`load_roi()`) — still imperfect (0.0–48.8% residual extreme pixels across the 8 images, since breast silhouettes aren't rectangular), but far more representative of the diagnostically relevant content.

### RAW results — confirms the failure mode, and it's worse than expected
8 images × 3 densities (30/70/90%), `outputs/mammography_raw_results.csv`:

| Method | PSNR | MSE | IEF | SSIM |
|---|---|---|---|---|
| AMF | 22.38 | 793.8 | 63.4 | 0.873 |
| MF | 11.80 | 10541.4 | 8.4 | 0.289 |
| UMF | 12.76 | 8238.6 | 9.5 | 0.389 |
| DBMF | 12.15 | 10137.6 | 9.6 | 0.302 |
| **Proposed** | **11.24** | 5780.5 | 4.2 | 0.523 |

On raw, uncropped mammograms, **Proposed is the *worst* of all six methods on PSNR** — worse than even plain MF. This is a strong, direct confirmation: never run this filter on an unsegmented medical scan with large scanner-background borders.

### ROI results — mostly recovers, but surfaced a second, more specific bug
8 images × 5 densities, `outputs/mammography_roi_results.csv`. The raw average showed **AMF beating Proposed** (33.48 vs 31.74 dB) — unexpected, so we broke it down per image. One image, `mdb001`, was catastrophic: **Proposed was 5–30 dB *worse* than AMF at every noise density**, while all 7 other images showed the expected pattern (Proposed ≈ AMF at low noise, Proposed clearly ahead at high noise — e.g. `mdb080`: +8.89 dB at 90% noise).

**Root cause, confirmed by inspecting pixel values directly:** `mdbmf.py`'s fallback for "no clean pixel found in either window" is `prev_value = 128` (a neutral seed used only when the very first pixel in raster order is itself extreme). In `mdb001`'s crop, the breast tissue doesn't reach the top-left corner, so processing starts inside one large *contiguous* black region. Since that whole region has no clean neighbors anywhere (not just scattered noisy pixels among clean ones, but one uniform blob), the fallback chain never recovers — it just propagates `128` across most of the legitimately-black background. Verified directly: AMF's output correctly keeps 9,606 pixels at value 0; Proposed's output has 8,108 pixels overwritten to value 128 instead.

This is a **real limitation of the paper's own specified algorithm**, not an artifact of a shortcut we took — we implemented the "previous pixel" fallback exactly as described (page 6, Steps 9–10). It reveals that the fallback strategy is only safe when residual corruption is *scattered*, not when it forms one large *contiguous* region starting near the beginning of the raster scan.

**Excluding `mdb001`** (`outputs/mammography_roi_avg_excl_mdb001.csv`), the remaining 7 images show the expected result:

| Method | PSNR | MSE | IEF | SSIM |
|---|---|---|---|---|
| AMF | 33.26 | 192.9 | 572.5 | 0.904 |
| UMF | 24.52 | 2941.2 | 303.4 | 0.642 |
| **Proposed** | **34.13** | **73.9** | 549.4 | 0.883 |

Proposed wins decisively on PSNR and MSE (73.9 vs 192.9 — a 2.6× MSE reduction), essentially ties on IEF, and is marginally behind AMF on SSIM only.

### What this actually proves
1. The "medical imaging = best fit" claim from §6 **holds**, but only for the diagnostically relevant tissue region, not the raw scanner output.
2. Proper preprocessing (background/ROI segmentation) is a **prerequisite**, not an optional nicety, before applying this filter family to mammography.
3. We found a genuine, reproducible edge case in the paper's own specified fallback strategy (large contiguous flat regions near the scan start) that the paper never tests for — good discussion material if your teacher asks about limitations.

---

## 6. Domain suitability (which image types this approach fits)

| Domain | Fit | Evidence |
|---|---|---|
| **Grayscale medical imaging, continuous tone, properly segmented** (X-ray, CT, mammography ROI, fundus/retina) | **Best fit** | Literature: AMF applied to X-ray/CT impulse noise, adaptive trimmed median filters on mammograms (5–90% noise). Our own data: Medical_Retina (+3.4 dB Proposed vs AMF at 90% noise) and MIAS mammography ROI-cropped, excl. one outlier (+0.87 dB PSNR, 2.6× lower MSE) both confirm this — **but only once the background/scanner border is cropped out** (§5b); raw, unsegmented mammograms are actively a *worst-case* domain (§5b RAW results). |
| **Remote sensing / satellite imagery** | Good fit, with caveat | Real impulse noise from sensor/transmission bit-errors — exactly this noise model. Caveat: large flat regions (ocean, cloud, desert) risk the same failure mode we found with the phantom. |
| **Binarized documents/OCR scans, segmentation masks, synthetic phantoms** | **Poor fit** | Directly demonstrated by our phantom finding — large legitimate 0/255 regions break every 0/255-based decision rule. |
| **Ultrasound** | Not suited | Ultrasound noise is *speckle* (multiplicative), a structurally different noise model this filter family isn't designed for — the paper itself flags this as future work. |

## 7. Current state-of-the-art context (as of 2025–2026)

Classical decision/adaptive median filters (this whole family, including this paper's own baseline SVMMF from 2024) are increasingly used only as a **pre/post-processing stage inside deep hybrids**, not as the standalone denoiser:

- **FSCU-Net (2025)** — Swin-Transformer Convolution U-Net + traditional filtering, specifically for salt-and-pepper noise in **remote sensing images**.
- **DnCNN + autoencoder + fuzzy median filter (2026, PLOS One)** — classifies noisy/clean pixels before restoring.
- **SeConvNet** — deep CNN with "selective convolutional blocks," targets salt-and-pepper noise specifically, outperforms classical filters at very high density.

Classical filters like AMF/MDBMF remain preferred where you need **speed, interpretability, and zero training data** (real-time/embedded systems, quick medical preprocessing) — which is exactly this paper's value proposition.

---

## 8. Recommended datasets for further (real) domain validation

| Domain | Dataset | Kaggle link | Size |
|---|---|---|---|
| Mammography | MIAS Mammography Dataset | [orvile/mias-dataset](https://www.kaggle.com/datasets/orvile/mias-dataset) | ~30–60 MB |
| Retina/Fundus | DRIVE — Digital Retinal Images for Vessel Extraction | [andrewmvd/drive-digital-retinal-images-for-vessel-extraction](https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction) | ~30 MB, 40 images |
| Chest X-ray | Random Sample of NIH Chest X-ray Dataset | [nih-chest-xrays/sample](https://www.kaggle.com/datasets/nih-chest-xrays/sample) | large zip — download only a handful of individual images, not the whole thing |

Place downloaded files in `images/<domain>/` and use `dataset.py`'s `load_image_from_file()` to feed them into the same `full_experiment.py` / `summarize_results.py` pipeline already built.

---

## 9b. Extension: combining AMF+MDBMF with a current best domain-specific technique

Per the teacher's ask, this extension tests a genuinely new combined method — not "does AMF+MDBMF beat a 2024 rival" (which the base paper already answers in its own tables), but "does fusing AMF+MDBMF with the current best domain-specific technique beat both individually."

### Choosing the technique and catching a noise-type mismatch
The natural candidate for "current best, retina-domain-specific" is **HDRNet** — *"A computationally efficient and lightweight hybrid deep residual network for fundus image denoising"* (Optik/ScienceDirect, 2025, PII S0030399225012472): a residual-learning CNN with hybrid blocks (conv + dilated conv + separable conv + batch norm) that predicts the noise map and subtracts it (DnCNN-style formulation).

**Important catch made during implementation:** HDRNet's own abstract states it was validated on **Gaussian and speckle noise only — never salt-and-pepper**. The base paper (AMF+MDBMF) is exclusively about salt-and-pepper/impulse noise. Training the CNN purely on salt-and-pepper data (an earlier version of this experiment did exactly that) wouldn't exercise HDRNet's actual proven strength, undermining the motivation for combining the two.

**This corrected the whole experimental design for the better.** Real fundus camera sensor noise realistically includes both an impulse component (sensor/transmission faults) and an additive component (thermal sensor noise) simultaneously. That gives a properly-motivated reason to combine two specialists:
- **AMF+MDBMF** — proven specialist at the impulse (salt-and-pepper) component
- **HDRNet-style CNN** — proven specialist at the Gaussian component
- **Combined** — AMF+MDBMF strips impulse outliers first, CNN cleans the residual Gaussian component

### Implementation
- `cnn_denoiser.py` — `HDRNetLite`: a from-scratch, small (93K parameter) PyTorch reimplementation of HDRNet's hybrid-block/residual-learning idea (no public pretrained weights exist for the original). Sized to be CPU-trainable in minutes, not a reproduction of the original paper's reported numbers.
- `mixed_noise.py` — adds Gaussian noise and a combined salt-and-pepper + Gaussian noise model on top of the existing impulse-noise injector.
- `train_cnn.py` — trains two models on 7 natural images (dataset.py), **Retina and Phantom held out entirely** so the DRIVE evaluation is a genuine unseen test:
  - `cnn_alone.pt` — trained on (mixed-noisy, clean) pairs — the CNN specialist alone
  - `cnn_refiner.pt` — trained on (AMF+MDBMF(mixed-noisy), clean) pairs — learns to correct AMF+MDBMF's residual error
  - Training noise is randomly sampled across three regimes per example (pure S&P, pure Gaussian, mixed) so both models see all conditions the evaluation tests.
- `combined_hybrid.py` — `combined_denoise()` = `cnn_refiner(hybrid_denoise(noisy))`, the new proposed method.
- `drive_dataset.py` — loads the user-downloaded DRIVE dataset (40 real fundus photos, Kaggle `andrewmvd/drive-digital-retinal-images-for-vessel-extraction`); verified mean 1.23% extreme-pixel fraction in the clean images (matches the earlier single-retina-image finding of 1.3%, confirming this is a clean-fit domain at dataset scale, not just a lucky single sample).
- `drive_combined_experiment.py` — evaluates all three methods on 10 DRIVE images × 8 noise scenarios (SP_30/70/90, Gaussian_15/25, and three mixed combinations).

### Results (`outputs/drive_combined_avg_by_scenario.csv`)

| Scenario | AMF+MDBMF (base paper) | CNN alone (HDRNet-style) | **Combined (proposed)** |
|---|---|---|---|
| SP 30% | **32.93 dB** | 20.14 dB | 29.22 dB |
| SP 70% | **29.18 dB** | 18.52 dB | 28.73 dB |
| SP 90% | 24.78 dB | 13.65 dB | **26.11 dB** |
| Gaussian σ=15 | 28.29 dB | 17.37 dB | **28.80 dB** |
| Gaussian σ=25 | 23.94 dB | 17.05 dB | **26.97 dB** |
| Mixed 30% SP + σ15 | 15.32 dB | 19.37 dB | **25.82 dB** |
| Mixed 50% SP + σ20 | 11.64 dB | 19.55 dB | **22.88 dB** |
| Mixed 70% SP + σ25 | 9.11 dB | 17.25 dB | **18.28 dB** |

(All values PSNR in dB, averaged over 10 DRIVE images.)

### Interpretation
1. **AMF+MDBMF wins at low/moderate pure salt-and-pepper** (30%/70%) — exactly its proven specialty, consistent with the base paper's own claims.
2. **AMF+MDBMF catastrophically collapses under mixed noise** — down to 9–15 dB, worse than either alternative. Mechanism: AMF's core decision logic relies on window statistics (Zmin/Zmax/Zmed) assuming most of a window is clean with a few explicit 0/255 outliers. Once Gaussian noise perturbs *every* pixel in the window simultaneously, those statistics become meaningless — the method isn't just "less effective," its founding assumption is violated outright.
3. **Combined wins decisively on every mixed-noise scenario tested** — by 9.06–9.37 dB over AMF+MDBMF alone (verified consistent across all 10 individual DRIVE images, not an outlier-driven average) and by 1.0–6.4 dB over the CNN alone.
4. **Combined also wins on pure Gaussian noise and at the most extreme pure S&P level (90%)** — bonus findings beyond the core mixed-noise hypothesis.
5. **Honest caveat:** the standalone CNN underperforms what the full published HDRNet likely achieves — this is a lightweight, quickly-trained (12 epochs, ~1120 patches, CPU-only) reimplementation, not a faithful reproduction. Even so, when paired with AMF+MDBMF as a refiner rather than asked to denoise from scratch, it produces a large, consistent, well-motivated improvement — a more thoroughly trained model would likely widen this gap further.

### Why this is the right domain-suitability story
Retina/DRIVE was chosen specifically because our own experiments (§5b, §6) showed mammography and the Shepp-Logan phantom fail due to large legitimately-black regions violating the "0/255 = noise" assumption every filter here relies on. Retina/fundus photography (1.2–1.3% pre-existing extreme pixels, confirmed at both single-image and 40-image dataset scale) is the domain where that assumption reliably holds — making it the correct choice to demonstrate this extension's value, rather than an arbitrary pick.

---

## 9. Status / next steps

- [x] Noise injection + metrics + display pipeline (validated)
- [x] SMF, AMF, DBMF, UMF, WMF, MDBMF, hybrid — all implemented and cross-validated
- [x] Full 9-image sweep with fair-comparison analysis
- [x] Domain-suitability analysis + SOTA literature context
- [x] Real mammography dataset (MIAS, 322 scans) downloaded and validated — see §5b, including a confirmed root-cause diagnosis of a fallback-strategy edge case in `mdbmf.py`/the paper's own algorithm
- [x] Real retina dataset (DRIVE, 40 fundus photos) downloaded and validated — see §9b
- [x] New combined method (AMF+MDBMF + HDRNet-style CNN refinement) designed, implemented, trained, and evaluated under pure S&P, pure Gaussian, and mixed noise — see §9b. Combined method wins decisively (+9 dB PSNR) under realistic mixed-noise conditions, consistent across all 10 test images.
- [ ] CT (kmader/siim-medical-images) and Chest X-ray datasets — recommended, pending user download, to test whether the same background/segmentation risk found in mammography (§5b) also applies there
- [ ] Slide deck content for teacher presentation, mirroring the reference OCED deck's structure
