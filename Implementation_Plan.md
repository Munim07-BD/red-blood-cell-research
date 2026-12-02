# Implementation Plan: Rare RBC Counting in Crowded Images

How to get from the raw Chula-RBC-12 files to the experiment described in [Proposal.docx](Proposal.docx), one step at a time.

> **Source of truth.** `Proposal.docx` (Dec 2026) is the submitted proposal. Where it differs from the older [Research_Proposal.md](Research_Proposal.md) (5-fold CV, a different A–E table, blob-based crowding), **follow `Proposal.docx`**. Steps 1–5 are implemented in [notebooks/Chula_RBC_Steps_1_to_5.ipynb](notebooks/Chula_RBC_Steps_1_to_5.ipynb), which is ready to upload to Google Colab. The older `Chula_RBC_Steps_1_to_4.ipynb` is superseded.

---

## Status (2 Dec 2026)

| Step | State | Output |
|---|---|---|
| 1. Load and explore labels | ✅ Done | `outputs/data_prep/labels.csv`, `distributions.png`, `random_overlays_*.jpg` |
| 2. Coverage audit | ✅ Done | `splits/audit.csv`, `outputs/data_prep/blobs.csv` (ignore masks), `coverage.png` |
| 2b. Teardrop check of test images | ⏳ **Gallery ready, review not yet done** (0 / 91) | `outputs/data_prep/teardrop_review_gallery.html` → `splits/teardrop_review.csv`, `Label_test_corrected/` |
| 3. Crowding (quadrants) | ✅ Done. Training cut-offs **46.22 / 74.22 px** | `splits/region_crowding.csv`, `splits/crowding_thresholds.csv`, `crowding.png` |
| 4. Duplicates + single split | ✅ Done. **437 / 93 / 91 images, 228 / 38 / 41 teardrops**, 31 duplicate pairs grouped | `splits/split.csv`, `splits/duplicates.csv` |
| 5. Colour normalisation | ✅ Done (per-image shifts) | `splits/colour_shift.csv`, `colour_normalisation.png` |
| Full-frame visual review | ✅ Done earlier for the 123 auto-complete images: **0 passed** | `splits/count_review.csv` |
| 6 onwards | Not started | — |

> **Verified (2 Dec 2026):** a fresh re-run of the notebook reproduces every output byte for byte, and an independent check from the raw `Label/` and `Dataset/` files confirms all Step 1–4 numbers above. `Proposal.docx` now uses the frozen training cut-offs (46.22 / 74.22 px, previously 45.63 / 72.75).

---

## 0. Feasibility check

**Verdict: still feasible, but the evaluation must be changed.** Model and compute are not the problem. The annotations are. The notebook showed that **no labelled image can currently be trusted as a complete full-frame count**, so the "reference count" in the proposal is a *lower bound* on the true count unless we check it. Steps 2b and 15 below handle that.

### What works in your favour
- **Labels already exist.** Centre points and categories are exactly what a centre-point detector needs.
- **The dataset is small.** 621 labelled 640 × 480 images. One Colab T4 trains a ResNet-18 model in well under an hour.
- **Standard methods.** Centre heatmap + shape classifier + count head + weighted loss is about 300–500 lines of PyTorch.
- **The single split keeps compute low.** 5 configurations × 3 seeds = 15 final runs (about 5–8 GPU-hours).
- **The proposal's crowding definition reproduces.** Using quadrant median nearest-labelled-neighbour distance over *all* images gives tertiles of 46.0 / 72.8 px, close to the proposal's training-only 45.63 / 72.75 px.

### Problems found in the data

| # | Problem | Evidence | What to do |
|---|---|---|---|
| 1 | **No image is verified fully labelled** | Automatic screen: 123 / 621 images have coverage ≥ 0.90. Visual review of those 123: **121 have at least one visible unlabelled RBC**, 2 are uncertain at the edge, **0 pass**. 2,074 labels have no retained parent blob. | Treat labelled counts as lower bounds. Use ignore masks in training. For the primary endpoint, do a **teardrop-only completeness check** on the test set (Step 2b). |
| 2 | **Many images are only sparsely labelled** | `200.jpg`: 13 labels (all Burr) for ~60 cells. 228 of 621 images have < 15 labels. Images 401, 498, 578 have 3–9 labels each. | Ignore masks on unlabelled blobs; do not treat unlabelled cells as background. |
| 3 | **Labelled-neighbour crowding is biased in partial images** | Unlabelled neighbours are invisible, so a sparsely labelled image looks *sparse*. The proposal's crowding uses labelled neighbours. | Keep the proposal's definition as the main analysis; report the **blob-density crowding** already computed by the notebook as a sensitivity check (Step 3). |
| 4 | **Few teardrops in crowded regions** | With the frozen split, the test set has **14 labelled teardrops in crowded regions, from only 6 images** (17 intermediate, 10 sparse). | Report n images and n labelled cells next to every number; use paired bootstrap CIs; interpret small differences cautiously (the proposal already says this). |
| 5 | **Slides dominated by one class** | 241 / 621 images have ≥ 80% of cells from one category. | Colour normalisation; check whether the count head agrees with the detector, not just with slide appearance. |
| 6 | **31 pairs of duplicate images, labelled differently** | 21 byte-identical pairs (e.g. 52/54, 296/298, 560/607 … 577/623) and 10 re-captures of the same field with a sub-pixel shift (233/234, 243/244, 251/252, 262/263, 267–272 / 273–278). Of 1,303 labels in the first copy of each pair, only 695 lie within 10 px of a label in the other copy, and 108 of those disagree on class. The old `folds.csv` put copies on opposite sides of the test boundary in **every** fold. | ✅ Grouped in `split.csv` (590 independent groups). Optionally merge the two label sets for training (decision point 4). |
| 7 | **Count supervision is thin on "complete" images** | The 123 auto-complete images contain only 27 teardrops (16 images). | Train the count head on all training images but compare it with a **masked soft count** that skips ignore regions (Step 11). |

### What you need
- Python 3.12 is installed locally, but the base interpreter has no `pandas`/`opencv`. Use **Google Colab** (as the proposal says), or create a venv locally.
- Packages: `torch`, `torchvision`, `timm`, `opencv-python-headless`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`.
- GPU: Colab free-tier T4 is enough.

---

## Project folder layout

```
Chula-RBC-12-Dataset-main/
├── Dataset/                 # images (given)
├── Label/                   # x y class (given)
├── notebooks/
│   ├── Chula_RBC_Steps_1_to_5.ipynb   # done: Steps 1–5 + 2b gallery (Colab-ready)
│   ├── Chula_RBC_Steps_1_to_4.ipynb   # superseded
│   └── Chula_RBC_Training.ipynb       # next: Steps 6–16 in Colab
├── splits/
│   ├── split.csv            # frozen 437/93/91 split, duplicates grouped
│   ├── duplicates.csv       # 31 duplicate pairs (exact / near)
│   ├── audit.csv            # coverage per image
│   ├── region_crowding.csv  # quadrant crowding per region
│   ├── crowding_thresholds.csv   # quadrant + blob-tile cut-offs (training only)
│   ├── colour_shift.csv     # per-image background shift (Step 5)
│   ├── teardrop_review.csv  # teardrop completeness check (fill in, Step 2b)
│   ├── count_review.csv     # earlier full-frame review (0 passed)
│   └── folds.csv            # superseded (leaks duplicates); do not use
├── Label_test_corrected/    # test labels + added teardrops (written by Step 2b)
└── outputs/data_prep/       # tables, figures, review gallery
```

---

## Phase 1: Prepare the data

### Step 1: Load and explore the data ✅
Done in the notebook. Verified: 738 images, 621 with non-empty labels (115 missing, 2 empty), 22,106 cells, 13 classes, 307 teardrops in 127 images (max 10 per image), 6,330 Normal, 1,052 Elliptocyte. Dataset fingerprint `362519…8e4e`.

### Step 2: Annotation coverage audit ✅
Done: green channel → CLAHE (2.0, 8×8) → inverse Otsu → external contours, drop blobs < 200 px² or touching the border. `coverage = blobs with ≥ 1 label / all blobs`; `complete = coverage ≥ 0.90`. Result: 123 / 621 complete automatically, 0 after visual review.

**Use of the audit from here on:**
- The blob table (`outputs/steps_1_4/blobs.csv`) supplies the **ignore mask**: blobs without any label are ignored in the detection loss.
- `coverage` is reported per test image as context, not used as a filter.

### Step 2b: Teardrop completeness check on the test set (~1–2 hours, ⏳ to do)
The primary endpoint is **teardrop** bias, so the reference only needs to be complete *for teardrops*, not for all 13 classes. This is far cheaper than relabelling whole images.
1. Open `outputs/data_prep/teardrop_review_gallery.html` in a browser. It shows the 91 test images with gold rings on labelled teardrops.
2. For each image click **All teardrops labelled**, **Missed teardrops** (then click the centre of each unlabelled teardrop), or **Uncertain**.
3. Copy the `TEARDROP_REVIEW = {...}` block from the top of the gallery into the notebook's review cell and run it. It writes `splits/teardrop_review.csv` and `Label_test_corrected/` (original labels + added teardrops; `Label/` is never changed). Images marked uncertain or left pending are excluded from teardrop counting.
4. Do this **before** looking at any model predictions, so the review is blind to the models. Ideally a second person checks the "missed" ones.

> **Why it matters:** if an annotator skipped a teardrop, a model that finds it is scored as *overcounting*. Without this check, a negative teardrop bias could mean "the model misses teardrops" or "the labels miss them".

### Step 3: Crowding ✅
**Main definition (from the proposal):**
1. Divide each 640 × 480 image into **4 equal regions** (2 × 2 quadrants of 320 × 240 px).
2. For each labelled cell, find the distance to its closest **labelled** neighbour in the **full image** (neighbours across a quadrant boundary count).
3. Region crowding = **median** of those distances for the cells in the region.
4. Fit tertiles on **training regions only**: crowded ≤ **46.22 px**, sparse ≥ **74.22 px**, otherwise intermediate (1,633 training regions). Frozen in `splits/crowding_thresholds.csv`.
5. Regions with no measurable distance are **unscored for crowding** (161 of 2,484 regions).
6. Saved as `splits/region_crowding.csv` (`image_id, split, region, x0, y0, n_labels, n_teardrops, median_nn, crowding`).

**Sensitivity check:** blob density per 160 × 160 px tile from segmentation, which includes unlabelled cells (training tertiles 4 and 6 blobs per tile; `outputs/data_prep/tile_crowding.csv`). If the E-vs-D conclusion flips between the two definitions, say so in the write-up.

### Step 4: Freeze the single split ✅
1. **Duplicates:** same file hash, or correlation ≥ 0.98 between 64 × 48 greyscale thumbnails (duplicates score ≥ 0.988; the most similar non-duplicate pair scores 0.71). 31 pairs → 590 groups, saved in `splits/duplicates.csv`.
2. **Split by group**, stratified by teardrop presence, with a seed search that matches the proposal's table exactly:

   | | Train | Val | Test |
   |---|---|---|---|
   | Images | 437 | 93 | 91 |
   | Teardrop-positive images | 89 | 19 | 19 |
   | Labelled teardrops | 228 | 38 | 41 |
   | Labelled cells | 15,003 | 3,620 | 3,483 |

3. The test and validation IDs are embedded in the notebook, so a fresh Colab run reproduces this split exactly (the notebook checks the dataset fingerprint first).
4. `splits/split.csv` is written once and **never changed**; the notebook reuses and validates it on every run.
5. Do not use the old `folds.csv`. If you ever run the 5-fold extension, regenerate the folds with the duplicate groups.

### Step 5: Colour normalisation ✅
Follows Eq. 1 of the original paper: background = pixels outside the dilated Otsu foreground; mean background per image vs. the global mean over **training** images (B, G, R = 164.0, 170.1, 157.8). Instead of caching re-encoded images, the per-image shift is stored in `splits/colour_shift.csv`; the training loader applies
`np.clip(bgr + shift_bgr, 0, 255)`.

---

## Phase 2: Build training targets

Both targets come from the same annotations (proposal: "Prepare the data").

### Step 6: Detection targets (output stride 4 → 160 × 120 for a full image)
- **Centre map (1 channel, class-agnostic):** a 2-D Gaussian at each labelled centre, σ ≈ 1.5–2 px at stride 4 (cell ≈ 40 px ≈ 10 output px). Combine overlapping Gaussians with element-wise **max** (CenterNet).
- **Shape target:** at each labelled centre (3 × 3 output px around it), the class index 0–12. Elsewhere: no shape loss.
- **Ignore mask:** pixels of blobs with no label → no centre-map loss. This stops unlabelled cells from being taught as background.

### Step 7: Count targets
- `count[c]` = number of labelled centres of shape `c` in the image (13 values, 0 to 128).
- These are **labelled** counts, i.e. lower bounds in partial images. Step 11 handles this.

### Step 8: Inputs and augmentation
- Train on **full 640 × 480 images**, because the count head predicts whole-image counts (batch 8 fits a T4 with ResNet-18). Random crops are optional; if used, recompute counts for the crop (centre-inside rule).
- Augmentation: **horizontal/vertical flips and 180° rotation only.** No scaling (it would turn Normal into Macro/Microcytes) and no colour jitter (it would fake Hypochromia), the same choice as the original paper.
- Keep augmentation identical across configurations A–E.

---

## Phase 3: Models (the proposal's four building blocks)

All configurations share one network, one training budget and one detection rule.

### Step 9: Detector (proposal item 1)
- **Backbone:** ResNet-18 (pretrained, `timm`) + small upsampling neck → stride 4.
- **Centre head:** 3×3 conv → ReLU → 1×1 conv → sigmoid → `P_center(x, y)`.
- **Shape head:** 3×3 conv → ReLU → 1×1 conv → softmax over 13 → `P_shape(c | x, y)`.
- **Losses:** focal loss on the centre map (ignore mask applied) + cross-entropy on the shape head at labelled centres.
- **Inference (detection rule):** 3×3 max-pool NMS on `P_center`, keep peaks above a threshold, assign each peak `argmax P_shape`. **Detector count** for shape `c` = number of peaks assigned to `c`.
- **Threshold:** chosen per configuration on validation, with the **same criterion** every time (maximise class-agnostic F1 on validation, ignore regions excluded).

**Sanity check:** overfit 5 images and confirm every labelled cell is found before going further.

### Step 10: Direct count output (proposal item 2)
- Branch from the deepest backbone features: global average pool → MLP → 13 **non-negative** outputs (softplus).
- **Loss:** L1 on `log(1 + count)` (robust for counts from 0 to 128).
- Trained on all training images against the labelled counts.

### Step 11: Agreement penalty (proposal item 3)
1. **Soft count** for shape `c`:
   `S_c = (1/K) · Σ_(x,y) P_center(x,y) · P_shape(c | x,y)`,
   where `K` is the sum of one Gaussian target (the mass of one cell's peak). Without dividing by `K`, every cell contributes many pixels, not one.
2. **Mask the soft count:** sum only outside the ignore mask. The labelled count does not include unlabelled cells, so the detector's mass on unlabelled blobs must not be compared with it. Without this mask the agreement term would push the detector to **suppress unlabelled cells**, which is undercounting.
3. **Agreement loss:** `L_agree = Σ_c w_c · |S_c − N_c|`, where `N_c` is the count-head output.
4. **Total loss:** `L = L_center + L_shape + λ_count · L_count + λ_agree · L_agree`. The labels keep supervising both outputs (the proposal stresses that two outputs can agree and still be wrong).

> **Calibration check before training:** apply the soft-count formula to the *targets* (Gaussian map × one-hot shape). `Σ/K` should equal the labelled count to within ~2%. If it falls short on crowded images, overlapping Gaussians are losing mass under the max rule. Use a smaller σ or compute `K` per image from the target.

> Optional ablation: stop the gradient into the count head inside `L_agree`, so agreement only pushes the detector. Report it only if you run it.

### Step 12: Rare-shape weights (proposal item 4)
- `w_c = (1 / f_c)^α`, normalised to mean 1, where `f_c` is the shape frequency in the **training** split. Start at α = 0.5 (1/√f, which the original paper found more stable than 1/f).
- Apply `w_c` to the shape cross-entropy, the count loss and the agreement loss.
- Tune α and λ on **validation** once, then **fix** them for every configuration that uses them.

### Step 13: The five configurations (from the proposal)

| ID | Configuration | Question it answers |
|---|---|---|
| **A** | Detector alone | How well does counting individual detections work? |
| **B** | Detector + rare-shape weights | Do weights help on their own? |
| **C** | Detector + direct count output (equal weights) | Does a second supervised task help? |
| **D** | Both outputs + rare-shape weights, **no agreement** | Do the two additions help together? |
| **E** | D + agreement penalty | **Does agreement itself help? Main comparison: E vs D.** |

### Step 14: Training settings (starting point)

| Setting | Value |
|---|---|
| Optimiser | AdamW, lr 1e-3 heads, 1e-4 backbone |
| Schedule | cosine, fixed epoch budget (e.g. 100), same for all configurations |
| Model selection | checkpoint with best validation teardrop MAE (same rule for all) |
| Tuning grid | α ∈ {0.5, 1.0}; λ_count, λ_agree ∈ {0.01, 0.1, 1.0}, picked on validation teardrop MAE with 1 seed |
| Final runs | 5 configurations × 3 seeds = **15 runs** |
| Test set | touched **once**, after all settings are frozen |

---

## Phase 4: Evaluation

### Step 15: Counting metrics (proposal's "How we decide whether the idea worked")
Counts come from the **detector** (peaks), for every configuration. The count head is analysed separately (Step 17).

- **Image level:** for each shape, compare detector counts with reference counts on the same test images.
- **Region level:** assign each detected centre to its quadrant; compare with the labels in that quadrant; group by the quadrant's crowding bin.
- **MAE** = mean |predicted − reference|.
- **Signed bias** = mean (predicted − reference). Negative = undercounting.
- **Reference counts:**
  - Teardrop: corrected test labels from Step 2b (or only images marked `teardrop_complete = yes`).
  - Other shapes: labelled counts. **State in the paper that these are lower bounds**, so a positive bias on them can mean unlabelled real cells.

**Primary test (pre-specified in the proposal):** does E bring **crowded-region teardrop bias** closer to zero than D, while keeping teardrop MAE the same or lower?

**Also report:** sparse and intermediate regions, image-level counts for all 13 shapes, and **the number of contributing images and labelled cells for each cell of every table.**

### Step 16: Extra detections and statistics
- **Extra detections:** match predictions to labels with the Hungarian algorithm (radius 15 px). Split unmatched detections into (a) inside an unlabelled blob, which may be a real unlabelled cell, and (b) elsewhere, which are likely false positives. Only (b) is clear evidence of extra detections.
- **Localisation vs. shape errors:** class-agnostic recall ("missed the cell") vs. shape accuracy of matched cells ("wrong type").
- **Statistics:** paired bootstrap over test images (1,000 resamples) of the E − D difference in crowded-region teardrop bias and MAE, giving 95% CIs. Average over the 3 seeds first. Report effect sizes, e.g. "teardrop bias went from −0.8 to −0.3 cells per crowded region".

### Step 17: Does the count head learn real counts?
Scatter count-head output vs. detector count per shape on test images. If the count head tracks slide appearance (problem 5) rather than cells, it will disagree with the detector on mixed slides.

### Step 18: Optional extensions (only if time allows)
- 5-fold grouped CV (with duplicates grouped) for tighter CIs.
- The original paper's two-stage pipeline (segmentation + EfficientNet-B1) as an external baseline.

---

## Phase 5: Figures and write-up

### Step 19: Figures
1. **Annotated test images** showing missed, extra and misclassified cells (the proposal promises these), with emphasis on crowded regions.
2. **Teardrop bias by crowding bin**, one line per configuration A–E, with CIs (the main result figure).
3. Per-shape MAE bar chart with CIs.
4. Shape confusion matrix for matched detections.
5. Count-head vs. detector scatter (Step 17).
6. Coverage histogram and duplicate-pair examples (data section).

### Step 20: Write-up structure
1. Introduction: the 17 + 3 vs. 19 + 1 example (correct total, wrong teardrop count)
2. Related work: Naruenatthanaset et al., centre-point detection, count/density learning, class imbalance
3. Dataset **and annotation audit**: coverage, 0 fully verified images, duplicate pairs with conflicting labels. This is a contribution in itself.
4. Method: detector, count output, agreement penalty, rare-shape weights, ignore masks
5. Evaluation protocol: split, crowding definition, teardrop completeness check, metrics
6. Results: E vs D first, then the other comparisons
7. Discussion: when does agreement help, and when not?
8. Limitations: lower-bound references for non-teardrop shapes, few crowded-region teardrops, labelled-neighbour crowding, single centre

---

## Timeline

| Week | Work | Deliverable |
|---|---|---|
| 1–2 | Steps 1–5: explore, audit, duplicates, split, crowding, colour | ✅ Done: `Chula_RBC_Steps_1_to_5.ipynb` and `splits/` |
| 3 | Step 2b teardrop review; start the training notebook | `teardrop_review.csv`, `Label_test_corrected/` |
| 4 | Steps 6–9: targets, soft-count calibration check, detector pilot | Config A on validation |
| 5 | Steps 10–12: count head, agreement, weights; tuning | B–E on validation, frozen settings |
| 6 | Step 14: final runs | 15 runs |
| 7–8 | Steps 15–17: evaluation and statistics | Result tables with CIs |
| 9–10 | Step 19: figures and error gallery | Figure set |
| 11–12 | Step 20: write-up and buffer | Report |

Adjust to the real deadline. Week 3 is the critical one: if Step 2b finds many missed teardrop labels, discuss with your supervisor before training.

---

## Decision points for your supervisor

1. ~~Elliptocyte as a 13th class?~~ **Decided: yes** (13 shapes, as in the proposal).
2. ~~Crowding definition?~~ **Decided: quadrants + median labelled-neighbour distance** (proposal). Blob density is the sensitivity check.
3. **Reference counts.** No image passed full visual review. Is a teardrop-only completeness check of the 91 test images (Step 2b) acceptable as the reference for the primary endpoint?
4. **Duplicate pairs.** Both copies are already in the same split. For training, either keep both label sets as separate samples (simplest) or merge them into one image with the union of labels (more complete, but 108 class conflicts to resolve).
5. **Count-loss scope.** Default: all training images with a masked soft count (Step 11). Alternative: count losses only on the 123 auto-complete images, but these hold only 27 teardrops.

---

## Next actions

- [x] Grouped 437/93/91 split with duplicates kept together (Step 4)
- [x] Quadrant crowding with training-only cut-offs (Step 3)
- [x] Colour-normalisation shifts (Step 5)
- [x] Update the crowding cut-offs in `Proposal.docx` to 46.22 / 74.22 px
- [ ] Complete the teardrop review in the gallery and run the review cell (Step 2b)
- [ ] Build targets and run the soft-count calibration check (Steps 6–7, 11)
- [ ] Train config A on Colab and pass the 5-image overfit check
