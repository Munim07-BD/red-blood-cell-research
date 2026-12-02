# Rare Red Blood Cell Morphology Counting in Crowded Microscopy Images

**Research proposal: Joint detection and count learning for rare RBC shapes on Chula-RBC-12**

---

## 1. Background and problem

Red blood cell (RBC) morphology is used to diagnose disorders such as anemia and thalassemia. Some of the most informative cell shapes, such as **teardrop cells (dacrocytes)**, are also the rarest. In a blood smear, cells often touch or overlap. When cells are close together, automated systems tend to merge neighbours or miss them. This causes **undercounting**, and the errors are likely to fall hardest on rare categories, which the model has seen least often.

The original Chula-RBC-12 study (Naruenatthanaset et al., 2021) handled this problem in two separate stages:
1. a hand-crafted segmentation stage that separates overlapping cells with concave points and ellipse fitting (88.9% separation accuracy), and
2. an EfficientNet classifier with imbalance handling (best macro F1 = 0.868; teardrop F1 ≈ 0.82–0.89).

That pipeline classifies cells after they have been isolated. It does not optimise **how many** cells of each type are reported for an image, and it does not report how errors change as crowding increases.

## 2. Research objective

To develop and evaluate a convolutional neural network that **locates and counts red blood cells by morphological category** in crowded microscopy images, with a focus on rare categories.

## 3. Research questions and hypotheses

- **RQ1.** Does adding an image-level count output, with a consistency penalty linking it to the detection output, reduce the per-category counting error of rare RBC types?
  *H1: Joint learning reduces negative bias (undercounting) for rare categories compared with a detection-only baseline.*
- **RQ2.** Does that benefit grow as local crowding increases?
  *H2: The reduction in rare-category undercounting is larger in crowded regions than in sparse regions.*
- **RQ3.** Are rare-category weighting and count consistency complementary?
  *H3: The combination outperforms either component alone on rare-category counting error.*

## 4. Dataset

**Chula-RBC-12** (Chulalongkorn University; Nikon DS-Fi2-L3, 1000× magnification, 640 × 480 px). Each annotation is a **cell centre (x, y) and a category label**, so per-category counts can be derived without new manual labelling.

Verified counts in our copy of the dataset:

| Item | Value |
|---|---|
| Images / images with non-empty label files | 738 / 621 |
| Labelled cells | 22,106 across 13 categories (12 original + Elliptocyte, added Nov 2021) |
| Normal / Teardrop | 6,330 / 307 (paper reports 6,286 / 305) |
| Teardrop distribution | 127 images, at most 10 per image |
| Other rare categories | Uncategorised 184, Microcyte 461, Macrocyte 689 |

Source: Zenodo record 5656057 (https://zenodo.org/records/5656057) and the authors' GitHub repository. We will confirm which release we use and report its counts.

**Annotation completeness.** Not every image labels every visible cell. For example, image `1.jpg` has 117 labels for about 120 visible cells, while image `200.jpg` has 13 labels (all Burr cells) for about 60 visible cells. 228 of 621 labelled images have fewer than 15 labels. Counting ground truth is therefore only trustworthy on fully annotated images. The method and evaluation below are designed around this.

## 5. Proposed methodology

1. **Pre-processing.** Background colour normalisation, following the original study, which reported accuracy falling from 0.90 to 0.63 without it.
2. **Baseline detector.** A centre-point CNN (CenterNet-style heatmap, ResNet/EfficientNet backbone). It outputs one heatmap per category, and peaks in each heatmap give cell locations and categories.
3. **Count branch.** A second head regresses the number of cells of each category in the image or crop.
4. **Consistency penalty.** The detection heatmaps are normalised into density maps whose sum is a differentiable count. A loss term penalises disagreement between this count and the count head's output, per category.
5. **Rare-category weighting.** Inverse-root-frequency class weights (1/√f). The original study found these gentler weights more stable than 1/f.
6. **Handling incomplete labels.** Cells found by classical segmentation (Otsu thresholding) that have no annotation are marked **ignore** in the detection loss instead of being treated as background. The count and consistency losses are applied only to images flagged as fully annotated.

## 6. Proposed novelty

Previous work on this dataset addresses overlapping-cell separation and class imbalance as separate stages. Combining detection and density/count objectives is established in crowd counting. **Our contribution is to test whether local–global count consistency specifically reduces rare-morphology undercounting, and how that effect varies with crowding.** A second contribution is an evaluation protocol for this dataset that:
- separates **per-category errors** (wrong type) from **total-count errors** (missed or extra cells),
- stratifies results by a **crowding measure computed from the image itself**, not only from the possibly incomplete labels, and
- accounts for **incomplete annotation**.

## 7. Experimental design

| ID | Model | Purpose |
|---|---|---|
| A | Detection-only baseline | Reference |
| B | A + count head | Effect of the count output alone |
| C | B + consistency penalty | Effect of local–global consistency |
| D | A + rare-category weighting | Effect of weighting alone |
| E | C + rare-category weighting | Full model (tests H3) |

- **Splits.** 5-fold cross-validation **grouped by original image**, so crops from the same image never appear in both training and test. Loss weights are tuned on a validation fold only.
- **Crowding.** Each cell's nearest-neighbour distance and local density are computed from segmented blobs. Regions are binned into sparse, medium and crowded tertiles.
- **Metrics.**
  - Per category and per crowding bin: **mean absolute counting error (MAE)** and **signed bias**, where negative means undercounting.
  - Total-count MAE, reported separately from per-category errors.
  - Detection precision, recall and F1 with distance-based matching.
  - 95% bootstrap confidence intervals over images; 3 random seeds per model.
- **Qualitative.** Overlays of predicted vs. true centres, predicted counts, and typical missed or extra detections, especially in crowded areas.

## 8. Expected outcomes

- A trained model that detects and counts 13 RBC categories.
- A quantitative answer to whether count consistency reduces rare-category undercounting, and whether that depends on crowding.
- A reproducible evaluation protocol and code for counting on Chula-RBC-12.

## 9. Risks and mitigation

| Risk | Mitigation |
|---|---|
| Incomplete annotation makes count targets wrong | Ignore masks for unlabelled blobs; count losses and evaluation only on audited, fully annotated images |
| Few rare cells in crowded regions (by label distance, only 48 of 307 teardrops have a neighbour within 40 px) | Grouped 5-fold CV over all images, bootstrap CIs, and results reported as effect sizes; additional rare classes (Microcyte, Macrocyte, Uncategorised) analysed |
| Many images dominated by one category (241 of 621 have ≥ 80% of cells from one class), so the count head could learn slide appearance instead of cells | Colour normalisation, crop-level training, and checking whether the count head agrees with the detections |
| Label disagreement between experts (noted in the original study) | Report per-class confusion; treat borderline size classes (Micro/Macro/Normal) with caution |

## 10. Reference

Naruenatthanaset, K., Chalidabhongse, T. H., Palasuwan, D., Anantrasirichai, N., & Palasuwan, A. (2021). *Red Blood Cell Segmentation with Overlapping Cell Separation and Classification on Imbalanced Dataset.* arXiv:2012.01321.
