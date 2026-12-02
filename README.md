# Rare Red Blood Cell Counting in Crowded Microscopy Images

Final-year capstone research project on the **Chula-RBC-12** blood smear dataset.

A model can report the correct *total* number of cells and still miss the rare ones. If a smear has 17 normal cells and 3 teardrop cells, a model that reports 19 normal and 1 teardrop has the right total but has undercounted teardrops by two. This project tests whether a deep learning model undercounts **teardrop cells** less in crowded regions when it learns two ways to count them:

1. a **detector** that locates each cell centre and predicts its shape, and
2. a **direct count output** that estimates how many cells of each shape the whole image contains,

together with an **agreement penalty** that encourages the two counts to match. The main comparison is configuration **E** (both outputs, rare-shape weights and agreement) against **D** (the same without agreement), measured as signed teardrop counting bias in crowded image regions.

The full design is in [Proposal.docx](Proposal.docx) and the step-by-step method in [Implementation_Plan.md](Implementation_Plan.md).

---

## Status

| Phase | State |
|---|---|
| Steps 1–5: label exploration, coverage audit, duplicate detection, frozen split, crowding, colour normalisation | ✅ Done and verified |
| Step 2b: teardrop completeness review of the 91 test images | ⏳ In progress |
| Steps 6–16: model training (configurations A–E) and evaluation | Planned |

## Run the data preparation in Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Munim07-BD/red-blood-cell-research/blob/main/notebooks/Chula_RBC_Steps_1_to_5.ipynb)

Open [notebooks/Chula_RBC_Steps_1_to_5.ipynb](notebooks/Chula_RBC_Steps_1_to_5.ipynb) in Colab and choose **Runtime → Run all**. A CPU runtime is enough (about 3–5 minutes). On a fresh runtime the notebook downloads a pinned revision of the dataset, checks its fingerprint, reproduces the frozen split exactly, and downloads a ZIP of all tables, figures and the review gallery. Set `USE_DRIVE = True` in the first code cell to keep the results in Google Drive.

To run locally instead, install `numpy pandas scipy matplotlib opencv-python-headless` and run the notebook from the `notebooks/` folder; it finds `Dataset/` and `Label/` in the repository root.

## Key facts about the data

| Item | Value |
|---|---|
| Smear images | 738 (640 × 480 px), of which **621** have non-empty label files |
| Annotated cells | **22,106** across **13** classes (6,330 Normal, **307 Teardrop** in 127 images, 1,052 Elliptocyte) |
| Annotation coverage | Only 123 images have a label on ≥ 90% of segmented cells, and visual review found an unlabelled cell in every one of them. Labelled counts are therefore treated as lower bounds. |
| Duplicates | **31 pairs** of the same smear (21 byte-identical, 10 re-captured with a sub-pixel shift), each copy labelled differently. Duplicates are always kept in the same split. |
| Frozen split | **437 / 93 / 91** images (train / validation / test), with **228 / 38 / 41** labelled teardrops |
| Crowding | Each image is split into 4 quadrants; a quadrant's crowding is the median distance from each labelled cell to its nearest labelled neighbour. Training cut-offs: crowded ≤ 46.22 px, sparse ≥ 74.22 px. The test set has 14 teardrops in crowded regions. |

## Repository layout

```
├── Proposal.docx               research proposal
├── Implementation_Plan.md      step-by-step method, status and decisions
├── Research_Proposal.md        earlier draft (superseded by Proposal.docx)
├── notebooks/
│   └── Chula_RBC_Steps_1_to_5.ipynb   data preparation (Colab-ready)
├── splits/                     frozen outputs used by every experiment
│   ├── split.csv               train / val / test assignment (never changes)
│   ├── duplicates.csv          duplicate image pairs
│   ├── audit.csv               annotation coverage per image
│   ├── region_crowding.csv     crowding bin of every image quadrant
│   ├── crowding_thresholds.csv training-only cut-offs
│   ├── colour_shift.csv        per-image colour normalisation
│   ├── teardrop_review.csv     teardrop completeness check of the test set
│   └── count_review.csv        earlier full-frame visual review
├── Dataset/                    smear images (from Chula-RBC-12)
├── Label/                      centre-point labels (from Chula-RBC-12)
└── RBC Diseases/               images grouped by disease (from Chula-RBC-12)
```

`splits/folds.csv` and `notebooks/Chula_RBC_Steps_1_to_4.ipynb` come from an earlier 5-fold design and are kept only for the record. Do not use `folds.csv`: it puts copies of the same smear in both training and test sets.

---

## Dataset: Chula-RBC-12

This repository includes the Chula-RBC-12 dataset from the [Chula PIC Lab](https://github.com/Chula-PIC-Lab/Chula-RBC-12-Dataset), released under the MIT License (see [LICENSE](LICENSE)). It was collected at the Oxidation in Red Cell Disorders Research Unit, Chulalongkorn University, in 2019 using a Nikon DS-Fi2-L3 microscope at 1000× magnification. The original paper describes 706 images and 12 classes; this copy includes the later additions listed below.

**Changelog (from the dataset authors)**
- 04/12/2021: Anemia images were added to the `RBC Diseases` folder.
- 24/11/2021: Elliptocyte was added with 32 blood smear images and labels.

**Label format.** `Label/<n>.txt` holds the labels for `Dataset/<n>.jpg`, one cell per line:

```
x y class
```

where `x` and `y` are the cell centre in pixels and `class` is one of:

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | Normal cell | 7 | Teardrop |
| 1 | Macrocyte | 8 | Burr cell |
| 2 | Microcyte | 9 | Schistocyte |
| 3 | Spherocyte | 10 | Uncategorised |
| 4 | Target cell | 11 | Hypochromia |
| 5 | Stomatocyte | 12 | Elliptocyte |
| 6 | Ovalocyte | | |

115 images have no label file and 2 have an empty one; the project uses the remaining 621.

## Citation

If you use the dataset, please cite the original paper:

```bibtex
@misc{naruenatthanaset2021red,
      title={Red Blood Cell Segmentation with Overlapping Cell Separation and Classification on Imbalanced Dataset},
      author={Korranat Naruenatthanaset and Thanarat H. Chalidabhongse and Duangdao Palasuwan and Nantheera Anantrasirichai and Attakorn Palasuwan},
      year={2021},
      eprint={2012.01321},
      archivePrefix={arXiv},
      primaryClass={eess.IV}
}
```
