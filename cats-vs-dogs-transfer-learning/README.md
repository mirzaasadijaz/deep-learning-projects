# Cats vs dogs with transfer learning

> **Learning project.** Reuses MobileNetV2, pretrained on ImageNet, in two phases: feature extraction, then fine-tuning.

**Notebook:** [cats_dogs_binary.ipynb](cats_dogs_binary.ipynb)

## Data

Microsoft Cats vs Dogs has about 25,000 photos in two balanced classes. It is not included here because of its size.

1. Download [kagglecatsanddogs_5340.zip](https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip) (about 800 MB).
2. Extract it into a `datasets/` folder here, so that the layout is:

```
cats-vs-dogs-transfer-learning/
└── datasets/
    └── PetImages/
        ├── Cat/
        └── Dog/
```

If you already have the older layout (`datasets/archive/kagglecatsanddogs_3367a/PetImages`), change `DATA_DIR` in the first code cell instead.

The notebook moves files that are not valid JPEGs to `datasets/quarantine`. It never deletes your data. In the recorded run it moved 233 files.

## Method

- **Split:** 80% training, 10% validation, 10% test, stratified by class (19,815 / 2,477 / 2,477 images).
- **Network:** augmentation → MobileNetV2 at 160×160 → global average pooling → dropout 0.3 → one sigmoid unit. 2,259,265 parameters in total.
- **Phase 1:** 5 epochs training only the new head (1,281 parameters), learning rate 1e-3.
- **Phase 2:** 5 epochs with the last 30 layers unfrozen, learning rate 1e-5.
- The checkpoint with the lowest validation loss is evaluated once on the test set.

## Results

Measured on 2,477 test images (one run, seed 42):

| Metric | Value |
|---|---|
| **Accuracy** | **98.99%** |
| Recall, cats | 99.52% |
| Recall, dogs | 98.46% |
| ROC-AUC | 0.999 |
| Baseline: always the most common class | 50.10% |

Fine-tuning lowered the best validation loss from 0.0435 to 0.0359. The best validation accuracy was 98.71% in both phases.

The earlier version reported 98.44% on a validation set that was also used to choose the best epoch. It had no test set, and its cleaning step permanently deleted images, including valid ones without a JFIF header.

## Run

Install the repository first (see the [main README](../README.md#installation)), then from this folder:

```bash
jupyter notebook cats_dogs_binary.ipynb
```

Expect 3 to 4 minutes per epoch on a 4-core CPU. To classify your own photo, save it as `datasets/my_photo.jpg` and run the last code cell.

## Limitations

- ImageNet already includes many cat and dog breeds, so the task is easy for this pretrained network.
- The dataset contains a few exact duplicate photos. Nine groups span the test set and another split, which can affect the accuracy by about 0.4 percentage points at most.
- The model always answers cat or dog, whatever the photo shows.
- Results come from a single split and seed.
