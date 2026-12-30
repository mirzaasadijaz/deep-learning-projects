# CIFAR-10 with a compact CNN

> **Learning project.** Trains a small CNN from scratch on colour images and studies which classes it confuses.

**Notebook:** [CNN_image_classification.ipynb](CNN_image_classification.ipynb)

## Data

CIFAR-10: 50,000 training and 10,000 test images (32×32, RGB) in 10 balanced classes. Keras downloads it on first use (about 170 MB). Pixels are scaled to [0, 1].

## Method

- **Split:** 45,000 training and 5,000 validation images, stratified by class. The test set is used only for the final evaluation.
- **Augmentation:** horizontal flips, small rotations, zooms and contrast changes.
- **Network:** three 3×3 convolutions (32, 64 and 128 filters) with batch normalization, max pooling and dropout, then global average pooling, Dense(64) and a 10-way output. 104,202 parameters in total.
- **Training:** Adam, batch size 64, at most 50 epochs. The learning rate halves when the validation loss stalls.

## Results

Measured on the 10,000 test images (one run, seed 42):

| Metric | Value |
|---|---|
| **Accuracy** | **76.68%** |
| Top-3 accuracy | 94.63% |
| Macro F1 | 0.761 |
| Macro ROC-AUC | 0.974 |
| Baseline: logistic regression on 5,000 training images | 37.53% |

![Confusion matrix on the test set](../assets/cifar10-confusion-matrix.png)

- Best classes: automobile (F1 0.89) and ship (F1 0.87).
- Lowest recall: cat (0.48) and dog (0.51).
- Lowest precision: frog (0.63), because other animals are often labelled as frogs.

The earlier version reported 78.91%, but it used the test set for early stopping and checkpointing. It also trained on all 50,000 images for up to 70 epochs, so the two scores are not directly comparable.

## Run

Install the repository first (see the [main README](../README.md#installation)), then from this folder:

```bash
jupyter notebook CNN_image_classification.ipynb
```

Expect about 1 minute per epoch on a 4-core CPU. To classify your own images, put `.jpg` or `.png` files in a `datasets/` folder here and run the last code cell.

## Limitations

- Training reached the 50-epoch limit while still improving slightly.
- The network is small and probably underfits. A deeper or pretrained network would score higher.
- Large photos lose most of their detail at 32×32, and accuracy on them was not measured.
- The logistic regression baseline stopped before full convergence, so it is only a rough reference.
- Results come from a single seed.
