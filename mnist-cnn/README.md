# MNIST with a convolutional network

> **Learning project.** Uses convolution, augmentation, label smoothing, AdamW and cosine learning-rate decay on the same test set as the [fully connected network](../mnist-ann/).

**Notebook:** [MNIST_CNN.ipynb](MNIST_CNN.ipynb)

## Data

MNIST: 60,000 training and 10,000 test images of handwritten digits (28×28, grayscale). Keras downloads it on first use. Pixels are scaled to [0, 1].

## Method

- **Augmentation:** small rotations and zooms. No flips, because a flipped digit is not a valid digit.
- **Network:** three blocks of two 3×3 convolutions (32, 64 and 128 filters) with batch normalization, max pooling and dropout, then Dense(128) and a 10-way output. 437,610 parameters in total.
- **Training:** 12 epochs, batch size 128, label smoothing 0.1, validation on the last 15% of the training set. The test set is used only for the final evaluation.

## Results

Measured on the 10,000 test images (one run, seed 42):

| Model | Test accuracy | Errors |
|---|---|---|
| **CNN** | **99.44%** | 56 |
| [Fully connected network](../mnist-ann/) | 97.92% | 208 |

Macro F1 is 0.9944 and the Matthews correlation coefficient is 0.9938.

![Ten test digits the CNN misclassified with high confidence](../assets/mnist-cnn-mistakes.png)

*The ten most confident mistakes. Several are hard to read even for a person.*

The earlier version reported 99.25%, with early stopping after 6 epochs. Its evaluation cell used functions that were never imported, so the notebook failed when run from top to bottom.

## Run

Install the repository first (see the [main README](../README.md#installation)), then from this folder:

```bash
jupyter notebook MNIST_CNN.ipynb
```

Expect 1 to 2 minutes per epoch on a 4-core CPU. To classify your own digit, save it as `datasets/digit.png` in this folder and run the last code cell. Dark digits on a light background are inverted automatically.

## Limitations

- Results come from a single seed. The best epoch was the last one, so longer training might still help a little.
- Label smoothing makes the output probabilities unsuitable as confidence values.
- Accuracy on real photos of handwriting was not measured and will be lower. In the earlier version, one custom image was predicted with only 23% confidence.
