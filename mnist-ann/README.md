# MNIST with a fully connected network

> **Learning project.** A first neural network for image classification, and the reference point for the [CNN project](../mnist-cnn/).

**Notebook:** [MNIST_ANN.ipynb](MNIST_ANN.ipynb)

## Data

MNIST: 60,000 training and 10,000 test images of handwritten digits (28×28, grayscale). Keras downloads it on first use. Pixels are scaled to [0, 1].

## Method

Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(32, ReLU) → Dropout(0.2) → Dense(10, softmax), 104,938 parameters in total.

Training uses Adam, batch size 64 and early stopping on the last 20% of the training set, with the best weights restored. The test set is used only for the final evaluation.

## Results

Measured on the 10,000 test images (one run, seed 42):

| Model | Test accuracy |
|---|---|
| **ANN** | **97.92%** |
| Logistic regression (first 10,000 training images) | 90.42% |
| Always the most common digit | 11.35% |

Macro F1 is 0.9791 and the Matthews correlation coefficient is 0.9769. The notebook also has training curves, a confusion matrix and the most confident mistakes.

The earlier version reported 97.40%, with batch size 10 and the weights from the last epoch instead of the best one.

## Run

Install the repository first (see the [main README](../README.md#installation)), then from this folder:

```bash
jupyter notebook MNIST_ANN.ipynb
```

## Limitations

- Flattening discards the 2-D structure of the image, which is why the CNN does better.
- Results come from a single seed.
- Accuracy on real photos of handwriting was not measured and will be lower.
