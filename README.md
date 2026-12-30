# Deep learning projects

Six small deep learning projects in TensorFlow/Keras, covering images, tabular data and text. Each one is a notebook that runs from raw data to an evaluation on a held-out test set.

> **These are learning projects, not production software.** They were built to practise core techniques and honest evaluation. Every result below comes from one training run with one random seed.

## Projects and results

| Project | Task | Technique | Test result | Best simple baseline |
|---|---|---|---|---|
| [mnist-ann](mnist-ann/) | Digit classification | Fully connected network | 97.92% accuracy | 90.42% (logistic regression) |
| [mnist-cnn](mnist-cnn/) | Digit classification | CNN with augmentation | 99.44% accuracy | 97.92% (the ANN above) |
| [cifar10-cnn](cifar10-cnn/) | Photo classification, 10 classes | Compact CNN from scratch | 76.68% accuracy | 37.53% (logistic regression) |
| [cats-vs-dogs-transfer-learning](cats-vs-dogs-transfer-learning/) | Photo classification, 2 classes | MobileNetV2 fine-tuning | 98.99% accuracy | 50.10% (most common class) |
| [california-housing-ann](california-housing-ann/) | House price regression | Tuned dense network | R² 0.735 | **R² 0.800 (random forest wins)** |
| [next-word-lstm](next-word-lstm/) | Next-word prediction | LSTM language model | 9.3% accuracy | **12.0% (bigram counts win)** |

In two of the six projects a simpler model is better. The project READMEs explain why.

![Confusion matrix of the CIFAR-10 CNN on the test set](assets/cifar10-confusion-matrix.png)

*CIFAR-10 confusion matrix. More figures are in the notebooks.*

## Learning objectives

- Build dense, convolutional, recurrent and pretrained networks in Keras.
- Split data so that tuning and early stopping never see the test set.
- Compare every network with a simple baseline.
- Control overfitting with dropout, L2, augmentation and early stopping.
- Read results beyond one number, using confusion matrices, residuals and individual mistakes.

## Technology

Python, TensorFlow/Keras, Keras Tuner, scikit-learn, NumPy, pandas, Matplotlib and seaborn. Tests use pytest, and ruff checks style.

## Repository structure

```
├── mnist-ann/                        one folder per project:
├── mnist-cnn/                        a notebook and a README
├── cifar10-cnn/
├── cats-vs-dogs-transfer-learning/
├── california-housing-ann/
├── next-word-lstm/
├── src/dl_utils/                     helpers shared by the notebooks
├── tests/                            unit tests for the helpers
├── assets/                           figures used in the READMEs
└── pyproject.toml                    dependencies and tool settings
```

## Installation

Requires **Python 3.12 or 3.13**. The results were produced with Python 3.13, TensorFlow 2.22.1 and NumPy 2.4.6 on a CPU.

```bash
git clone https://github.com/mirzaasadijaz/deep-learning-projects.git
cd deep-learning-projects
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

The install step also makes `dl_utils` importable, which the notebooks need. Keep the NumPy limit in `pyproject.toml`: TensorFlow 2.22 fails to import with NumPy 2.6.

## Usage

Open a notebook from its own folder and run all cells:

```bash
cd mnist-ann
jupyter notebook MNIST_ANN.ipynb
```

Or train without opening the browser:

```bash
jupyter nbconvert --to notebook --execute --inplace MNIST_ANN.ipynb
```

Five datasets download automatically. Cats vs dogs needs a [manual download](cats-vs-dogs-transfer-learning/README.md#data) of about 800 MB. Datasets and trained models are ignored by Git.

The MNIST CNN, CIFAR-10 and cats vs dogs notebooks can predict your own images. Their READMEs explain where to put the files.

## Tests

```bash
pytest
```

The tests cover the shared helpers: metrics, image loading and splitting, text preparation and sampling. They need no dataset or training and finish in a few seconds.

## Reproducibility

Each notebook sets the Python, NumPy and TensorFlow seeds to 42. Results can still vary slightly between machines, because some TensorFlow operations are not deterministic.

## Limitations

- One run and one seed per project, so small differences between scores are not meaningful.
- No model was tested on data from outside its dataset.
- There is no deployment, API or monitoring.

## Author

**Asad Ijaz** · [GitHub](https://github.com/mirzaasadijaz)
