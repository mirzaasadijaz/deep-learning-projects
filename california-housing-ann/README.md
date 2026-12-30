# California housing prices with a tuned neural network

> **Learning project.** Tunes a small network for tabular regression and checks whether it beats simpler models. It does not beat a random forest.

**Notebook:** [housing_ANN_improved.ipynb](housing_ANN_improved.ipynb)

## Data

California Housing (1990 census): 20,640 districts, 8 numeric features, no missing values. scikit-learn downloads it on first use. The target is the median house value in units of $100,000, capped at 5.0.

## Method

1. Split into 64% training, 16% validation and 20% test.
2. Fit the scaler on the training set only.
3. Fit three baselines on the same training rows.
4. Tune depth, width, activation, L2, dropout and learning rate with Keras Tuner Hyperband (90 trials), using the validation set.
5. Retrain the best configuration with early stopping, then compare all models once on the test set.
6. Check residuals and permutation importance.

Best configuration: 3 hidden layers (12, 4 and 4 units), ReLU, dropout 0.1, L2 4.3e-5, learning rate 0.006.

## Results

Measured on 4,128 test districts (one run, seed 42). RMSE and MAE are in units of $100,000:

| Model | R² | RMSE | MAE |
|---|---|---|---|
| **Random forest** | **0.800** | **0.512** | **0.334** |
| Tuned ANN | 0.735 | 0.589 | 0.424 |
| Linear regression | 0.577 | 0.745 | 0.534 |
| Mean of the training target | 0.000 | 1.145 | 0.905 |

![Actual versus predicted prices, residuals and a Q-Q plot for the tuned ANN](../assets/california-housing-residuals.png)

- Latitude, longitude and median income matter most to the network.
- The vertical line at 5.0 in the first plot is the price cap. The network underestimates many of these districts.
- The network rarely predicts below about $80,000, so it overestimates the cheapest districts.

The earlier version reported R² 0.732 for the network, but it tuned and stopped training on the test set. It also trained on 80% of the data instead of 64%, so the two results are not directly comparable.

## Run

Install the repository first (see the [main README](../README.md#installation)), then from this folder:

```bash
jupyter notebook housing_ANN_improved.ipynb
```

The search writes its state to `kt_dir/`, which Git ignores.

## Limitations

- The search allows at most 32 units per layer. Larger networks were not tried.
- A random split ignores geography: neighbouring districts can fall in both training and test sets, which makes every score here somewhat optimistic for new regions.
- Prices are from 1990 and must not be used for real valuations.
- Results come from a single split and seed.
