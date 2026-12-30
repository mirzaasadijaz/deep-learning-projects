# Next-word prediction with an LSTM

> **Learning project.** A small word-level language model, trained on one short book to study sequence models, data leakage and overfitting.

**Notebook:** [Next_Word_Predictor.ipynb](Next_Word_Predictor.ipynb)

## Data

*Metamorphosis* by Franz Kafka, translated by David Wyllie, from [Project Gutenberg eBook 5200](https://www.gutenberg.org/ebooks/5200). The notebook downloads the text on first use.

The English translation is copyrighted. Its Gutenberg file says "This is a COPYRIGHTED Project Gutenberg eBook" and contains the terms of use, so the text is not included in this repository.

## Method

1. Remove the Gutenberg licence text and convert to lower case.
2. Split the book's lines in order: 80% training, 10% validation, 10% test.
3. Build the vocabulary (2,314 entries) from the training lines only.
4. Turn each line into (previous words, next word) pairs, separately for each split.
5. Train Embedding(100) → LSTM(150) → Dropout(0.3) → softmax, with early stopping on validation loss.
6. Compare with two baselines, then generate text at several temperatures.

## Results

Next-word accuracy on the last 10% of the book (1,992 examples, one run, seed 42):

| Model | Test accuracy |
|---|---|
| **Bigram counts** (most frequent word after the previous one) | **11.95%** |
| LSTM | 9.34% (23.8% top-5) |
| Always the most common word | 5.62% |

**The LSTM does not beat the bigram model.** With about 16,400 training examples and 731,000 parameters, it starts to overfit after five epochs. 8.4% of the test words never occur in the training text, so no model here can get them right.

### Why this differs from the earlier version

An earlier version reported about 92.5% accuracy. That was measured on the training text after 100 epochs, with no held-out data, so it showed memorisation. Its early stopping and checkpointing also never worked, because they monitored validation metrics that did not exist.

## Run

Install the repository first (see the [main README](../README.md#installation)), then from this folder:

```bash
jupyter notebook Next_Word_Predictor.ipynb
```

To generate your own text, change the last code cell:

```python
print(generate_text("Gregor woke up and", n_words=30, temperature=0.7))
```

## Limitations

- One short book is far too little data for a useful language model. The generated text is not coherent.
- The model sees at most 17 previous words and only within one printed line, so it never learns across line breaks.
- The Keras `Tokenizer` is a legacy class. `TextVectorization` is the current replacement.
- Generated text may repeat phrases from the copyrighted translation.
