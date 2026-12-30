"""Text preparation, baselines and sampling for the next-word model."""

from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

START_MARKER = "*** START OF THE PROJECT GUTENBERG EBOOK"
END_MARKER = "*** END OF THE PROJECT GUTENBERG EBOOK"


def strip_gutenberg_boilerplate(text: str) -> str:
    """Return the book text between the Project Gutenberg start and end markers."""
    start, end = text.find(START_MARKER), text.find(END_MARKER)
    if start == -1 or end < start:
        raise ValueError("Project Gutenberg start/end markers not found.")
    body_start = text.find("\n", start) + 1  # Skip the rest of the marker line.
    return text[body_start:end].strip()


def split_lines(
    lines: Sequence[str], val_fraction: float = 0.1, test_fraction: float = 0.1
) -> tuple[list[str], list[str], list[str]]:
    """Split lines into consecutive train, validation and test blocks.

    Splitting happens before n-gram prefixes are built. Prefixes of one line share almost
    all their words, so splitting afterwards would leak training text into the held-out sets.
    """
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Fractions must be positive and sum to less than 1.")
    lines = [line for line in lines if line.strip()]
    test_start = int(len(lines) * (1 - test_fraction))
    val_start = int(len(lines) * (1 - test_fraction - val_fraction))
    return lines[:val_start], lines[val_start:test_start], lines[test_start:]


def build_prefix_dataset(
    token_lists: Sequence[Sequence[int]], context_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Turn each line into (left-padded context, next token) pairs.

    Contexts longer than ``context_length`` keep their most recent tokens.
    """
    if context_length < 1:
        raise ValueError("context_length must be at least 1.")
    contexts, targets = [], []
    for tokens in token_lists:
        for i in range(1, len(tokens)):
            context = list(tokens[max(0, i - context_length) : i])
            contexts.append([0] * (context_length - len(context)) + context)
            targets.append(tokens[i])
    return (
        np.array(contexts, dtype=np.int32).reshape(-1, context_length),
        np.array(targets, dtype=np.int32),
    )


class BigramBaseline:
    """Predict the word that most often followed the previous word in training."""

    def fit(self, contexts: np.ndarray, targets: np.ndarray) -> "BigramBaseline":
        followers: dict[int, Counter] = defaultdict(Counter)
        for previous, target in zip(contexts[:, -1], targets, strict=True):
            followers[int(previous)][int(target)] += 1
        self.most_common_ = int(Counter(targets.tolist()).most_common(1)[0][0])
        self.next_word_ = {k: c.most_common(1)[0][0] for k, c in followers.items()}
        return self

    def predict(self, contexts: np.ndarray) -> np.ndarray:
        return np.array([self.next_word_.get(int(p), self.most_common_) for p in contexts[:, -1]])


def sample_token(
    probabilities: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
    forbidden: Sequence[int] = (0,),
) -> int:
    """Choose a token id. A temperature of 0 means greedy decoding.

    Args:
        forbidden: Token ids that must never be produced, such as padding.
    """
    if temperature < 0:
        raise ValueError("temperature must be 0 or greater.")
    probabilities = np.array(probabilities, dtype=np.float64)
    probabilities[list(forbidden)] = 0.0
    if temperature == 0:
        return int(probabilities.argmax())
    with np.errstate(divide="ignore"):
        scaled = np.log(probabilities) / temperature
    weights = np.exp(scaled - scaled.max())
    return int(rng.choice(len(weights), p=weights / weights.sum()))
