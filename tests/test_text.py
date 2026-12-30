import numpy as np
import pytest

from dl_utils.text import (
    BigramBaseline,
    build_prefix_dataset,
    sample_token,
    split_lines,
    strip_gutenberg_boilerplate,
)


def test_strip_gutenberg_boilerplate():
    text = (
        "licence\n*** START OF THE PROJECT GUTENBERG EBOOK TITLE ***\nOne morning\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK TITLE ***\nlicence"
    )
    assert strip_gutenberg_boilerplate(text) == "One morning"
    with pytest.raises(ValueError):
        strip_gutenberg_boilerplate("an error page")


def test_split_lines_keeps_order_and_drops_blanks():
    lines = [str(i) for i in range(10)] + ["", "  "]
    train, val, test = split_lines(lines)
    assert (train, val, test) == ([str(i) for i in range(8)], ["8"], ["9"])


def test_prefix_dataset_pads_left_and_truncates():
    contexts, targets = build_prefix_dataset([[1, 2, 3, 4], [5]], context_length=2)
    np.testing.assert_array_equal(contexts, [[0, 1], [1, 2], [2, 3]])
    np.testing.assert_array_equal(targets, [2, 3, 4])


def test_bigram_baseline_uses_previous_word_with_fallback():
    contexts, targets = build_prefix_dataset([[1, 2], [1, 2], [1, 3], [4, 2]], 3)
    model = BigramBaseline().fit(contexts, targets)
    np.testing.assert_array_equal(model.predict(np.array([[0, 0, 1], [0, 0, 99]])), [2, 2])


def test_sample_token_modes():
    rng = np.random.default_rng(0)
    probabilities = np.array([0.6, 0.3, 0.1])
    assert sample_token(probabilities, 0, rng) == 1  # Index 0 is padding and never chosen.
    draws = {sample_token(probabilities, 1.0, rng) for _ in range(100)}
    assert draws == {1, 2}
    with pytest.raises(ValueError):
        sample_token(probabilities, -1, rng)
