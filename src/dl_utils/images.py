"""Image loading, validation and dataset splitting."""

import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def load_image(path: str | Path, size: tuple[int, int], grayscale: bool = False) -> np.ndarray:
    """Load an image as a float32 batch of one, scaled to [0, 1].

    Args:
        path: Image file.
        size: Target ``(width, height)``.
        grayscale: Return one channel instead of three.

    Returns:
        Array of shape ``(1, height, width, channels)``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        with Image.open(path) as image:
            image = image.convert("L" if grayscale else "RGB").resize(size)
            array = np.asarray(image, dtype=np.float32) / 255.0
    except UnidentifiedImageError as error:
        raise ValueError(f"Not a readable image: {path}") from error
    return array.reshape(1, size[1], size[0], 1 if grayscale else 3)


def match_mnist_polarity(batch: np.ndarray) -> np.ndarray:
    """Invert an image with a light background, since MNIST digits are white on black.

    The background is estimated from the median of the border pixels.
    """
    image = batch[0, :, :, 0]
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    return 1.0 - batch if np.median(border) > 0.5 else batch


def is_jpeg_decodable(path: str | Path) -> bool:
    """Return True if the file is a complete JPEG image."""
    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                return False
            image.load()
    except (OSError, SyntaxError, ValueError):
        return False
    return True


def quarantine_invalid_images(
    data_dir: str | Path, class_names: Sequence[str], quarantine_dir: str | Path
) -> list[Path]:
    """Move files that are not decodable JPEGs out of the dataset, without deleting them.

    Returns:
        The original paths of the files that were moved.
    """
    data_dir, quarantine_dir = Path(data_dir), Path(quarantine_dir)
    if quarantine_dir.resolve().is_relative_to(data_dir.resolve()):
        raise ValueError("quarantine_dir must be outside data_dir.")

    moved = []
    for class_name in class_names:
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class folder not found: {class_dir}")
        for path in sorted(p for p in class_dir.iterdir() if p.is_file()):
            if not is_jpeg_decodable(path):
                target = quarantine_dir / class_name / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(path, target)
                moved.append(path)
    return moved


def split_image_paths(
    data_dir: str | Path,
    class_names: Sequence[str],
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 42,
) -> dict[str, tuple[list[str], list[int]]]:
    """Create disjoint, class-stratified train, validation and test file lists.

    Labels are the positions in ``class_names``.
    """
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Fractions must be positive and sum to less than 1.")

    paths: list[str] = []
    labels: list[int] = []
    for label, class_name in enumerate(class_names):
        class_dir = Path(data_dir) / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class folder not found: {class_dir}")
        files = sorted(str(p) for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        paths += files
        labels += [label] * len(files)

    held_out = val_fraction + test_fraction
    train_x, rest_x, train_y, rest_y = train_test_split(
        paths, labels, test_size=held_out, stratify=labels, random_state=seed
    )
    val_x, test_x, val_y, test_y = train_test_split(
        rest_x, rest_y, test_size=test_fraction / held_out, stratify=rest_y, random_state=seed
    )
    return {"train": (train_x, train_y), "val": (val_x, val_y), "test": (test_x, test_y)}
