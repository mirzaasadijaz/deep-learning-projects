import numpy as np
import pytest
from PIL import Image

from dl_utils.images import (
    load_image,
    match_mnist_polarity,
    quarantine_invalid_images,
    split_image_paths,
)


def save_jpeg(path, size=(8, 8), **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(path, "JPEG", **kwargs)


def test_load_image_shape_and_range(tmp_path):
    save_jpeg(tmp_path / "a.jpg", size=(50, 20))
    assert load_image(tmp_path / "a.jpg", (32, 16)).shape == (1, 16, 32, 3)
    gray = load_image(tmp_path / "a.jpg", (28, 28), grayscale=True)
    assert gray.shape == (1, 28, 28, 1)
    assert gray.max() == pytest.approx(1.0)


def test_load_image_reports_bad_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg", (28, 28))
    (tmp_path / "text.jpg").write_text("not an image")
    with pytest.raises(ValueError, match="readable"):
        load_image(tmp_path / "text.jpg", (28, 28))


def test_polarity_inverts_only_light_backgrounds():
    dark = np.zeros((1, 28, 28, 1), dtype=np.float32)
    dark[0, 10:18, 10:18] = 1.0
    np.testing.assert_array_equal(match_mnist_polarity(dark), dark)
    np.testing.assert_array_equal(match_mnist_polarity(1.0 - dark), dark)


def test_quarantine_moves_bad_files_and_keeps_exif_jpegs(tmp_path):
    data = tmp_path / "data"
    save_jpeg(data / "Cat" / "good.jpg")
    # The old header check looked for "JFIF" and deleted valid EXIF images like this one.
    exif = Image.Exif()
    exif[0x010E] = "photo"
    save_jpeg(data / "Dog" / "exif.jpg", exif=exif)
    (data / "Dog" / "broken.jpg").write_bytes(b"\xff\xd8JFIF truncated")

    moved = quarantine_invalid_images(data, ["Cat", "Dog"], tmp_path / "bad")

    assert [p.name for p in moved] == ["broken.jpg"]
    assert (tmp_path / "bad" / "Dog" / "broken.jpg").exists()
    assert (data / "Dog" / "exif.jpg").exists()


def test_quarantine_must_be_outside_dataset(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        quarantine_invalid_images(tmp_path, [], tmp_path / "bad")


def test_split_is_disjoint_stratified_and_repeatable(tmp_path):
    for name in ("Cat", "Dog"):
        (tmp_path / name).mkdir()
        for i in range(50):
            (tmp_path / name / f"{i}.jpg").touch()
        (tmp_path / name / "Thumbs.db").touch()

    splits = split_image_paths(tmp_path, ["Cat", "Dog"], seed=1)
    sets = {key: set(paths) for key, (paths, _) in splits.items()}
    assert {key: len(value) for key, value in sets.items()} == {"train": 80, "val": 10, "test": 10}
    assert len(set.union(*sets.values())) == 100
    assert sum(splits["test"][1]) == 5
    assert splits == split_image_paths(tmp_path, ["Cat", "Dog"], seed=1)
