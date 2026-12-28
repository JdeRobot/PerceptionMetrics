import cv2
import numpy as np
import pandas as pd
import pytest

from perceptionmetrics.datasets.segmentation import ImageSegmentationDataset


def _make_dataset(tmp_path, ontology, is_label_rgb=True):
    """Create a minimal image segmentation dataset for testing."""
    return ImageSegmentationDataset(
        dataset=pd.DataFrame(),
        dataset_dir=str(tmp_path),
        ontology=ontology,
        is_label_rgb=is_label_rgb,
    )


def _write_rgb_image(path, rgb_image):
    """Write an RGB image using OpenCV's expected BGR input format."""
    bgr_image = rgb_image[:, :, ::-1]
    assert cv2.imwrite(str(path), bgr_image)


def test_read_rgb_label(tmp_path):
    """Known RGB colours should be converted to their class indices."""
    ontology = {
        "road": {"idx": 1, "rgb": [128, 64, 128]},
        "car": {"idx": 2, "rgb": [0, 0, 142]},
    }

    dataset = _make_dataset(tmp_path, ontology)

    rgb_image = np.array(
        [
            [
                [128, 64, 128],
                [0, 0, 142],
            ]
        ],
        dtype=np.uint8,
    )

    image_path = tmp_path / "label.png"
    _write_rgb_image(image_path, rgb_image)

    label = dataset.read_label(str(image_path))

    expected = np.array([[1, 2]], dtype=np.uint8)
    assert np.array_equal(label, expected)
    assert label.dtype == np.uint8


def test_unknown_rgb_colour_maps_to_zero(tmp_path):
    """Colours absent from the ontology should remain class zero."""
    ontology = {
        "road": {"idx": 1, "rgb": [128, 64, 128]},
    }

    dataset = _make_dataset(tmp_path, ontology)

    rgb_image = np.array(
        [[[1, 2, 3]]],
        dtype=np.uint8,
    )

    image_path = tmp_path / "unknown.png"
    _write_rgb_image(image_path, rgb_image)

    label = dataset.read_label(str(image_path))

    assert label[0, 0] == 0


def test_duplicate_rgb_uses_last_ontology_entry(tmp_path):
    """Duplicate colours should map to the last matching ontology entry."""
    ontology = {
        "first": {"idx": 1, "rgb": [10, 20, 30]},
        "second": {"idx": 2, "rgb": [10, 20, 30]},
    }

    dataset = _make_dataset(tmp_path, ontology)

    rgb_image = np.array([[[10, 20, 30]]], dtype=np.uint8)

    image_path = tmp_path / "duplicate.png"
    _write_rgb_image(image_path, rgb_image)

    label = dataset.read_label(str(image_path))

    assert label[0, 0] == 2


def test_invalid_rgb_length_raises_value_error(tmp_path):
    """Ontology RGB entries must contain exactly three channels."""
    ontology = {
        "invalid": {"idx": 1, "rgb": [255, 0]},
    }

    dataset = _make_dataset(tmp_path, ontology)

    rgb_image = np.array([[[255, 0, 0]]], dtype=np.uint8)

    image_path = tmp_path / "invalid.png"
    _write_rgb_image(image_path, rgb_image)

    with pytest.raises(ValueError, match="three"):
        dataset.read_label(str(image_path))


def test_ontology_change_rebuilds_lookup(tmp_path):
    """Changing the ontology should update the cached colour lookup."""
    ontology = {
        "road": {"idx": 1, "rgb": [10, 20, 30]},
    }

    dataset = _make_dataset(tmp_path, ontology)

    image_path = tmp_path / "changed.png"

    first_image = np.array([[[10, 20, 30]]], dtype=np.uint8)
    _write_rgb_image(image_path, first_image)

    first_label = dataset.read_label(str(image_path))
    assert first_label[0, 0] == 1

    # Modify the existing ontology after the first lookup.
    ontology["road"]["idx"] = 5
    ontology["road"]["rgb"] = [40, 50, 60]

    second_image = np.array([[[40, 50, 60]]], dtype=np.uint8)
    _write_rgb_image(image_path, second_image)

    second_label = dataset.read_label(str(image_path))
    assert second_label[0, 0] == 5


def test_grayscale_label_is_unchanged(tmp_path):
    """Grayscale label images should continue to be read directly."""
    dataset = _make_dataset(
        tmp_path,
        ontology={},
        is_label_rgb=False,
    )

    expected = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint8)

    image_path = tmp_path / "grayscale.png"
    assert cv2.imwrite(str(image_path), expected)

    label = dataset.read_label(str(image_path))

    assert np.array_equal(label, expected)
