import os

import cv2
import numpy as np
import pandas as pd
import pytest

from perceptionmetrics.datasets.segmentation import ImageSegmentationDataset


def test_get_label_count_relative_paths(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify get_label_count resolves relative label paths against dataset_dir.

    Runs from a working directory outside dataset_dir to ensure relative paths
    (such as those in GAIA or exported datasets) are joined with dataset_dir.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: pathlib.Path
    :param monkeypatch: Pytest monkeypatch fixture
    :type monkeypatch: pytest.MonkeyPatch
    """
    dataset_dir = tmp_path / "dataset"
    other_dir = tmp_path / "elsewhere"
    (dataset_dir / "train").mkdir(parents=True)
    (dataset_dir / "val").mkdir(parents=True)
    other_dir.mkdir()

    # 2x2 mask: 3 pixels of class 0, 1 pixel of class 1
    train_label = np.array([[0, 0], [0, 1]], dtype=np.uint8)
    # 2x2 mask: 1 pixel of class 0, 3 pixels of class 2
    val_label = np.array([[0, 2], [2, 2]], dtype=np.uint8)
    cv2.imwrite(str(dataset_dir / "train" / "lbl_1.png"), train_label)
    cv2.imwrite(str(dataset_dir / "val" / "lbl_2.png"), val_label)

    df = pd.DataFrame(
        {
            "image": ["train/img_1.png", "val/img_2.png"],
            "label": ["train/lbl_1.png", "val/lbl_2.png"],
            "split": ["train", "val"],
        },
        index=["s1", "s2"],
    )
    ontology = {
        "background": {"idx": 0, "rgb": (0, 0, 0)},
        "road": {"idx": 1, "rgb": (128, 64, 128)},
        "sky": {"idx": 2, "rgb": (70, 130, 180)},
    }

    dataset = ImageSegmentationDataset(df, str(dataset_dir), ontology)
    monkeypatch.chdir(other_dir)

    all_counts = dataset.get_label_count()
    assert all_counts.dtype == np.uint64
    assert np.array_equal(all_counts, np.array([4, 1, 3], dtype=np.uint64))

    train_counts = dataset.get_label_count(splits=["train"])
    assert np.array_equal(train_counts, np.array([3, 1, 0], dtype=np.uint64))


def test_get_label_count_rgb_and_absolute_paths(tmp_path) -> None:
    """Verify get_label_count works with RGB masks, absolute paths, and globalized paths.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: pathlib.Path
    """
    label_path = str(tmp_path / "rgb_label.png")
    # RGB image with 2 pixels of (10, 20, 30) and 2 pixels of (40, 50, 60)
    rgb_label = np.array(
        [[[10, 20, 30], [10, 20, 30]], [[40, 50, 60], [40, 50, 60]]],
        dtype=np.uint8,
    )
    # cv2.imwrite expects BGR
    cv2.imwrite(label_path, rgb_label[:, :, ::-1])

    df = pd.DataFrame(
        {"image": [str(tmp_path / "img.png")], "label": [label_path], "split": ["val"]},
        index=["s1"],
    )
    ontology = {
        "class_a": {"idx": 0, "rgb": (10, 20, 30)},
        "class_b": {"idx": 2, "rgb": (40, 50, 60)},
    }

    dataset = ImageSegmentationDataset(df, str(tmp_path), ontology, is_label_rgb=True)
    counts = dataset.get_label_count(splits=["val"])
    assert np.array_equal(counts, np.array([2, 0, 2], dtype=np.uint64))

    # Also verify after make_fname_global() sets dataset_dir to None
    dataset.make_fname_global()
    assert dataset.dataset_dir is None
    counts_global = dataset.get_label_count(splits=["val"])
    assert np.array_equal(counts_global, np.array([2, 0, 2], dtype=np.uint64))


def test_get_label_count_skips_missing_labels(tmp_path) -> None:
    """Verify samples without label paths (None, NaN, or empty string) are skipped.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: pathlib.Path
    """
    lbl_file = tmp_path / "lbl.png"
    cv2.imwrite(str(lbl_file), np.array([[1, 1], [0, 1]], dtype=np.uint8))

    df = pd.DataFrame(
        {
            "image": ["img1.png", "img2.png", "img3.png", "img4.png"],
            "label": [os.path.basename(lbl_file), None, np.nan, ""],
            "split": ["test", "test", "test", "test"],
        },
        index=["s1", "s2", "s3", "s4"],
    )
    ontology = {
        "bg": {"idx": 0, "rgb": (0, 0, 0)},
        "fg": {"idx": 1, "rgb": (255, 255, 255)},
    }

    dataset = ImageSegmentationDataset(df, str(tmp_path), ontology)
    counts = dataset.get_label_count(splits=["test"])
    assert np.array_equal(counts, np.array([1, 3], dtype=np.uint64))


def test_get_label_count_raises_for_missing_split(tmp_path) -> None:
    """Verify get_label_count raises ValueError when a requested split is absent.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: pathlib.Path
    :raises ValueError: Expected when a requested split is not present in the dataset
    """
    df = pd.DataFrame(
        {"image": ["img1.png"], "label": ["lbl1.png"], "split": ["train"]},
        index=["s1"],
    )
    ontology = {"bg": {"idx": 0, "rgb": (0, 0, 0)}}
    dataset = ImageSegmentationDataset(df, str(tmp_path), ontology)

    with pytest.raises(ValueError, match="nonexistent"):
        dataset.get_label_count(splits=["nonexistent"])
