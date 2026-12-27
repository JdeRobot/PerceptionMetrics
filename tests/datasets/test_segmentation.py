"""Unit tests for ImageSegmentationDataset prediction evaluation."""

import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from perceptionmetrics.datasets.generic import GenericImageSegmentationDataset
from perceptionmetrics.datasets.segmentation import ImageSegmentationDataset


def _write_mask(path: Path, mask: np.ndarray) -> None:
    """Write a single-channel uint8 segmentation mask image to disk.

    :param path: Output image file path
    :type path: Path
    :param mask: 2D uint8 array of class indices
    :type mask: np.ndarray
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).save(path)


def _write_dummy_rgb(path: Path, shape=(4, 4, 3)) -> None:
    """Write a dummy RGB image to disk.

    :param path: Output image file path
    :type path: Path
    :param shape: Image shape as (H, W, C), defaults to (4, 4, 3)
    :type shape: tuple, optional
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros(shape, dtype=np.uint8)).save(path)


def _create_ontology(path: Path) -> dict:
    """Write a two-class ontology JSON file and return the parsed ontology.

    :param path: Output JSON file path
    :type path: Path
    :return: Binary segmentation ontology mapping class names to indices and RGB colors
    :rtype: dict
    """
    ontology = {
        "background": {"idx": 0, "rgb": [0, 0, 0]},
        "foreground": {"idx": 1, "rgb": [255, 255, 255]},
    }
    path.write_text(json.dumps(ontology), encoding="utf-8")
    return ontology


def test_eval_preds_generic_absolute_label_paths_inverted_predictions(
    tmp_path: Path,
) -> None:
    """Regression test for Issue #730 with GenericImageSegmentationDataset.

    Verifies that when ``row["label"]`` contains an absolute path (as produced by
    ``GenericImageSegmentationDataset``), ``predictions_dir`` is not discarded by
    ``os.path.join`` and inverted predictions yield ``IoU == 0.0`` instead of
    evaluating the ground truth against itself (``IoU == 1.0``).

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: Path
    """
    dataset_dir = tmp_path / "dataset"
    preds_dir = tmp_path / "preds"
    ontology_fname = tmp_path / "ontology.json"
    _create_ontology(ontology_fname)

    gt_mask = np.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.uint8)
    inv_pred_mask = 1 - gt_mask

    for sample in ("sample1", "sample2"):
        _write_dummy_rgb(dataset_dir / "images" / f"{sample}.png", shape=(2, 4, 3))
        _write_mask(dataset_dir / "labels" / f"{sample}.png", gt_mask)
        _write_mask(preds_dir / "labels" / f"{sample}.png", inv_pred_mask)

    dataset = GenericImageSegmentationDataset(
        data_suffix="images/*.png",
        label_suffix="labels/*.png",
        ontology_fname=str(ontology_fname),
        test_dataset_dir=str(dataset_dir),
    )

    assert all(os.path.isabs(p) for p in dataset.dataset["label"])

    results = dataset.eval_preds(predictions_dir=str(preds_dir), split="test")

    assert results.loc["iou", "background"] == pytest.approx(0.0)
    assert results.loc["iou", "foreground"] == pytest.approx(0.0)
    assert results.loc["iou", "macro"] == pytest.approx(0.0)
    assert results.loc["iou", "micro"] == pytest.approx(0.0)


def test_eval_preds_generic_nested_relative_subdirectories(tmp_path: Path) -> None:
    """Verify absolute label paths preserve nested subdirectories under predictions_dir.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: Path
    """
    dataset_dir = tmp_path / "dataset"
    preds_dir = tmp_path / "preds"
    ontology_fname = tmp_path / "ontology.json"
    _create_ontology(ontology_fname)

    gt_mask = np.array([[0, 1], [0, 1]], dtype=np.uint8)
    inv_pred_mask = 1 - gt_mask

    _write_dummy_rgb(dataset_dir / "seq0" / "images" / "frame1.png", shape=(2, 2, 3))
    _write_mask(dataset_dir / "seq0" / "labels" / "frame1.png", gt_mask)
    _write_mask(preds_dir / "seq0" / "labels" / "frame1.png", inv_pred_mask)

    dataset = GenericImageSegmentationDataset(
        data_suffix="*/images/*.png",
        label_suffix="*/labels/*.png",
        ontology_fname=str(ontology_fname),
        test_dataset_dir=str(dataset_dir),
    )

    results = dataset.eval_preds(predictions_dir=str(preds_dir), split="test")

    assert results.loc["iou", "background"] == pytest.approx(0.0)
    assert results.loc["iou", "foreground"] == pytest.approx(0.0)
    assert results.loc["iou", "macro"] == pytest.approx(0.0)


def test_eval_preds_relative_label_paths(tmp_path: Path) -> None:
    """Verify relative label paths (including nested subdirectories) work properly.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: Path
    """
    dataset_dir = tmp_path / "dataset"
    preds_dir = tmp_path / "preds"
    ontology = _create_ontology(tmp_path / "ontology.json")

    gt_mask = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    inv_pred_mask = 1 - gt_mask

    rel_image = os.path.join("test", "seq0", "image-sample1.png")
    rel_label = os.path.join("test", "seq0", "label-sample1.png")

    _write_dummy_rgb(dataset_dir / rel_image, shape=(2, 2, 3))
    _write_mask(dataset_dir / rel_label, gt_mask)
    _write_mask(preds_dir / rel_label, inv_pred_mask)

    df = pd.DataFrame.from_dict(
        {"sample1": (rel_image, rel_label, "test")},
        orient="index",
        columns=["image", "label", "split"],
    )
    dataset = ImageSegmentationDataset(
        dataset=df,
        dataset_dir=str(dataset_dir),
        ontology=ontology,
    )

    results = dataset.eval_preds(predictions_dir=str(preds_dir), split="test")

    assert results.loc["iou", "background"] == pytest.approx(0.0)
    assert results.loc["iou", "foreground"] == pytest.approx(0.0)
    assert results.loc["iou", "macro"] == pytest.approx(0.0)
    assert results.loc["iou", "micro"] == pytest.approx(0.0)


def test_eval_preds_absolute_label_paths_after_make_fname_global(
    tmp_path: Path,
) -> None:
    """Verify eval_preds handles absolute paths when dataset_dir is None.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: Path
    """
    dataset_dir = tmp_path / "dataset"
    preds_dir = tmp_path / "preds"
    ontology_fname = tmp_path / "ontology.json"
    _create_ontology(ontology_fname)

    gt_mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    inv_pred_mask = 1 - gt_mask

    _write_dummy_rgb(dataset_dir / "images" / "sample1.png", shape=(2, 2, 3))
    _write_mask(dataset_dir / "labels" / "sample1.png", gt_mask)
    _write_mask(preds_dir / "sample1.png", inv_pred_mask)

    dataset = GenericImageSegmentationDataset(
        data_suffix="images/*.png",
        label_suffix="labels/*.png",
        ontology_fname=str(ontology_fname),
        test_dataset_dir=str(dataset_dir),
    )
    dataset.make_fname_global()
    assert dataset.dataset_dir is None

    results = dataset.eval_preds(predictions_dir=str(preds_dir), split="test")

    assert results.loc["iou", "background"] == pytest.approx(0.0)
    assert results.loc["iou", "foreground"] == pytest.approx(0.0)
    assert results.loc["iou", "macro"] == pytest.approx(0.0)


def test_eval_preds_absolute_label_paths_outside_dataset_dir(
    tmp_path: Path,
) -> None:
    """Verify eval_preds does not escape predictions_dir when test labels lie outside dataset_dir.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: Path
    """
    train_dir = tmp_path / "train"
    test_dir = tmp_path / "test"
    preds_dir = tmp_path / "preds"
    ontology_fname = tmp_path / "ontology.json"
    _create_ontology(ontology_fname)

    gt_mask = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    inv_pred_mask = 1 - gt_mask

    _write_dummy_rgb(train_dir / "images" / "train1.png", shape=(2, 2, 3))
    _write_mask(train_dir / "labels" / "train1.png", gt_mask)
    _write_dummy_rgb(test_dir / "images" / "test1.png", shape=(2, 2, 3))
    _write_mask(test_dir / "labels" / "test1.png", gt_mask)
    _write_mask(preds_dir / "test1.png", inv_pred_mask)

    dataset = GenericImageSegmentationDataset(
        data_suffix="images/*.png",
        label_suffix="labels/*.png",
        ontology_fname=str(ontology_fname),
        train_dataset_dir=str(train_dir),
        test_dataset_dir=str(test_dir),
    )

    results = dataset.eval_preds(predictions_dir=str(preds_dir), split="test")

    assert results.loc["iou", "background"] == pytest.approx(0.0)
    assert results.loc["iou", "foreground"] == pytest.approx(0.0)
    assert results.loc["iou", "macro"] == pytest.approx(0.0)


def test_eval_preds_missing_prediction_raises_file_not_found(tmp_path: Path) -> None:
    """Verify missing prediction files raise FileNotFoundError even with absolute GT paths.

    :param tmp_path: Pytest temporary directory fixture
    :type tmp_path: Path
    """
    dataset_dir = tmp_path / "dataset"
    preds_dir = tmp_path / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ontology_fname = tmp_path / "ontology.json"
    _create_ontology(ontology_fname)

    gt_mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    _write_dummy_rgb(dataset_dir / "images" / "sample1.png", shape=(2, 2, 3))
    _write_mask(dataset_dir / "labels" / "sample1.png", gt_mask)

    dataset = GenericImageSegmentationDataset(
        data_suffix="images/*.png",
        label_suffix="labels/*.png",
        ontology_fname=str(ontology_fname),
        test_dataset_dir=str(dataset_dir),
    )

    with pytest.raises(FileNotFoundError, match=re.escape(str(preds_dir))):
        dataset.eval_preds(predictions_dir=str(preds_dir), split="test")
