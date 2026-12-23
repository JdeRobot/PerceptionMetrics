"""Tests for the per-scan outputs of TorchLiDARSegmentationModel.eval.

With predictions_outdir, eval() must write one prediction file per scan holding
every point, and with results_per_sample one metrics CSV per scan. The LiDAR model
wrappers return each scan name either as a string (Open3D-ML) or as a one-item list
(mmdetection3d, SphereFormer and LSK3DNet), so both are tested. Inference is replaced
by a stand-in with known predictions, which keeps the test on CPU and independent of
the external LiDAR libraries.
"""

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

if isinstance(torch, MagicMock):
    pytest.skip("real torch/torchvision required", allow_module_level=True)

N_POINTS = 300
CLASS_NAMES = ["ground", "vegetation", "person", "vehicle"]
SCANS = ["scan0", "scan1"]


def _expected_pred(label: np.ndarray) -> np.ndarray:
    """Known predictions: right for the first half of the points, wrong afterwards.

    :param label: Ground-truth labels of a scan
    :type label: np.ndarray
    :return: Predicted labels
    :rtype: np.ndarray
    """
    pred = label.astype(np.int64)
    half = len(pred) // 2
    pred[half:] = (pred[half:] + 1) % len(CLASS_NAMES)
    return pred


@pytest.fixture
def lidar_dataset_dir(monkeypatch, tmp_path):
    """Force CPU and write two labelled scans, an ontology and a model config.

    :param monkeypatch: pytest monkeypatch fixture
    :type monkeypatch: pytest.MonkeyPatch
    :param tmp_path: pytest temporary directory
    :type tmp_path: pathlib.Path
    :return: Directory with point clouds, labels, ontology and config
    :rtype: pathlib.Path
    """
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    rng = np.random.default_rng(0)
    for scan in SCANS:
        points = rng.uniform(-40, 40, (N_POINTS, 4)).astype(np.float32)
        points.tofile(tmp_path / f"{scan}.bin")
        labels = rng.integers(0, len(CLASS_NAMES), N_POINTS).astype(np.uint32)
        labels.tofile(tmp_path / f"{scan}.label")

    ontology = {
        name: {"idx": i, "rgb": [i, i, i]} for i, name in enumerate(CLASS_NAMES)
    }
    (tmp_path / "ontology.json").write_text(json.dumps(ontology))
    model_cfg = {"model_format": "o3d_randlanet", "ignored_classes": ["ground"]}
    (tmp_path / "model_cfg.json").write_text(json.dumps(model_cfg))

    return tmp_path


def _build_dataset(dataset_dir):
    """Build a LiDAR dataset with the scans written by lidar_dataset_dir.

    :param dataset_dir: Directory written by the lidar_dataset_dir fixture
    :type dataset_dir: pathlib.Path
    :return: LiDAR segmentation dataset
    :rtype: LiDARSegmentationDataset
    """
    from perceptionmetrics.datasets.segmentation import LiDARSegmentationDataset

    dataset = pd.DataFrame(
        {
            "points": [f"{scan}.bin" for scan in SCANS],
            "label": [f"{scan}.label" for scan in SCANS],
            "split": ["test"] * len(SCANS),
        },
        index=SCANS,
    )
    ontology = json.loads((dataset_dir / "ontology.json").read_text())
    return LiDARSegmentationDataset(dataset, str(dataset_dir), ontology)


def _build_model(dataset_dir, name_as_list):
    """Build a LiDAR model whose inference returns known predictions.

    :param dataset_dir: Directory written by the lidar_dataset_dir fixture
    :type dataset_dir: pathlib.Path
    :param name_as_list: Return the scan name as a one-item list instead of a string
    :type name_as_list: bool
    :return: LiDAR segmentation model
    :rtype: TorchLiDARSegmentationModel
    """
    from perceptionmetrics.models.torch_segmentation import (
        TorchLiDARSegmentationModel,
    )

    model = TorchLiDARSegmentationModel(
        torch.nn.Linear(1, 1),
        str(dataset_dir / "model_cfg.json"),
        str(dataset_dir / "ontology.json"),
    )

    def get_sample(points_fname, model_cfg, label_fname=None, name=None, **kwargs):
        """Load only the labels of the scan.

        :param points_fname: Point cloud file (unused)
        :type points_fname: str
        :param model_cfg: Model configuration (unused)
        :type model_cfg: dict
        :param label_fname: Label file of the scan
        :type label_fname: str
        :param name: Scan name
        :type name: str
        :return: Sample with labels and name
        :rtype: dict
        """
        return {"label": np.fromfile(label_fname, dtype=np.uint32), "name": name}

    def inference(sample, model, model_cfg, measure_processing_time=False):
        """Return known predictions for the whole scan, as the wrappers do.

        :param sample: Sample built by get_sample
        :type sample: dict
        :param model: Model (unused)
        :type model: torch.nn.Module
        :param model_cfg: Model configuration (unused)
        :type model_cfg: dict
        :param measure_processing_time: Unused, defaults to False
        :type measure_processing_time: bool, optional
        :return: Predictions, labels and scan name
        :rtype: tuple
        """
        label = sample["label"]
        name = [sample["name"]] if name_as_list else sample["name"]
        pred = torch.from_numpy(_expected_pred(label))
        return pred, torch.from_numpy(label.astype(np.int64)), name

    model._get_sample = get_sample
    model._inference = inference
    return model


@pytest.mark.parametrize(
    "name_as_list", [False, True], ids=["name_is_string", "name_is_list"]
)
def test_eval_saves_every_point_of_each_scan(lidar_dataset_dir, name_as_list):
    """eval() must save one prediction file and one metrics CSV per scan, each
    covering every point of the scan.

    :param lidar_dataset_dir: Directory written by the lidar_dataset_dir fixture
    :type lidar_dataset_dir: pathlib.Path
    :param name_as_list: Return the scan name as a one-item list instead of a string
    :type name_as_list: bool
    """
    model = _build_model(lidar_dataset_dir, name_as_list)
    outdir = lidar_dataset_dir / "predictions"

    results = model.eval(
        _build_dataset(lidar_dataset_dir),
        split="test",
        predictions_outdir=str(outdir),
        results_per_sample=True,
    )

    expected_files = sorted(f"{scan}.{ext}" for scan in SCANS for ext in ("bin", "csv"))
    assert sorted(p.name for p in outdir.iterdir()) == expected_files

    total_matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)))
    for scan in SCANS:
        label = np.fromfile(lidar_dataset_dir / f"{scan}.label", dtype=np.uint32)

        # Prediction file: every point, in the original order
        saved_pred = np.fromfile(outdir / f"{scan}.bin", dtype=np.int64)
        np.testing.assert_array_equal(saved_pred, _expected_pred(label))

        # Metrics CSV: every point that is not ignored ("ground" is ignored)
        sample_results = pd.read_csv(outdir / f"{scan}.csv", index_col=0)
        sample_matrix = sample_results.loc[CLASS_NAMES, CLASS_NAMES].to_numpy()
        assert sample_matrix.sum() == np.sum(label != CLASS_NAMES.index("ground"))
        total_matrix += sample_matrix

    # Per-scan results add up to the results of the whole evaluation
    np.testing.assert_array_equal(
        total_matrix, results.loc[CLASS_NAMES, CLASS_NAMES].to_numpy()
    )


def test_get_sample_name():
    """The scan name is read from a string or a one-item list, and a batch of several
    scans is rejected instead of being saved under a wrong name."""
    from perceptionmetrics.models.torch_segmentation import get_sample_name

    assert get_sample_name("00-000042") == "00-000042"
    assert get_sample_name(["00-000042"]) == "00-000042"
    assert get_sample_name(("00-000042",)) == "00-000042"
    with pytest.raises(ValueError, match="single scan"):
        get_sample_name(["scan0", "scan1"])
