from pathlib import Path
from typing import Any, List, Optional
from unittest.mock import MagicMock, patch

from click.testing import CliRunner
import pandas as pd
import pytest

from perceptionmetrics import cli
from perceptionmetrics.cli.eval_model import eval_model
from perceptionmetrics.cli.eval_preds import eval_preds

_FAKE_DATASET_DIR = "/fake/SemanticKITTI"
_FAKE_ONTOLOGY = "/fake/SemanticKITTI/semantic-kitti.yaml"


def _call_get_dataset(
    dataset_dir: Optional[str] = _FAKE_DATASET_DIR,
    ontology: Optional[str] = _FAKE_ONTOLOGY,
    split: Optional[List[str]] = None,
) -> Any:
    """Call cli.get_dataset with defaults for SemanticKITTI LiDAR segmentation.

    :param dataset_dir: Dataset directory path
    :type dataset_dir: Optional[str]
    :param ontology: SemanticKITTI YAML config path
    :type ontology: Optional[str]
    :param split: List of splits to load
    :type split: Optional[List[str]]
    :return: Initialized dataset object
    :rtype: Any
    """
    return cli.get_dataset(
        task="segmentation",
        input_type="lidar",
        dataset_format="semantickitti",
        dataset_fname=None,
        dataset_dir=dataset_dir,
        split_dir=None,
        train_dataset_dir=None,
        val_dataset_dir=None,
        test_dataset_dir=None,
        images_dir=None,
        labels_dir=None,
        data_suffix=None,
        label_suffix=None,
        ontology=ontology,
        split=["val"] if split is None else split,
    )


def test_get_dataset_semantickitti() -> None:
    """Verify cli.get_dataset forwards expected arguments for SemanticKITTI."""
    mock_dataset_cls = MagicMock()
    mock_instance = mock_dataset_cls.return_value

    with patch.dict(
        "perceptionmetrics.datasets.REGISTRY",
        {"semantickitti_lidar_segmentation": mock_dataset_cls},
    ):
        dataset = _call_get_dataset(split=["val", "test"])

    assert dataset is mock_instance
    mock_dataset_cls.assert_called_once_with(
        dataset_dir=_FAKE_DATASET_DIR,
        config_fname=_FAKE_ONTOLOGY,
        split=["val", "test"],
    )


def test_get_dataset_semantickitti_missing_dataset_dir() -> None:
    """Verify a missing dataset_dir raises a clear ValueError."""
    with pytest.raises(
        ValueError, match="--dataset_dir is required for 'semantickitti' format"
    ):
        _call_get_dataset(dataset_dir=None)


def test_get_dataset_semantickitti_missing_ontology() -> None:
    """Verify a missing ontology raises a clear ValueError."""
    with pytest.raises(
        ValueError, match="--dataset_ontology is required for 'semantickitti' format"
    ):
        _call_get_dataset(ontology=None)


def test_eval_model_cli_accepts_semantickitti(tmp_path: Path) -> None:
    """Verify eval_model CLI accepts semantickitti and passes expected args."""
    dataset_dir = tmp_path / "SemanticKITTI"
    dataset_dir.mkdir()
    ontology_file = tmp_path / "semantic-kitti.yaml"
    ontology_file.write_text("")
    model_file = tmp_path / "model.pt"
    model_file.write_text("")
    model_ontology = tmp_path / "model_ontology.json"
    model_ontology.write_text("{}")
    model_cfg = tmp_path / "model_cfg.json"
    model_cfg.write_text("{}")
    out_csv = tmp_path / "results.csv"

    mock_model = MagicMock()
    mock_model.eval.return_value = pd.DataFrame({"iou": [0.5]})
    mock_dataset_cls = MagicMock()

    runner = CliRunner()
    with patch("perceptionmetrics.cli.get_model", return_value=mock_model):
        with patch.dict(
            "perceptionmetrics.datasets.REGISTRY",
            {"semantickitti_lidar_segmentation": mock_dataset_cls},
        ):
            result = runner.invoke(
                eval_model,
                [
                    "segmentation",
                    "lidar",
                    "--model",
                    str(model_file),
                    "--model_ontology",
                    str(model_ontology),
                    "--model_cfg",
                    str(model_cfg),
                    "--dataset_format",
                    "semantickitti",
                    "--dataset_dir",
                    str(dataset_dir),
                    "--dataset_ontology",
                    str(ontology_file),
                    "--split",
                    "val",
                    "--out_fname",
                    str(out_csv),
                ],
            )

    assert result.exit_code == 0, result.output
    mock_dataset_cls.assert_called_once_with(
        dataset_dir=str(dataset_dir),
        config_fname=str(ontology_file),
        split=["val"],
    )


def test_eval_preds_cli_accepts_semantickitti(tmp_path: Path) -> None:
    """Verify eval_preds CLI accepts semantickitti and passes expected args."""
    dataset_dir = tmp_path / "SemanticKITTI"
    dataset_dir.mkdir()
    preds_dir = tmp_path / "preds"
    preds_dir.mkdir()
    ontology_file = tmp_path / "semantic-kitti.yaml"
    ontology_file.write_text("")
    out_csv = tmp_path / "results.csv"

    mock_dataset = MagicMock()
    mock_dataset.eval_preds.return_value = pd.DataFrame({"iou": [0.5]})
    mock_dataset_cls = MagicMock(return_value=mock_dataset)

    runner = CliRunner()
    with patch.dict(
        "perceptionmetrics.datasets.REGISTRY",
        {"semantickitti_lidar_segmentation": mock_dataset_cls},
    ):
        result = runner.invoke(
            eval_preds,
            [
                "segmentation",
                "lidar",
                "--predictions_dir",
                str(preds_dir),
                "--dataset_format",
                "semantickitti",
                "--dataset_dir",
                str(dataset_dir),
                "--dataset_ontology",
                str(ontology_file),
                "--split",
                "val",
                "--out_fname",
                str(out_csv),
            ],
        )

    assert result.exit_code == 0, result.output
    mock_dataset_cls.assert_called_once_with(
        dataset_dir=str(dataset_dir),
        config_fname=str(ontology_file),
        split=["val"],
    )
