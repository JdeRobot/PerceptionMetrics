import importlib
import sys
import types
from unittest.mock import MagicMock

import pytest


def _import_cli_module(monkeypatch):
    """Import perceptionmetrics.cli with lightweight stubs so no heavy ML deps are required."""
    datasets_mod = types.ModuleType("perceptionmetrics.datasets")
    datasets_mod.REGISTRY = {}
    models_mod = types.ModuleType("perceptionmetrics.models")
    models_mod.REGISTRY = {}
    coco_mod = types.ModuleType("perceptionmetrics.datasets.coco")
    coco_mod.find_img_dir_and_ann_file = MagicMock()

    eval_model_mod = types.ModuleType("perceptionmetrics.cli.eval_model")
    eval_model_mod.eval_model = MagicMock()
    eval_preds_mod = types.ModuleType("perceptionmetrics.cli.eval_preds")
    eval_preds_mod.eval_preds = MagicMock()
    comp_cost_mod = types.ModuleType("perceptionmetrics.cli.computational_cost")
    comp_cost_mod.computational_cost = MagicMock()

    for name, mod in {
        "perceptionmetrics.datasets": datasets_mod,
        "perceptionmetrics.models": models_mod,
        "perceptionmetrics.datasets.coco": coco_mod,
        "perceptionmetrics.cli.eval_model": eval_model_mod,
        "perceptionmetrics.cli.eval_preds": eval_preds_mod,
        "perceptionmetrics.cli.computational_cost": comp_cost_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    sys.modules.pop("perceptionmetrics.cli", None)
    return importlib.import_module("perceptionmetrics.cli")


def test_gaia_missing_dataset_fname_mentions_dataset_fname(monkeypatch):
    cli = _import_cli_module(monkeypatch)
    with pytest.raises(ValueError, match=r"--dataset_fname is required for 'gaia' format"):
        cli.get_dataset(
            task="segmentation",
            input_type="image",
            dataset_format="gaia",
            dataset_fname=None,
            dataset_dir=None,
            split_dir=None,
            train_dataset_dir=None,
            val_dataset_dir=None,
            test_dataset_dir=None,
            images_dir=None,
            labels_dir=None,
            data_suffix=None,
            label_suffix=None,
            ontology=None,
            split="val",
        )


def test_yolo_missing_dataset_fname_mentions_dataset_fname(monkeypatch):
    cli = _import_cli_module(monkeypatch)
    with pytest.raises(ValueError, match=r"--dataset_fname is required for 'yolo' format"):
        cli.get_dataset(
            task="detection",
            input_type="image",
            dataset_format="yolo",
            dataset_fname=None,
            dataset_dir=None,
            split_dir=None,
            train_dataset_dir=None,
            val_dataset_dir=None,
            test_dataset_dir=None,
            images_dir=None,
            labels_dir=None,
            data_suffix=None,
            label_suffix=None,
            ontology=None,
            split="val",
        )


def test_get_model_dispatches_and_rejects_unknown_format(monkeypatch):
    cli = _import_cli_module(monkeypatch)
    fake_cls = MagicMock(return_value="model_instance")
    cli.models.REGISTRY["torch_image_segmentation"] = fake_cls

    result = cli.get_model("segmentation", "image", "torch", "m.pt", "ont.json", "cfg.json")
    assert result == "model_instance"
    fake_cls.assert_called_once_with("m.pt", "cfg.json", "ont.json")

    with pytest.raises(ValueError, match="Model format not supported: unknown"):
        cli.get_model("segmentation", "image", "unknown", "m.pt", "ont.json", "cfg.json")
