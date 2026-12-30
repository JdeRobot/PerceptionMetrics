"""Tests for the PyTorch image detection evaluation pipeline."""

import json
import pickle
from multiprocessing.reduction import ForkingPickler
from typing import Dict, List
from unittest.mock import MagicMock

import pandas as pd
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

if isinstance(torch, MagicMock):
    pytest.skip("real torch/torchvision required", allow_module_level=True)

from perceptionmetrics.datasets.yolo import YOLODataset
from perceptionmetrics.models import torch_detection


def test_collate_detection_batch_preserves_ragged_samples():
    """Collation must preserve image and target objects rather than stack them."""
    images = [torch.zeros(3, 16, 24), torch.ones(3, 24, 16)]
    targets = [
        {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64)},
        {"boxes": torch.ones(2, 4), "labels": torch.zeros(2, dtype=torch.int64)},
    ]
    batch = [("empty", images[0], targets[0]), ("objects", images[1], targets[1])]

    collated = torch_detection._collate_detection_batch(batch)

    assert isinstance(collated, tuple)
    assert all(isinstance(group, tuple) for group in collated)
    sample_ids, collated_images, collated_targets = collated
    assert sample_ids == ("empty", "objects")
    for i in range(2):
        assert collated_images[i] is images[i]
        assert collated_targets[i] is targets[i]


def test_collate_detection_batch_is_picklable():
    """The worker callable must round-trip through the multiprocessing pickler."""
    collate = torch_detection._collate_detection_batch
    assert pickle.loads(ForkingPickler.dumps(collate)) is collate


class _FixedDetector(torch.nn.Module):
    """Return one fixed detection per image without downloading model weights."""

    def forward(self, images: torch.Tensor):
        """Return torchvision-format detections for a batch of images."""
        predictions: List[Dict[str, torch.Tensor]] = []
        for _ in range(images.shape[0]):
            predictions.append(
                {
                    "boxes": torch.tensor([[4.0, 4.0, 12.0, 12.0]]),
                    "labels": torch.tensor([0]),
                    "scores": torch.tensor([0.9]),
                }
            )
        return predictions


def test_eval_with_spawn_worker_matches_single_process(tmp_path, monkeypatch):
    """Spawn workers must preserve samples and metrics, including a partial batch."""
    image_dir = tmp_path / "images" / "test"
    label_dir = tmp_path / "labels" / "test"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    annotations = [
        "",
        "0 0.25 0.25 0.25 0.25\n",
        "0 0.25 0.25 0.25 0.25\n0 0.75 0.75 0.25 0.25\n",
    ]
    for i, annotation in enumerate(annotations):
        Image.new("RGB", (32, 32)).save(image_dir / f"sample_{i}.jpg")
        (label_dir / f"sample_{i}.txt").write_text(annotation, encoding="utf-8")

    dataset_config = tmp_path / "dataset.yaml"
    dataset_config.write_text(
        "test: images/test\nnames:\n  0: object\n", encoding="utf-8"
    )
    dataset = YOLODataset(str(dataset_config), str(tmp_path))
    ontology_file = tmp_path / "ontology.json"
    ontology_file.write_text(json.dumps(dataset.ontology), encoding="utf-8")
    config_file = tmp_path / "model.json"
    config_file.write_text(
        json.dumps({"model_format": "torchvision", "batch_size": 2, "num_workers": 0}),
        encoding="utf-8",
    )
    model_file = tmp_path / "model.pt"
    torch.jit.script(_FixedDetector()).save(str(model_file))
    model = torch_detection.TorchImageDetectionModel(
        str(model_file),
        str(config_file),
        str(ontology_file),
        device=torch.device("cpu"),
    )

    # Force the Windows start method on every platform, including Linux CI.
    original_loader = torch_detection.DataLoader

    def spawn_loader(*args, **kwargs):
        if kwargs.get("num_workers", 0):
            kwargs["multiprocessing_context"] = "spawn"
            kwargs["timeout"] = 120
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(torch_detection, "DataLoader", spawn_loader)
    single_process = model.eval(dataset, split="test")
    model.model_cfg["num_workers"] = 1
    spawned = model.eval(dataset, split="test")

    for result in [single_process, spawned]:
        assert len(result["metrics_factory"].raw_data) == 3
        metrics = result["metrics_df"]["object"]
        assert metrics["TP"] == 2
        assert metrics["FP"] == 1
        assert metrics["FN"] == 1
    pd.testing.assert_frame_equal(spawned["metrics_df"], single_process["metrics_df"])
