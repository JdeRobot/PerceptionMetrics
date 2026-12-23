from unittest.mock import MagicMock

import pandas as pd
import pytest

# skip these tests when unavailable
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

if isinstance(torch, MagicMock):
    pytest.skip("real torch/torchvision required", allow_module_level=True)

from perceptionmetrics.datasets.segmentation import (
    ImageSegmentationDataset,
    LiDARSegmentationDataset,
)
from perceptionmetrics.models.torch_segmentation import (
    ImageSegmentationTorchDataset,
    LiDARSegmentationTorchDataset,
)

ONTOLOGY = {"road": {"idx": 0, "rgb": [0, 0, 0]}}


class DummyLiDARDataset(LiDARSegmentationDataset):
    """Minimal LiDAR dataset, because the base class is abstract"""

    def read_label(self, fname):
        return None


def make_df(data_col):
    """Build a table with one "val" and one "test" sample"""
    return pd.DataFrame(
        {data_col: ["a", "b"], "label": ["a_l", "b_l"], "split": ["val", "test"]},
        index=["a", "b"],
    )


def test_image_loader_keeps_all_splits(tmp_path):
    """Loading one split must not change the dataset passed by the user"""
    dataset = ImageSegmentationDataset(make_df("image"), str(tmp_path), ONTOLOGY)

    loader = ImageSegmentationTorchDataset(dataset, None, None, splits=["val"])

    assert len(loader) == 1
    pd.testing.assert_frame_equal(dataset.dataset, make_df("image"))


def test_lidar_loader_keeps_all_splits(tmp_path):
    """Loading one split must not change the dataset passed by the user"""
    dataset = DummyLiDARDataset(make_df("points"), str(tmp_path), ONTOLOGY)

    loader = LiDARSegmentationTorchDataset(dataset, {}, None, splits=["val"])

    assert len(loader) == 1
    pd.testing.assert_frame_equal(dataset.dataset, make_df("points"))
