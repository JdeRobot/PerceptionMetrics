"""Tests for how TorchLiDARSegmentationModel passes arguments to each model format.

The MMDetection3D test runs the real PerceptionMetrics inference function. Only the
external libraries and the network are replaced, so it runs on CPU.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

if isinstance(torch, MagicMock):
    pytest.skip("real torch required", allow_module_level=True)

from perceptionmetrics.models.torch_segmentation import TorchLiDARSegmentationModel

EXPECTED_CLASSES = [2, 1, 0, 2]
MMDET3D_MODULE = "perceptionmetrics.models.utils.mmdet3d"


class DummyMMDet3DModel(torch.nn.Module):
    """Network that always predicts EXPECTED_CLASSES."""

    def data_preprocessor(self, sample, training):
        """Return the sample unchanged."""
        return sample

    def forward(self, inputs, data_samples, mode):
        """Return logits with shape (num_classes, num_points) for a single scan."""
        logits = torch.eye(3)[EXPECTED_CLASSES].T.clone()
        labels = torch.tensor(EXPECTED_CLASSES)
        return [
            SimpleNamespace(
                pts_seg_logits=SimpleNamespace(pts_seg_logits=logits),
                gt_pts_seg=SimpleNamespace(pts_semantic_mask=labels),
                metainfo={"sample_id": "scan0"},
            )
        ]


def _build_wrapper(inference_fn, model=None, model_format="mmdet3d"):
    """Build a wrapper around an inference function, skipping file loading."""
    wrapper = TorchLiDARSegmentationModel.__new__(TorchLiDARSegmentationModel)
    wrapper.model = model
    wrapper.model_cfg = {}
    wrapper.model_format = model_format
    wrapper._inference = inference_fn
    return wrapper


@pytest.fixture
def mmdet3d_wrapper(monkeypatch):
    """Wrapper that runs the real MMDetection3D inference function on CPU."""
    for name in (
        "mmdet3d",
        "mmdet3d.datasets",
        "mmdet3d.datasets.transforms",
        "mmengine",
        "mmengine.registry",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock(name=name))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    sys.modules.pop(MMDET3D_MODULE, None)
    mmdet3d = importlib.import_module(MMDET3D_MODULE)

    wrapper = _build_wrapper(mmdet3d.inference, DummyMMDet3DModel())
    data_sample = SimpleNamespace(gt_pts_seg=SimpleNamespace(pts_semantic_mask=None))
    wrapper._get_sample = lambda *args, **kwargs: {
        "inputs": None,
        "data_samples": [data_sample],
    }
    yield wrapper

    sys.modules.pop(MMDET3D_MODULE, None)  # do not leak a module built from stubs


def test_measuring_time_keeps_predictions(mmdet3d_wrapper):
    """Measuring time must return the timing and leave predictions unchanged."""
    sample = mmdet3d_wrapper._get_sample()

    result, processing_time = mmdet3d_wrapper.inference(
        sample, mmdet3d_wrapper.model, {}, measure_processing_time=True
    )

    assert result[0].tolist() == EXPECTED_CLASSES
    assert set(processing_time) == {"voxelization", "inference"}


def test_predict_ignores_classes(mmdet3d_wrapper):
    """Classes in ignore_index must never be predicted."""
    assert mmdet3d_wrapper.predict("scan.bin").tolist() == EXPECTED_CLASSES
    assert 2 not in mmdet3d_wrapper.predict("scan.bin", ignore_index=[2])


def test_open3d_ml_rejects_ignore_index():
    """Open3D-ML must keep working, and reject ignore_index instead of dropping it."""

    def inference_fn(sample, model, model_cfg, measure_processing_time=False):
        return measure_processing_time

    wrapper = _build_wrapper(inference_fn, model_format="o3d_randlanet")

    assert wrapper.inference({}, None, {}) is False
    assert wrapper.inference({}, None, {}, measure_processing_time=True) is True
    with pytest.raises(ValueError, match="ignore_index"):
        wrapper.inference({}, None, {}, ignore_index=[2])
