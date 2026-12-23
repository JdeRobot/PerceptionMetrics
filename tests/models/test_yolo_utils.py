"""Unit tests for YOLO detection post-processing utilities."""

import sys
import types
from unittest.mock import MagicMock

import numpy as np


class _FakeTensor:
    """Minimal NumPy-backed tensor subset needed by postprocess_detection."""

    def __init__(self, data):
        self._arr = np.asarray(data, dtype=np.float32)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def T(self):
        return _FakeTensor(self._arr.T)

    def __getitem__(self, idx):
        if isinstance(idx, _FakeTensor):
            idx = idx._arr.astype(int)
        elif isinstance(idx, tuple):
            idx = tuple(
                i._arr.astype(int) if isinstance(i, _FakeTensor) else i for i in idx
            )
        return _FakeTensor(self._arr[idx])

    def __gt__(self, other):
        return self._arr > other

    def __add__(self, other):
        other_arr = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr + other_arr)

    def __sub__(self, other):
        other_arr = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr - other_arr)

    def __mul__(self, other):
        other_arr = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr * other_arr)

    def __truediv__(self, other):
        other_arr = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr / other_arr)

    def unbind(self, dim):
        return tuple(
            _FakeTensor(np.take(self._arr, i, axis=dim))
            for i in range(self._arr.shape[dim])
        )

    def argsort(self, descending=False):
        order = np.argsort(self._arr)
        if descending:
            order = order[::-1]
        return _FakeTensor(order)

    def tolist(self):
        return self._arr.tolist()


def _load_yolo_module():
    """Import perceptionmetrics.models.utils.yolo cleanly even when torch is stubbed."""
    if "torchvision.ops" not in sys.modules:
        ops_stub = types.ModuleType("torchvision.ops")
        ops_stub.nms = MagicMock()
        sys.modules["torchvision.ops"] = ops_stub

    from perceptionmetrics.models.utils import yolo as yolo_utils

    return yolo_utils


def _make_torch_namespace():
    ns = types.SimpleNamespace()
    ns.where = lambda cond: tuple(_FakeTensor(i) for i in np.where(cond))
    ns.stack = lambda tensors, dim=1: _FakeTensor(
        np.stack([t._arr for t in tensors], axis=dim)
    )
    return ns


def test_yolov26_postprocess_respects_max_detections(monkeypatch):
    """YOLO26 end-to-end output must be capped to the top-scoring max_detections."""
    yolo_utils = _load_yolo_module()
    monkeypatch.setattr(yolo_utils, "torch", _make_torch_namespace())

    # Unsorted scores to verify descending selection rather than naive head slicing.
    output = _FakeTensor(
        [
            [0, 0, 10, 10, 0.75, 2],
            [20, 20, 30, 30, 0.95, 0],
            [40, 40, 50, 50, 0.85, 1],
        ]
    )

    result = yolo_utils.postprocess_detection(
        output, confidence_threshold=0.25, max_detections=2
    )

    assert len(result["boxes"].tolist()) == 2
    assert np.allclose(result["scores"].tolist(), [0.95, 0.85])
    assert result["labels"].tolist() == [0.0, 1.0]
    assert result["boxes"].tolist() == [
        [20.0, 20.0, 30.0, 30.0],
        [40.0, 40.0, 50.0, 50.0],
    ]


def test_yolov26_postprocess_unlimited_when_max_detections_disabled(monkeypatch):
    """max_detections=-1 or 0 keeps all detections above confidence_threshold."""
    yolo_utils = _load_yolo_module()
    monkeypatch.setattr(yolo_utils, "torch", _make_torch_namespace())

    output = _FakeTensor(
        [
            [0, 0, 10, 10, 0.95, 0],
            [20, 20, 30, 30, 0.85, 1],
            [40, 40, 50, 50, 0.10, 2],  # below threshold
        ]
    )

    result = yolo_utils.postprocess_detection(
        output, confidence_threshold=0.25, max_detections=-1
    )

    assert len(result["boxes"].tolist()) == 2
    assert result["labels"].tolist() == [0.0, 1.0]


def test_yolov26_postprocess_max_detections_larger_than_count(monkeypatch):
    """max_detections larger than kept detections returns all kept detections."""
    yolo_utils = _load_yolo_module()
    monkeypatch.setattr(yolo_utils, "torch", _make_torch_namespace())

    output = _FakeTensor(
        [
            [0, 0, 10, 10, 0.95, 0],
            [20, 20, 30, 30, 0.85, 1],
        ]
    )

    result = yolo_utils.postprocess_detection(
        output, confidence_threshold=0.25, max_detections=10
    )

    assert len(result["boxes"].tolist()) == 2


def test_standard_yolo_postprocess_respects_max_detections(monkeypatch):
    """Standard YOLO [num_classes + 4, num_anchors] output still applies max_detections after NMS."""
    yolo_utils = _load_yolo_module()
    monkeypatch.setattr(yolo_utils, "torch", _make_torch_namespace())
    monkeypatch.setattr(
        yolo_utils, "nms", lambda boxes, scores, thr: _FakeTensor([0, 1, 2])
    )

    # 3 anchors, 1 class (shape 5 x 3): [cx, cy, w, h, cls0]
    output = _FakeTensor(
        [
            [10, 50, 90],
            [10, 50, 90],
            [10, 10, 10],
            [10, 10, 10],
            [0.60, 0.90, 0.75],
        ]
    )

    result = yolo_utils.postprocess_detection(
        output, confidence_threshold=0.25, max_detections=1
    )

    assert len(result["boxes"].tolist()) == 1
    assert np.allclose(result["scores"].tolist(), [0.90])
    assert result["boxes"].tolist() == [[45.0, 45.0, 55.0, 55.0]]


def test_standard_yolo_postprocess_runs_nms_before_max_detections(monkeypatch):
    """NMS must see all threshold-passing boxes before max_detections caps the result."""
    yolo_utils = _load_yolo_module()
    monkeypatch.setattr(yolo_utils, "torch", _make_torch_namespace())

    seen_counts = []

    def _nms_drop_third(boxes, scores, thr):
        seen_counts.append(len(boxes.tolist()))
        return _FakeTensor([1, 0])

    monkeypatch.setattr(yolo_utils, "nms", _nms_drop_third)

    # 3 anchors, 1 class (shape 5 x 3): [cx, cy, w, h, cls0]
    output = _FakeTensor(
        [
            [10, 50, 90],
            [10, 50, 90],
            [10, 10, 10],
            [10, 10, 10],
            [0.60, 0.90, 0.75],
        ]
    )

    result = yolo_utils.postprocess_detection(
        output, confidence_threshold=0.25, max_detections=2
    )

    assert seen_counts == [3]
    assert np.allclose(result["scores"].tolist(), [0.90, 0.60])
    assert result["boxes"].tolist() == [
        [45.0, 45.0, 55.0, 55.0],
        [5.0, 5.0, 15.0, 15.0],
    ]
