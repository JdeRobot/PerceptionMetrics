import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


def _load_tf_segmentation(monkeypatch):
    if "tensorflow" not in sys.modules:
        tf_stub = MagicMock(name="tensorflow")
        dummy_shape = MagicMock()
        dummy_shape.as_list.return_value = [1, 32, 32, 3]
        dummy_tensor = MagicMock()
        dummy_tensor.shape = dummy_shape
        tf_stub.random.normal.return_value = dummy_tensor
        tf_stub.config.list_physical_devices.return_value = []
        monkeypatch.setitem(sys.modules, "tensorflow", tf_stub)

    return importlib.import_module("perceptionmetrics.models.tf_segmentation")


@pytest.mark.parametrize("container_type", [list, tuple])
def test_get_computational_cost_counts_variables(monkeypatch, container_type):
    tf_seg = _load_tf_segmentation(monkeypatch)

    model = tf_seg.TensorflowImageSegmentationModel.__new__(
        tf_seg.TensorflowImageSegmentationModel
    )
    model.model_fname = None
    model.model_cfg = {"image_size": (32, 32)}
    model.inference = lambda x: x
    vars_list = [SimpleNamespace(shape=(2, 3)), SimpleNamespace(shape=(2,))]
    model.model = SimpleNamespace(variables=container_type(vars_list))

    df = model.get_computational_cost(image_size=(32, 32), runs=1, warm_up_runs=0)

    assert df["n_params"].iloc[0] == 8
    assert np.isfinite(df["inference_time_s"].iloc[0])
