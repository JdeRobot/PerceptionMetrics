"""Tests for TorchLiDARSegmentationModel with the SphereFormer and LSK3DNet wrappers.

Both wrappers depend on libraries that need a dedicated environment (spconv,
SphereFormer and LSK3DNet sources). These tests replace those libraries and the
networks with small stand-ins, so they check the PerceptionMetrics code around
the models: moving each sample to the device, evaluating it, and reporting the
computational cost. They run on CPU.
"""

import importlib
import json
import sys
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

if isinstance(torch, MagicMock):
    pytest.skip("real torch/torchvision required", allow_module_level=True)

N_POINTS = 200
CLASS_NAMES = ["ground", "vegetation", "person", "vehicle"]

# Libraries the wrappers import that only exist in their dedicated environments
EXTERNAL_MODULES = [
    "spconv",
    "spconv.pytorch",
    "util",
    "util.data_util",
    "c_gen_normal_map",
    "utils",
    "utils.depth_map_utils",
]
WRAPPER_MODULES = [
    "perceptionmetrics.models.utils.sphereformer",
    "perceptionmetrics.models.utils.lsk3dnet",
]

MODEL_CFGS = {
    "sphereformer": {
        "model_format": "sphereformer",
        "n_feats": 4,
        "pc_range": [[-51.2, -51.2, -4.0], [51.2, 51.2, 2.4]],
        "voxel_size": [0.1, 0.1, 0.1],
        "voxel_max": None,
        "xyz_norm": False,
    },
    "lsk3dnet": {
        "model_format": "lsk3dnet",
        "n_feats": 4,
        "min_volume_space": [-60, -60, -10],
        "max_volume_space": [60, 60, 10],
    },
}


def _data_prepare(xyz, feats, labels, *args):
    """Stand-in for SphereFormer's voxelization: one voxel per point.

    :param xyz: Point coordinates
    :type xyz: np.ndarray
    :param feats: Point features
    :type feats: np.ndarray
    :param labels: Point labels, or None if the scan has no labels
    :type labels: Optional[np.ndarray]
    :return: coords, xyz, feats, labels and indices to recover all points
    :rtype: tuple
    """
    n = len(xyz)
    coords = torch.arange(n * 3).reshape(n, 3).long()
    labels = None if labels is None else torch.from_numpy(labels).long()
    return (
        coords,
        torch.from_numpy(xyz),
        torch.from_numpy(feats),
        labels,
        torch.arange(n),
    )


class DummySphereFormer(torch.nn.Module):
    """Network that returns random logits for every voxel."""

    def __init__(self):
        """Create a single parameter so the model has a device and a size."""
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, sinput, xyz, batch):
        """Return random logits.

        :param sinput: Sparse input tensor (unused)
        :type sinput: spconv.SparseConvTensor
        :param xyz: Voxel coordinates
        :type xyz: torch.Tensor
        :param batch: Batch index of each voxel (unused)
        :type batch: torch.Tensor
        :return: Logits with shape (num_voxels, num_classes)
        :rtype: torch.Tensor
        """
        return torch.rand(len(xyz), len(CLASS_NAMES))


class DummyLSK3DNet(torch.nn.Module):
    """Network that returns random logits for every point, as LSK3DNet does."""

    def __init__(self):
        """Create a single parameter so the model has a device and a size."""
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def forward(self, data_dict):
        """Add random logits to the batch dictionary.

        :param data_dict: Batch built by the LSK3DNet collate function
        :type data_dict: dict
        :return: Same dictionary with a "logits" entry
        :rtype: dict
        """
        data_dict["logits"] = torch.rand(len(data_dict["points"]), len(CLASS_NAMES))
        return data_dict


NETWORKS = {"sphereformer": DummySphereFormer, "lsk3dnet": DummyLSK3DNet}


@pytest.fixture
def lidar_env(monkeypatch, tmp_path):
    """Stub external libraries, force CPU and write a small two-scan dataset.

    :param monkeypatch: pytest monkeypatch fixture
    :type monkeypatch: pytest.MonkeyPatch
    :param tmp_path: pytest temporary directory
    :type tmp_path: pathlib.Path
    :return: Directory with point clouds, labels, ontology and configs
    :rtype: pathlib.Path
    """
    for name in EXTERNAL_MODULES:
        monkeypatch.setitem(sys.modules, name, MagicMock(name=name))
    sys.modules["util.data_util"].data_prepare = _data_prepare
    sys.modules["utils"].depth_map_utils = sys.modules["utils.depth_map_utils"]
    sys.modules["utils.depth_map_utils"].fill_in_fast = lambda depth, **kwargs: depth
    sys.modules["c_gen_normal_map"].gen_normal_map = (
        lambda proj_range, proj_vertex, h, w: np.zeros((h, w, 3), np.float32)
    )
    for name in WRAPPER_MODULES:  # import the wrappers again, using the stubs
        monkeypatch.delitem(sys.modules, name, raising=False)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    rng = np.random.default_rng(0)
    for i in range(2):
        xyz = rng.uniform(-40, 40, (N_POINTS, 3)) * [1, 1, 0.05]
        intensity = rng.random((N_POINTS, 1))
        points = np.hstack([xyz, intensity]).astype(np.float32)
        points.tofile(tmp_path / f"points{i}.bin")
        labels = rng.integers(0, len(CLASS_NAMES), N_POINTS).astype(np.uint32)
        labels.tofile(tmp_path / f"label{i}.label")

    ontology = {
        name: {"idx": i, "rgb": [i, i, i]} for i, name in enumerate(CLASS_NAMES)
    }
    (tmp_path / "ontology.json").write_text(json.dumps(ontology))
    for model_format, cfg in MODEL_CFGS.items():
        (tmp_path / f"{model_format}.json").write_text(json.dumps(cfg))

    yield tmp_path

    for name in WRAPPER_MODULES:  # do not leak modules built from stubs
        sys.modules.pop(name, None)


def _build_dataset(dataset_dir):
    """Build a LiDAR dataset with the two scans written by lidar_env.

    :param dataset_dir: Directory written by the lidar_env fixture
    :type dataset_dir: pathlib.Path
    :return: LiDAR segmentation dataset
    :rtype: LiDARSegmentationDataset
    """
    from perceptionmetrics.datasets.segmentation import LiDARSegmentationDataset

    dataset = pd.DataFrame(
        {
            "points": ["points0.bin", "points1.bin"],
            "label": ["label0.label", "label1.label"],
            "split": ["test", "test"],
        },
        index=["scan0", "scan1"],
    )
    ontology = json.loads((dataset_dir / "ontology.json").read_text())
    return LiDARSegmentationDataset(dataset, str(dataset_dir), ontology)


def _build_model(dataset_dir, model_format):
    """Build a TorchLiDARSegmentationModel around the dummy network.

    :param dataset_dir: Directory written by the lidar_env fixture
    :type dataset_dir: pathlib.Path
    :param model_format: Either "sphereformer" or "lsk3dnet"
    :type model_format: str
    :return: LiDAR segmentation model
    :rtype: TorchLiDARSegmentationModel
    """
    torch_segmentation = importlib.import_module(
        "perceptionmetrics.models.torch_segmentation"
    )
    return torch_segmentation.TorchLiDARSegmentationModel(
        NETWORKS[model_format](),
        str(dataset_dir / f"{model_format}.json"),
        str(dataset_dir / "ontology.json"),
    )


@pytest.mark.parametrize("model_format", ["sphereformer", "lsk3dnet"])
def test_eval_scores_every_point(lidar_env, model_format):
    """Evaluation must run and count every labelled point of both scans.

    Samples of these two wrappers hold file names, counters and missing labels next
    to the tensors, so moving them to the device must leave those values untouched.

    :param lidar_env: Directory written by the lidar_env fixture
    :type lidar_env: pathlib.Path
    :param model_format: LiDAR model format under test
    :type model_format: str
    """
    model = _build_model(lidar_env, model_format)

    results = model.eval(_build_dataset(lidar_env), split="test")

    confusion_matrix = results.loc[CLASS_NAMES, CLASS_NAMES].to_numpy()
    assert confusion_matrix.sum() == 2 * N_POINTS


@pytest.mark.parametrize("model_format", ["sphereformer", "lsk3dnet"])
def test_get_computational_cost(lidar_env, model_format):
    """Computational cost must be reported for a dummy point cloud.

    :param lidar_env: Directory written by the lidar_env fixture
    :type lidar_env: pathlib.Path
    :param model_format: LiDAR model format under test
    :type model_format: str
    """
    model = _build_model(lidar_env, model_format)

    cost = model.get_computational_cost(num_points=500, runs=2, warm_up_runs=1)

    assert cost["input_shape"].tolist() == ["500x3"]
    assert cost["n_params"].tolist() == [1]
    assert cost["inference_time_s"].iloc[0] >= 0
