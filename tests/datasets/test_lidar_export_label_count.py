import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from perceptionmetrics.datasets.segmentation import LiDARSegmentationDataset


def _make_sample_dataset(
    tmp_path: Path, ontology: Dict[str, dict]
) -> LiDARSegmentationDataset:
    """Create a minimal single-scan LiDAR dataset for export tests.

    :param tmp_path: Temporary directory provided by pytest.
    :type tmp_path: Path
    :param ontology: Ontology dictionary for the dataset.
    :type ontology: Dict[str, dict]
    :return: Configured LiDARSegmentationDataset with ``is_kitti_format=False``.
    :rtype: LiDARSegmentationDataset
    """
    pts_path = tmp_path / "scan.bin"
    lbl_path = tmp_path / "scan.label"

    points = np.array([[1.0, 2.0, 3.0, 0.5], [4.0, 5.0, 6.0, 0.2]], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.uint32)
    points.tofile(pts_path)
    labels.tofile(lbl_path)

    df = pd.DataFrame(
        {"points": ["scan.bin"], "label": ["scan.label"], "split": ["test"]},
        index=["s1"],
    )
    return LiDARSegmentationDataset(df, str(tmp_path), ontology, is_kitti_format=False)


def test_lidar_export_without_label_count_when_rewriting(tmp_path: Path):
    """Export succeeds with ``include_label_count=False`` when samples are rewritten.

    :param tmp_path: Temporary directory provided by pytest.
    :type tmp_path: Path
    """
    ontology = {
        "road": {"idx": 0, "rgb": (100, 100, 100)},
        "car": {"idx": 1, "rgb": (255, 0, 0)},
    }
    ds = _make_sample_dataset(tmp_path, ontology)
    outdir = tmp_path / "out"

    ds.export(str(outdir), include_label_count=False)

    assert (outdir / "dataset.parquet").is_file()
    assert (outdir / "test" / "points-s1.bin").is_file()
    assert (outdir / "test" / "label-s1.label").is_file()
    exported_ontology = json.loads((outdir / "ontology.json").read_text())
    assert all("label_count" not in v for v in exported_ontology.values())


def test_lidar_export_preserves_existing_label_count_when_rewriting(tmp_path: Path):
    """Export succeeds when ``label_count`` already exists and samples are rewritten.

    :param tmp_path: Temporary directory provided by pytest.
    :type tmp_path: Path
    """
    ontology = {
        "road": {"idx": 0, "rgb": (100, 100, 100), "label_count": 10},
        "car": {"idx": 1, "rgb": (255, 0, 0), "label_count": 5},
    }
    ds = _make_sample_dataset(tmp_path, ontology)
    outdir = tmp_path / "out"

    ds.export(str(outdir), include_label_count=True)

    exported_ontology = json.loads((outdir / "ontology.json").read_text())
    assert exported_ontology["road"]["label_count"] == 10
    assert exported_ontology["car"]["label_count"] == 5


def test_lidar_export_computes_label_count_when_missing(tmp_path: Path):
    """Export computes ``label_count`` when ``include_label_count=True`` and missing.

    :param tmp_path: Temporary directory provided by pytest.
    :type tmp_path: Path
    """
    ontology = {
        "road": {"idx": 0, "rgb": (100, 100, 100)},
        "car": {"idx": 1, "rgb": (255, 0, 0)},
    }
    ds = _make_sample_dataset(tmp_path, ontology)
    outdir = tmp_path / "out"

    ds.export(str(outdir), include_label_count=True)

    exported_ontology = json.loads((outdir / "ontology.json").read_text())
    assert exported_ontology["road"]["label_count"] == 1
    assert exported_ontology["car"]["label_count"] == 1
