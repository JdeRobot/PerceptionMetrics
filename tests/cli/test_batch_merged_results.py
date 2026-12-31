import json

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner

from perceptionmetrics.cli.batch import batch


def _build_dataset(root, name, classes, label, pred):
    """Build a one-image Gaia dataset and store its prediction.

    :param root: Directory where the dataset and the prediction are stored
    :type root: pathlib.Path
    :param name: Dataset name, also used as the sample name
    :type name: str
    :param classes: Class names sorted by class index
    :type classes: List[str]
    :param label: Ground truth class indices
    :type label: List[int]
    :param pred: Predicted class indices
    :type pred: List[int]
    :return: Dataset entry for the batch configuration file
    :rtype: dict
    """
    label_fname = f"test/label-{name}.png"
    for parent, data in ((root / name, label), (root / "preds", pred)):
        (parent / "test").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(parent / label_fname), np.array([data], dtype=np.uint8))

    ontology = {c: {"idx": i, "rgb": [i, i, i]} for i, c in enumerate(classes)}
    (root / name / "ontology.json").write_text(json.dumps(ontology))

    samples = pd.DataFrame(
        {"image": [f"test/{name}.png"], "label": [label_fname], "split": ["test"]},
        index=[name],
    )
    samples.to_parquet(root / name / "dataset.parquet")

    return {
        "id": name,
        "format": "gaia",
        "fname": str(root / name / "dataset.parquet"),
        "split": "test",
    }


def _run_batch(root, datasets):
    """Run pm_batch eval_preds and load the merged results.

    :param root: Directory that contains the predictions
    :type root: pathlib.Path
    :param datasets: Dataset entries for the batch configuration file
    :type datasets: List[dict]
    :return: Merged results, indexed by metric and job ID
    :rtype: pd.DataFrame
    """
    jobs_cfg = {
        "id": "batch",
        "task": "segmentation",
        "input_type": "image",
        "predictions": {"id": "model", "path": str(root / "preds")},
        "dataset": datasets,
        "outdir": str(root / "out"),
    }
    (root / "jobs.yaml").write_text(yaml.safe_dump(jobs_cfg))

    result = CliRunner().invoke(batch, ["eval_preds", str(root / "jobs.yaml")])
    assert result.exit_code == 0, result.output

    return pd.read_csv(root / "out" / "results-batch.csv", index_col=[0, 1])


def test_batch_merges_results_by_class_name(tmp_path):
    """Scores stay under their own class when datasets list classes differently.

    :param tmp_path: Temporary directory provided by pytest
    :type tmp_path: pathlib.Path
    """
    # In both datasets "road" is always right and "car" is always wrong
    first = _build_dataset(
        tmp_path, "first", ["road", "car", "sky"], [0, 0, 1, 2], [0, 0, 2, 2]
    )
    second = _build_dataset(
        tmp_path, "second", ["car", "road", "sky"], [1, 1, 0, 2], [1, 1, 2, 2]
    )

    iou = _run_batch(tmp_path, [first, second]).loc["iou"]

    assert iou["road"].to_dict() == {
        "model-preds-first": 1.0,
        "model-preds-second": 1.0,
    }
    assert iou["car"].to_dict() == {
        "model-preds-first": 0.0,
        "model-preds-second": 0.0,
    }


def test_batch_keeps_classes_missing_from_the_first_job(tmp_path):
    """A class that only exists in a later dataset gets its own column.

    :param tmp_path: Temporary directory provided by pytest
    :type tmp_path: pathlib.Path
    """
    first = _build_dataset(tmp_path, "first", ["road", "car"], [0, 1], [0, 1])
    second = _build_dataset(
        tmp_path, "second", ["road", "tree", "car"], [0, 1, 2], [0, 1, 0]
    )

    iou = _run_batch(tmp_path, [first, second]).loc["iou"]

    assert np.isnan(iou.loc["model-preds-first", "tree"])
    assert iou.loc["model-preds-second", "tree"] == pytest.approx(1.0)
    assert iou.loc["model-preds-second", "car"] == pytest.approx(0.0)
