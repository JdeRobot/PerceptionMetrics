import json

import numpy as np
import pandas as pd

from perceptionmetrics.datasets.detection import ImageDetectionDataset
from perceptionmetrics.utils import conversion as uc


class StubDetectionDataset(ImageDetectionDataset):
    """Minimal concrete detection dataset for testing eval_preds ontology filtering."""

    def __init__(self, dataset: pd.DataFrame, ontology: dict, annotations: dict):
        self.dataset = dataset
        self.ontology = ontology
        self.dataset_dir = None
        self._annotations = annotations

    def read_annotation(self, fname: str):
        return self._annotations[fname]

    def export(self, outdir: str, **kwargs):
        raise NotImplementedError


def _make_dataset_and_preds(tmp_path, preds):
    df = pd.DataFrame({"annotation": ["sample1"], "split": ["val"]}, index=["sample1"])
    pred_file = tmp_path / "sample1.json"
    pred_file.write_text(json.dumps(preds), encoding="utf-8")
    return df


def test_eval_preds_dataset_to_model_drops_unmapped_gt(tmp_path):
    gt_ontology = {"person": {"idx": 0}, "car": {"idx": 1}, "dog": {"idx": 2}}
    model_ontology = {"person": {"idx": 0}, "car": {"idx": 1}}
    translation = {"person": "person", "car": "car"}

    df = _make_dataset_and_preds(
        tmp_path,
        [{"bbox": [0.0, 0.0, 10.0, 10.0], "label": 0, "score": 0.9}],
    )
    annotations = {
        "sample1": (
            [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]],
            [0, 2],  # person, dog (unmapped)
        )
    }
    ds = StubDetectionDataset(df, gt_ontology, annotations)

    metrics = ds.eval_preds(
        str(tmp_path),
        split="val",
        pred_ontology=model_ontology,
        ontology_translation=translation,
        translation_direction="dataset_to_model",
    )

    assert np.isclose(metrics.loc["AP", "person"], 1.0)
    assert np.isclose(metrics.loc["Recall", "person"], 1.0)


def test_eval_preds_model_to_dataset_drops_unmapped_preds(tmp_path):
    gt_ontology = {"person": {"idx": 0}, "car": {"idx": 1}}
    model_ontology = {"person": {"idx": 0}, "car": {"idx": 1}, "kite": {"idx": 2}}
    translation = {"person": "person", "car": "car"}

    df = _make_dataset_and_preds(
        tmp_path,
        [
            {"bbox": [0.0, 0.0, 10.0, 10.0], "label": 0, "score": 0.9},
            {"bbox": [50.0, 50.0, 60.0, 60.0], "label": 2, "score": 0.8},  # kite (unmapped)
        ],
    )
    annotations = {"sample1": ([[0.0, 0.0, 10.0, 10.0]], [0])}
    ds = StubDetectionDataset(df, gt_ontology, annotations)

    metrics = ds.eval_preds(
        str(tmp_path),
        split="val",
        pred_ontology=model_ontology,
        ontology_translation=translation,
        translation_direction="model_to_dataset",
    )

    assert np.isclose(metrics.loc["AP", "person"], 1.0)
    assert np.isclose(metrics.loc["Recall", "person"], 1.0)


def test_get_mapped_ontology_indices_respects_classes_to_remove():
    ontology = {"person": {"idx": 0}, "car": {"idx": 1}, "dog": {"idx": 2}}
    translation = {"person": "person", "car": "car"}

    assert uc.get_mapped_ontology_indices(ontology, translation, ["car"]) == [0]
