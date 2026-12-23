import json

import pandas as pd
import pytest

from perceptionmetrics.datasets.detection import ImageDetectionDataset

DATASET_ONTOLOGY = {"person": {"idx": 0}, "car": {"idx": 1}, "dog": {"idx": 2}}
MODEL_ONTOLOGY = {"person": {"idx": 0}, "car": {"idx": 1}, "kite": {"idx": 2}}
TRANSLATION = {"person": "person", "car": "car"}

PERSON_BOX = [0, 0, 10, 10]
OTHER_BOX = [50, 50, 60, 60]


class JsonDetectionDataset(ImageDetectionDataset):
    """Reads annotations stored as {"boxes": [...], "labels": [...]}."""

    def read_annotation(self, fname):
        with open(fname) as f:
            ann = json.load(f)
        return ann["boxes"], ann["labels"]


@pytest.fixture
def make_dataset(tmp_path):
    def _make(gt_boxes, gt_labels, preds):
        (tmp_path / "sample.json").write_text(
            json.dumps({"boxes": gt_boxes, "labels": gt_labels})
        )
        preds_dir = tmp_path / "preds"
        preds_dir.mkdir()
        (preds_dir / "sample.json").write_text(json.dumps(preds))

        df = pd.DataFrame(
            {"image": [None], "annotation": ["sample.json"], "split": ["test"]},
            index=["sample"],
        )
        return JsonDetectionDataset(df, str(tmp_path), DATASET_ONTOLOGY), str(preds_dir)

    return _make


# A GT box of a dataset class the model doesn't have must not count as class 0
def test_eval_preds_dataset_to_model_skips_unmapped_gt(make_dataset):
    dataset, preds_dir = make_dataset(
        gt_boxes=[PERSON_BOX, OTHER_BOX],
        gt_labels=[0, 2],  # person, dog
        preds=[{"bbox": PERSON_BOX, "label": 0, "score": 0.9}],
    )

    df = dataset.eval_preds(
        preds_dir,
        ontology_translation=dict(TRANSLATION),
        pred_ontology=MODEL_ONTOLOGY,
        translation_direction="dataset_to_model",
    )

    assert df.loc["AP", "person"] == pytest.approx(1.0)
    assert df.loc["Recall", "person"] == pytest.approx(1.0)
    assert df.loc["FN", "person"] == 0


# A prediction of a model class the dataset doesn't have must not count as class 0
def test_eval_preds_model_to_dataset_skips_unmapped_preds(make_dataset):
    dataset, preds_dir = make_dataset(
        gt_boxes=[PERSON_BOX],
        gt_labels=[0],
        preds=[
            {"bbox": PERSON_BOX, "label": 0, "score": 0.9},
            {"bbox": OTHER_BOX, "label": 2, "score": 0.95},  # kite
        ],
    )

    df = dataset.eval_preds(
        preds_dir,
        ontology_translation=dict(TRANSLATION),
        pred_ontology=MODEL_ONTOLOGY,
        translation_direction="model_to_dataset",
    )

    assert df.loc["AP", "person"] == pytest.approx(1.0)
    assert df.loc["FP", "person"] == 0
