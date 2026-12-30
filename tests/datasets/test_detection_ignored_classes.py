import json

import pandas as pd
import pytest

from perceptionmetrics.datasets.detection import ImageDetectionDataset

GT_ONTOLOGY = {
    "car": {"idx": 0, "rgb": [255, 0, 0]},
    "person": {"idx": 1, "rgb": [0, 255, 0]},
    "van": {"idx": 2, "rgb": [0, 0, 255]},
}
CAR_BOXES = [[0, 0, 10, 10], [20, 20, 40, 40], [100, 100, 120, 120]]
PERSON_BOX = [50, 50, 70, 70]
VAN_BOX = [80, 80, 95, 95]


class InMemoryDetectionDataset(ImageDetectionDataset):
    """Detection dataset that keeps its annotations in memory"""

    def read_annotation(self, fname):
        """Return the same boxes and labels for every sample

        :param fname: Annotation file name (unused)
        :type fname: str
        :return: Tuple of (boxes, category_indices)
        :rtype: Tuple[List[List[float]], List[int]]
        """
        return CAR_BOXES + [PERSON_BOX, VAN_BOX], [0, 0, 0, 1, 2]


@pytest.fixture
def dataset(tmp_path):
    """Build a single-sample dataset with cars, a person and a van"""
    df = pd.DataFrame(
        {"image": ["a.jpg"], "annotation": ["a"], "split": ["test"]}, index=["a"]
    )
    return InMemoryDetectionDataset(df, str(tmp_path), GT_ONTOLOGY)


def save_preds(outdir, preds):
    """Store (box, label, score) predictions for the only sample in the dataset"""
    data = [{"bbox": b, "label": l, "score": s} for b, l, s in preds]
    (outdir / "a.json").write_text(json.dumps(data))


def car_preds(label=0):
    """Correct predictions for every car"""
    return [(box, label, 0.6) for box in CAR_BOXES]


def test_ignored_class_predictions_do_not_change_results(dataset, tmp_path):
    """Predicting an ignored class must be the same as not predicting it"""
    kwargs = {"ignored_classes": ["person", "van"]}

    save_preds(tmp_path, car_preds())
    expected = dataset.eval_preds(str(tmp_path), **kwargs)

    save_preds(tmp_path, car_preds() + [(PERSON_BOX, 1, 0.99), (VAN_BOX, 2, 0.9)])
    results = dataset.eval_preds(str(tmp_path), **kwargs)

    pd.testing.assert_frame_equal(results, expected)


def test_false_positives_of_evaluated_classes_are_kept(dataset, tmp_path):
    """Only predictions of ignored classes are dropped"""
    save_preds(tmp_path, car_preds() + [([200, 200, 210, 210], 0, 0.5)])
    results = dataset.eval_preds(str(tmp_path), ignored_classes=["person", "van"])

    assert results.loc["TP", "car"] == 3
    assert results.loc["FP", "car"] == 1


def test_ignored_classes_with_dataset_to_model_translation(dataset, tmp_path):
    """Ignored GT classes are translated before filtering the predictions"""
    # Indices are swapped with respect to the GT ontology on purpose
    kwargs = {
        "pred_ontology": {
            "human": {"idx": 0, "rgb": [0, 0, 0]},
            "vehicle": {"idx": 1, "rgb": [1, 1, 1]},
        },
        "ontology_translation": {"car": "vehicle", "van": "vehicle", "person": "human"},
        "ignored_classes": ["person"],
    }
    vehicles = car_preds(label=1) + [(VAN_BOX, 1, 0.6)]

    save_preds(tmp_path, vehicles)
    expected = dataset.eval_preds(str(tmp_path), **kwargs)

    save_preds(tmp_path, vehicles + [(PERSON_BOX, 0, 0.99)])
    results = dataset.eval_preds(str(tmp_path), **kwargs)

    pd.testing.assert_frame_equal(results, expected)
    assert results.loc["TP", "vehicle"] == 4


def test_prediction_class_shared_with_evaluated_class_is_kept(dataset, tmp_path):
    """Ignoring "van" must not drop "vehicle", since "car" also maps to it"""
    save_preds(tmp_path, car_preds(label=1))
    results = dataset.eval_preds(
        str(tmp_path),
        pred_ontology={
            "human": {"idx": 0, "rgb": [0, 0, 0]},
            "vehicle": {"idx": 1, "rgb": [1, 1, 1]},
        },
        ontology_translation={"car": "vehicle", "van": "vehicle", "person": "human"},
        ignored_classes=["van", "person"],
    )

    assert results.loc["TP", "vehicle"] == 3
    assert results.loc["FN", "vehicle"] == 0


def test_ignored_classes_with_model_to_dataset_translation(dataset, tmp_path):
    """Predictions translated to an ignored GT class are dropped"""
    kwargs = {
        "pred_ontology": {
            "pedestrian": {"idx": 0, "rgb": [0, 0, 0]},
            "auto": {"idx": 1, "rgb": [1, 1, 1]},
        },
        "ontology_translation": {"pedestrian": "person", "auto": "car"},
        "translation_direction": "model_to_dataset",
        "ignored_classes": ["person", "van"],
    }

    save_preds(tmp_path, car_preds(label=1))
    expected = dataset.eval_preds(str(tmp_path), **kwargs)

    save_preds(tmp_path, car_preds(label=1) + [(PERSON_BOX, 0, 0.99)])
    results = dataset.eval_preds(str(tmp_path), **kwargs)

    pd.testing.assert_frame_equal(results, expected)
    assert results.loc["TP", "car"] == 3
