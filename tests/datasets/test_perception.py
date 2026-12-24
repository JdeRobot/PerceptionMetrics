import pandas as pd
import pytest


from perceptionmetrics.datasets.perception import PerceptionDataset  # noqa: E402


class _DummyDataset(PerceptionDataset):
    """Minimal concrete subclass used to test PerceptionDataset behaviour."""

    def make_fname_global(self):
        pass


def test_validate_splits_raises_for_missing_split():
    """_validate_splits raises ValueError when the requested split is absent.

    Only a 'train' split is loaded; requesting 'test' must raise a descriptive
    ValueError rather than silently returning NaN/0.0 metrics.

    :raises ValueError: Expected when the requested split is not in the dataset.
    """
    dataset = _DummyDataset(
        dataset=pd.DataFrame(
            [{"image": "img1.jpg", "annotation": "lbl1.txt", "split": "train"}]
        ),
        dataset_dir="/fake",
        ontology={},
    )

    # Present split must not raise
    dataset._validate_splits(["train"])

    # Absent split must raise a descriptive ValueError
    with pytest.raises(ValueError, match="test"):
        dataset._validate_splits(["test"])


def test_append_does_not_mutate_label_counts_on_ontology_mismatch():
    """append must leave label_count untouched when a later class fails validation."""
    ds1 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 1}], index=["x"]),
        dataset_dir="/fake",
        ontology={
            "road": {"idx": 0, "rgb": [0, 0, 0], "label_count": 10},
            "car": {"idx": 1, "rgb": [1, 1, 1], "label_count": 5},
        },
    )
    ds2 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 2}], index=["y"]),
        dataset_dir="/fake",
        ontology={
            "road": {"idx": 0, "rgb": [0, 0, 0], "label_count": 7},
            "car": {"idx": 2, "rgb": [1, 1, 1], "label_count": 3},
        },
    )

    with pytest.raises(AssertionError, match="Ontologies don't match"):
        ds1.append(ds2)

    assert ds1.ontology["road"]["label_count"] == 10
    assert ds1.ontology["car"]["label_count"] == 5
    assert len(ds1) == 1


def test_append_does_not_mutate_label_counts_on_concat_failure():
    """append must leave label_count untouched when DataFrame concat fails."""
    ds1 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 1}], index=["dup"]),
        dataset_dir="/fake",
        ontology={"road": {"idx": 0, "label_count": 10}},
    )
    ds2 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 2}], index=["dup"]),
        dataset_dir="/fake",
        ontology={"road": {"idx": 0, "label_count": 7}},
    )

    with pytest.raises(ValueError):
        ds1.append(ds2)

    assert ds1.ontology["road"]["label_count"] == 10
    assert len(ds1) == 1


def test_append_rejects_missing_label_count_in_new_dataset():
    """append raises AssertionError when only one ontology has label_count."""
    ds1 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 1}], index=["x"]),
        dataset_dir="/fake",
        ontology={"road": {"idx": 0, "label_count": 10}},
    )
    ds2 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 2}], index=["y"]),
        dataset_dir="/fake",
        ontology={"road": {"idx": 0}},
    )

    with pytest.raises(AssertionError, match="Ontologies don't match"):
        ds1.append(ds2)

    assert ds1.ontology["road"]["label_count"] == 10
    assert len(ds1) == 1


def test_append_rejects_asymmetric_rgb_key():
    """append raises AssertionError when rgb is present in only one ontology."""
    ds1 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 1}], index=["x"]),
        dataset_dir="/fake",
        ontology={"road": {"idx": 0, "rgb": [0, 0, 0], "label_count": 10}},
    )
    ds2 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 2}], index=["y"]),
        dataset_dir="/fake",
        ontology={"road": {"idx": 0, "label_count": 7}},
    )

    with pytest.raises(AssertionError, match="Ontologies don't match"):
        ds1.append(ds2)

    assert ds1.ontology["road"]["label_count"] == 10
    assert len(ds1) == 1


def test_append_sums_label_counts_when_valid():
    """append concatenates rows and sums label_count when ontologies match."""
    ds1 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 1}], index=["x"]),
        dataset_dir="/fake",
        ontology={"road": {"idx": 0, "rgb": [0, 0, 0], "label_count": 10}},
    )
    ds2 = _DummyDataset(
        dataset=pd.DataFrame([{"a": 2}], index=["y"]),
        dataset_dir="/fake",
        ontology={"road": {"idx": 0, "rgb": [0, 0, 0], "label_count": 7}},
    )

    ds1.append(ds2)

    assert ds1.ontology["road"]["label_count"] == 17
    assert list(ds1.dataset.index) == ["x", "y"]
