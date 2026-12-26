import os

import pytest

from perceptionmetrics.datasets import rugd


def _write_ontology(path, lines=None):
    if lines is None:
        lines = [
            "0 void 0 0 0",
            "1 dirt 108 64 20",
            "2 grass 0 102 0",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_dataset_maps_labels_with_relpath(tmp_path):
    """Ensure label paths use os.path.relpath rather than str.replace()."""
    data_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    seq_name = "park-1"

    img_dir = data_dir / seq_name
    lbl_dir = labels_dir / seq_name
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    img_path = img_dir / "park-1_00001.png"
    lbl_path = lbl_dir / "park-1_00001.png"
    img_path.write_bytes(b"img")
    lbl_path.write_bytes(b"lbl")

    ontology_path = tmp_path / "RUGD_annotation-colormap.txt"
    _write_ontology(ontology_path)

    dataset, ontology = rugd.build_dataset(
        str(data_dir), str(labels_dir), str(ontology_path), {"park-1": "test"}
    )

    assert list(dataset.keys()) == ["park-1_00001"]
    got_img, got_lbl, got_split = dataset["park-1_00001"]
    assert os.path.abspath(got_img) == os.path.abspath(img_path)
    assert os.path.abspath(got_lbl) == os.path.abspath(lbl_path)
    assert got_split == "test"
    assert ontology["dirt"] == {"idx": 1, "rgb": (108, 64, 20)}


def test_build_dataset_handles_repeated_data_dir_substring(tmp_path):
    """Sequence name containing the data_dir basename must not corrupt label_fname."""
    data_dir = tmp_path / "seq"
    labels_dir = tmp_path / "labels"
    # Relative path includes the substring matching data_dir's path segment
    nested_name = "seq"
    img_path = data_dir / nested_name / "trail_00001.png"
    lbl_path = labels_dir / nested_name / "trail_00001.png"
    img_path.parent.mkdir(parents=True)
    lbl_path.parent.mkdir(parents=True)
    img_path.write_bytes(b"img")
    lbl_path.write_bytes(b"lbl")

    ontology_path = tmp_path / "ontology.txt"
    _write_ontology(ontology_path, ["0  void\t0 0 0", "1 grass  0   102 0"])

    dataset, ontology = rugd.build_dataset(
        str(data_dir), str(labels_dir), str(ontology_path), {"trail": "train"}
    )

    assert dataset["trail_00001"] == (str(img_path), str(lbl_path), "train")
    assert ontology == {
        "void": {"idx": 0, "rgb": (0, 0, 0)},
        "grass": {"idx": 1, "rgb": (0, 102, 0)},
    }


def test_build_dataset_missing_label_raises(tmp_path):
    data_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    img_path = data_dir / "trail" / "trail_00001.png"
    img_path.parent.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    img_path.write_bytes(b"img")

    ontology_path = tmp_path / "ontology.txt"
    _write_ontology(ontology_path)

    with pytest.raises(AssertionError, match="Label file not found"):
        rugd.build_dataset(
            str(data_dir), str(labels_dir), str(ontology_path), {"trail": "train"}
        )
