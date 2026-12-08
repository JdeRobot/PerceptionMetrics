import json

from perceptionmetrics.datasets.generic import build_dataset


def _write_split(split_dir, names):
    """Create empty data and label files for a split.

    :param split_dir: Directory of the split
    :type split_dir: pathlib.Path
    :param names: Sample names to create
    :type names: list
    """
    split_dir.mkdir(parents=True)
    for name in names:
        (split_dir / f"img_{name}.png").touch()
        (split_dir / f"lbl_{name}.png").touch()


def test_build_dataset_keeps_samples_with_same_name_in_different_splits(tmp_path):
    """Samples with the same name in different splits must not overwrite each other.

    :param tmp_path: pytest temporary directory
    :type tmp_path: pathlib.Path
    """
    _write_split(tmp_path / "train", ["0001", "0002"])
    _write_split(tmp_path / "val", ["0001", "0002"])
    ontology_fname = tmp_path / "ontology.json"
    ontology_fname.write_text(json.dumps(["background", "road"]))

    dataset, _ = build_dataset(
        "img_*.png",
        "lbl_*.png",
        str(ontology_fname),
        train_dataset_dir=str(tmp_path / "train"),
        val_dataset_dir=str(tmp_path / "val"),
    )

    assert len(dataset) == 4
    splits = [split for _, _, split in dataset.values()]
    assert splits.count("train") == 2
    assert splits.count("val") == 2
    assert "0001" in dataset
    assert "val_0001" in dataset
