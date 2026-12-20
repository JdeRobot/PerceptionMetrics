import os

import pytest
from PIL import Image

from perceptionmetrics.datasets.yolo import YOLODataset


def _make_dataset(root, image_names, val_entry="images/val"):
    """Create a small YOLO dataset with one box per image and return its YAML path"""
    os.makedirs(os.path.join(root, "images", "val"))
    os.makedirs(os.path.join(root, "labels", "val"))
    for image_name in image_names:
        Image.new("RGB", (100, 50)).save(
            os.path.join(root, "images", "val", image_name)
        )
        stem = os.path.splitext(image_name)[0]
        with open(os.path.join(root, "labels", "val", f"{stem}.txt"), "w") as f:
            f.write("0 0.5 0.5 0.2 0.4\n")

    yaml_fname = os.path.join(root, "data.yaml")
    with open(yaml_fname, "w") as f:
        f.write(f"path: {root}\nval: {val_entry}\nnames: ['car']\n")
    return yaml_fname


def test_folder_split_keeps_other_extensions(tmp_path):
    root = str(tmp_path)
    yaml_fname = _make_dataset(root, ["a.jpg", "b.png", "c.jpeg", "d.JPG"])

    dataset = YOLODataset(yaml_fname, root)

    assert sorted(dataset.dataset.index) == ["a", "b", "c", "d"]
    # lower() because "d.jpg" already matches "d.JPG" on case-insensitive file systems
    for name, ext in [("b", ".png"), ("c", ".jpeg"), ("d", ".jpg")]:
        assert dataset.dataset.loc[name, "image"].lower().endswith(ext)


@pytest.mark.parametrize("val_entry", ["images/val", "val.txt"])
def test_read_annotation_with_other_extensions(tmp_path, val_entry):
    root = str(tmp_path)
    yaml_fname = _make_dataset(root, ["a.jpg", "b.png"], val_entry)
    with open(os.path.join(root, "val.txt"), "w") as f:
        for image_name in ["a.jpg", "b.png"]:
            f.write(os.path.join(root, "images", "val", image_name) + "\n")

    dataset = YOLODataset(yaml_fname, root)

    for name in ["a", "b"]:
        annotation = os.path.join(root, dataset.dataset.loc[name, "annotation"])
        boxes, category_indices = dataset.read_annotation(annotation)
        assert boxes == [[40.0, 15.0, 60.0, 35.0]]
        assert category_indices == [0]
