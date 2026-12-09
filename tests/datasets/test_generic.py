import json
import json

from perceptionmetrics.datasets.generic import build_dataset


def test_build_dataset_keeps_samples_with_colliding_wildcard_names(tmp_path):
    """Different wildcard captures must not overwrite each other."""
    (tmp_path / "images" / "a_b").mkdir(parents=True)
    (tmp_path / "images" / "a").mkdir(parents=True)
    (tmp_path / "labels" / "a_b").mkdir(parents=True)
    (tmp_path / "labels" / "a").mkdir(parents=True)

    image1 = tmp_path / "images" / "a_b" / "c.jpg"
    image2 = tmp_path / "images" / "a" / "b_c.jpg"
    label1 = tmp_path / "labels" / "a_b" / "c.png"
    label2 = tmp_path / "labels" / "a" / "b_c.png"

    for path in (image1, image2, label1, label2):
        path.touch()

    ontology = tmp_path / "ontology.json"
    ontology.write_text(json.dumps(["background", "object"]))

    dataset, _ = build_dataset(
        data_suffix="images/*/*.jpg",
        label_suffix="labels/*/*.png",
        ontology_fname=str(ontology),
        train_dataset_dir=str(tmp_path),
    )

    assert len(dataset) == 2
    assert len(set(dataset.keys())) == 2
    assert {sample[0] for sample in dataset.values()} == {
        str(image1),
        str(image2),
    }
