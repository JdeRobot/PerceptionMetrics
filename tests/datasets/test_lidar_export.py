import numpy as np
import pandas as pd

from perceptionmetrics.datasets.segmentation import LiDARSegmentationDataset


def test_export_remove_origin_keeps_points_on_axes(tmp_path):
    """Only points at (0, 0, 0) are removed, not every point with a zero coordinate

    :param tmp_path: pytest temporary directory
    :type tmp_path: pathlib.Path
    """
    points = np.array(
        [
            [0, 0, 0, 0.1],  # origin: the only point to remove
            [5, 0, 1, 0.2],
            [0, 3, 1, 0.3],
            [4, 2, 0, 0.4],
            [1, 2, 3, 0.5],
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 1, 1, 2, 2], dtype=np.uint32)
    points.tofile(tmp_path / "points.bin")
    labels.tofile(tmp_path / "labels.label")

    ontology = {f"class_{i}": {"idx": i, "rgb": [0, 0, 0]} for i in range(3)}
    df = pd.DataFrame(
        {"points": ["points.bin"], "label": ["labels.label"], "split": ["train"]},
        index=["sample"],
    )
    dataset = LiDARSegmentationDataset(df, str(tmp_path), ontology)

    outdir = tmp_path / "exported"
    dataset.export(str(outdir), remove_origin=True)

    row = dataset.dataset.loc["sample"]
    np.testing.assert_array_equal(
        dataset.read_points(str(outdir / row["points"])), points[1:]
    )
    np.testing.assert_array_equal(
        dataset.read_label(str(outdir / row["label"])), labels[1:]
    )
    label_count = [c["label_count"] for c in dataset.ontology.values()]
    assert label_count == [0, 2, 2]
