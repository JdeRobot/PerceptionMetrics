from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from perceptionmetrics.datasets.segmentation import ImageSegmentationDataset


def test_eval_preds_creates_split_dir_for_per_sample_csv(tmp_path: Path) -> None:
    """Ensure results_per_sample=True creates predictions_dir/<split> if missing."""
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "preds"
    gt_dir.mkdir()
    pred_dir.mkdir()

    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[0, 0] = 1
    cv2.imwrite(str(gt_dir / "s1.png"), mask)
    cv2.imwrite(str(pred_dir / "s1.png"), mask)

    df = pd.DataFrame(
        {"image": ["s1.png"], "label": ["s1.png"], "split": ["test"]},
        index=["s1"],
    )
    ontology = {
        "bg": {"idx": 0, "rgb": (0, 0, 0)},
        "fg": {"idx": 1, "rgb": (255, 255, 255)},
    }
    dataset = ImageSegmentationDataset(df, str(gt_dir), ontology)

    result = dataset.eval_preds(str(pred_dir), split="test", results_per_sample=True)

    sample_csv = pred_dir / "test" / "s1.csv"
    assert sample_csv.is_file()
    assert not result.empty
