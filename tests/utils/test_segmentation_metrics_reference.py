"""Reference tests comparing SegmentationMetricsFactory against scikit-learn."""

import numpy as np
import pytest
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)

from perceptionmetrics.utils.segmentation_metrics import SegmentationMetricsFactory


def _sample_masks(seed: int, n_classes: int = 4, drop_classes: bool = False):
    rng = np.random.default_rng(seed)
    gt = rng.integers(0, n_classes, (32, 32))
    pred = np.where(rng.random((32, 32)) < 0.7, gt, rng.integers(0, n_classes, (32, 32)))
    if drop_classes:
        pred[pred == n_classes - 1] = 0
        gt[gt == n_classes - 2] = 1
    return gt, pred


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("drop_classes", [False, True])
def test_segmentation_metrics_match_sklearn(seed, drop_classes):
    n_classes = 4
    labels = list(range(n_classes))
    gt, pred = _sample_masks(seed, n_classes=n_classes, drop_classes=drop_classes)

    factory = SegmentationMetricsFactory(n_classes)
    factory.update(pred, gt)

    g, p = gt.ravel(), pred.ravel()

    assert np.array_equal(
        factory.confusion_matrix,
        confusion_matrix(g, p, labels=labels),
    )

    # Precision is NaN when a class has 0 predicted pixels (TP + FP == 0)
    prec_ref = precision_score(g, p, labels=labels, average=None, zero_division=np.nan)
    assert np.allclose(factory.get_precision(), prec_ref, equal_nan=True)

    # Recall is NaN when a class has 0 ground-truth pixels (TP + FN == 0)
    rec_ref = recall_score(g, p, labels=labels, average=None, zero_division=np.nan)
    assert np.allclose(factory.get_recall(), rec_ref, equal_nan=True)

    # IoU is NaN when a class is absent from both gt and pred
    absent = ~np.isin(labels, np.concatenate([g, p]))
    iou_ref = jaccard_score(g, p, labels=labels, average=None, zero_division=0).astype(
        float
    )
    iou_ref[absent] = np.nan
    assert np.allclose(factory.get_iou(), iou_ref, equal_nan=True)

    assert np.isclose(
        factory.get_averaged_metric("precision", "micro"),
        precision_score(g, p, average="micro"),
    )
    assert np.isclose(
        factory.get_averaged_metric("iou", "micro"),
        jaccard_score(g, p, average="micro"),
    )


@pytest.mark.xfail(
    strict=True,
    reason="Known #669 mismatch: F1 returns NaN when TP==0 even when GT pixels exist",
)
def test_per_class_f1_matches_sklearn_when_tp_is_zero():
    gt = np.array([[0, 1, 2, 3]])
    pred = np.array([[0, 1, 2, 0]])

    factory = SegmentationMetricsFactory(4)
    factory.update(pred, gt)

    f1_ref = f1_score(gt.ravel(), pred.ravel(), labels=[0, 1, 2, 3], average=None, zero_division=0)
    assert np.allclose(factory.get_f1_score(), f1_ref, equal_nan=True)
