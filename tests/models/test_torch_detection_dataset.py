import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import v2 as transforms

from perceptionmetrics.models.torch_detection import ImageDetectionTorchDataset
from perceptionmetrics.utils.detection_metrics import DetectionMetricsFactory


class _OneImageDataset:
    """Minimal stand-in for ImageDetectionDataset with a single annotated image."""

    def __init__(self, image_path, boxes, labels):
        self.dataset = pd.DataFrame(
            {"image": [str(image_path)], "annotation": ["ann"], "split": ["test"]}
        )
        self._boxes = boxes
        self._labels = labels

    def _validate_splits(self, splits):
        pass

    def make_fname_global(self):
        pass

    def read_annotation(self, ann_path):
        return self._boxes, self._labels


def _sample(tmp_path, transform, labels=(1, 2)):
    image_path = tmp_path / "img.png"
    Image.new("RGB", (400, 400)).save(image_path)
    # the first box is inside a 200x200 center crop, the second is fully outside it
    dataset = _OneImageDataset(
        image_path, [[150.0, 150.0, 250.0, 250.0], [0.0, 0.0, 50.0, 50.0]], list(labels)
    )
    _, _, target = ImageDetectionTorchDataset(dataset, transform)[0]
    return target


def test_center_crop_drops_boxes_outside_the_crop(tmp_path):
    target = _sample(
        tmp_path,
        transforms.Compose([transforms.CenterCrop((200, 200)), transforms.ToImage()]),
    )

    assert target["boxes"].tolist() == [[50.0, 50.0, 150.0, 150.0]]
    assert target["labels"].tolist() == [1]


def test_center_crop_does_not_lower_recall_of_a_perfect_model(tmp_path):
    # both boxes are the same class, so a kept empty box would be a false negative
    target = _sample(
        tmp_path,
        transforms.Compose([transforms.CenterCrop((200, 200)), transforms.ToImage()]),
        labels=(1, 1),
    )
    metrics = DetectionMetricsFactory()
    metrics.update(
        target["boxes"],
        target["labels"],
        torch.tensor([[50.0, 50.0, 150.0, 150.0]]),
        torch.tensor([1]),
        torch.tensor([0.9]),
    )

    result = metrics.compute_metrics()[1]
    assert result["Recall"] == 1.0
    assert result["FN"] == 0


def test_boxes_are_kept_without_crop(tmp_path):
    target = _sample(tmp_path, transforms.Compose([transforms.ToImage()]))

    assert target["labels"].tolist() == [1, 2]
