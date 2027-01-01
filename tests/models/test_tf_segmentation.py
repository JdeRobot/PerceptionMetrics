import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest

# skip these tests when unavailable
tf = pytest.importorskip("tensorflow")

from perceptionmetrics.datasets.segmentation import ImageSegmentationDataset
from perceptionmetrics.models.tf_segmentation import (
    ImageSegmentationTensorflowDataset,
    TensorflowImageSegmentationModel,
    resize_image,
)

ONTOLOGY = {
    "road": {"idx": 0, "rgb": [0, 0, 0]},
    "car": {"idx": 1, "rgb": [1, 1, 1]},
    "person": {"idx": 2, "rgb": [2, 2, 2]},
}


# To verify that the target size is used, keeping aspect ratio if one side is missing
@pytest.mark.parametrize("method", ["bilinear", "nearest"])
@pytest.mark.parametrize(
    "target, expected_size",
    [
        ({"width": 512, "height": 256}, (256, 512)),
        ({"width": 320}, (240, 320)),
        ({"height": 240}, (240, 320)),
    ],
)
def test_resize_image(method, target, expected_size):
    image = tf.zeros((480, 640, 3), dtype=tf.uint8)

    resized = resize_image(image, method=method, **target)

    assert tuple(resized.shape) == (*expected_size, 3)


# To verify that images with different sizes can be batched after a fixed resize, and
# that class indices in the labels are not interpolated
def test_dataset_resize_width_and_height(tmp_path):
    # Road (0) and person (2): interpolating across the boundary would give car (1)
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[:, 31:] = 2

    rows = []
    for i, size in enumerate([(64, 48), (80, 60)]):  # PIL uses (width, height)
        Image.new("RGB", size).save(tmp_path / f"image_{i}.png")
        Image.new("L", size).save(tmp_path / f"label_{i}.png")
        rows.append((f"image_{i}.png", f"label_{i}.png", "test"))
    Image.fromarray(mask).save(tmp_path / "label_0.png")
    samples = pd.DataFrame(
        rows, columns=["image", "label", "split"], index=["sample_0", "sample_1"]
    )
    dataset = ImageSegmentationDataset(samples, str(tmp_path), ONTOLOGY)

    tf_dataset = ImageSegmentationTensorflowDataset(
        dataset, resize={"width": 32, "height": 16}, batch_size=2
    )
    _, images, labels = next(iter(tf_dataset.dataset))

    assert tuple(images.shape) == (2, 16, 32, 3)
    assert tuple(labels.shape) == (2, 16, 32, 1)
    # Nearest neighbour keeps the center pixel of each 3x2 (height x width) block
    np.testing.assert_array_equal(labels[0, ..., 0], mask[1::3, 1::2])


# To verify that the resize in the model configuration is applied before inference
def test_predict_resize_width_and_height(tmp_path):
    class DummyModel(tf.Module):
        def __call__(self, x, training=False):
            return tf.zeros((*x.shape[:3], len(ONTOLOGY)))

    ontology_fname = tmp_path / "ontology.json"
    ontology_fname.write_text(json.dumps(ONTOLOGY))
    cfg_fname = tmp_path / "cfg.json"
    cfg_fname.write_text(json.dumps({"resize": {"width": 32, "height": 16}}))
    model = TensorflowImageSegmentationModel(
        DummyModel(), str(cfg_fname), str(ontology_fname)
    )

    pred, sample = model.predict(Image.new("RGB", (64, 48)), return_sample=True)

    assert tuple(sample.shape) == (1, 16, 32, 3)
    assert pred.size == (32, 16)
