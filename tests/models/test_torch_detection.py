import json
from typing import Dict, List

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from perceptionmetrics.datasets.detection import ImageDetectionDataset  # noqa: E402
from perceptionmetrics.models.torch_detection import (  # noqa: E402
    TorchImageDetectionModel,
)

DATASET_ONTOLOGY = {"person": {"idx": 0}, "car": {"idx": 1}, "dog": {"idx": 2}}
MODEL_ONTOLOGY = {"person": {"idx": 0}, "car": {"idx": 1}}
PERSON_BOX = [0, 0, 10, 10]
DOG_BOX = [50, 50, 60, 60]


class JsonDetectionDataset(ImageDetectionDataset):
    """Reads annotations stored as {"boxes": [...], "labels": [...]}."""

    def read_annotation(self, fname):
        with open(fname) as f:
            ann = json.load(f)
        return ann["boxes"], ann["labels"]


class PersonDetector(torch.nn.Module):
    """Torchvision-style model that finds the person box in every image."""

    def forward(self, images: torch.Tensor):
        out: List[Dict[str, torch.Tensor]] = []
        for _ in range(images.shape[0]):
            out.append(
                {
                    "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                    "labels": torch.tensor([0]),
                    "scores": torch.tensor([0.9]),
                }
            )
        return out


# A GT box of a dataset class the model doesn't have must not count as class 0
def test_eval_skips_gt_of_unmapped_dataset_classes(tmp_path):
    Image.new("RGB", (64, 64)).save(tmp_path / "sample.png")
    (tmp_path / "sample.json").write_text(
        json.dumps({"boxes": [PERSON_BOX, DOG_BOX], "labels": [0, 2]})
    )
    df = pd.DataFrame(
        {"image": ["sample.png"], "annotation": ["sample.json"], "split": ["test"]},
        index=["sample"],
    )
    dataset = JsonDetectionDataset(df, str(tmp_path), DATASET_ONTOLOGY)

    ontology_fname = tmp_path / "ontology.json"
    ontology_fname.write_text(json.dumps(MODEL_ONTOLOGY))
    model_cfg = tmp_path / "model_cfg.json"
    model_cfg.write_text(json.dumps({"model_format": "torchvision"}))
    translation = tmp_path / "translation.json"
    translation.write_text(json.dumps({"person": "person", "car": "car"}))

    model_fname = tmp_path / "model.pt"
    torch.jit.script(PersonDetector()).save(str(model_fname))

    model = TorchImageDetectionModel(
        str(model_fname), str(model_cfg), str(ontology_fname)
    )
    results = model.eval(dataset, ontology_translation=str(translation))["metrics_df"]

    assert results.loc["AP", "person"] == pytest.approx(1.0)
    assert results.loc["Recall", "person"] == pytest.approx(1.0)
    assert results.loc["FN", "person"] == 0
