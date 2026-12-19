import json

import torch

from perceptionmetrics.models.torch_detection import TorchImageDetectionModel


class DummyModel(torch.nn.Module):
    def forward(self, x):
        return x


def test_torchscript_loading_falls_back_to_cpu_on_mps_failure(
    tmp_path, monkeypatch
):
    # Create a temporary TorchScript model
    model = torch.jit.trace(DummyModel(), torch.randn(1, 3, 32, 32))
    model_path = tmp_path / "dummy.pt"
    model.save(str(model_path))

    # Create model configuration and ontology
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"model_format": "yolo"}))

    ontology_path = tmp_path / "ontology.json"
    ontology_path.write_text(json.dumps({"object": {"idx": 0}}))

    original_load = torch.jit.load
    loading_attempts = []

    def simulated_load(path, map_location=None, **kwargs):
        loading_attempts.append(map_location.type)

        if map_location.type == "mps":
            raise RuntimeError("Simulated MPS float64 loading failure")

        return original_load(path, map_location=map_location, **kwargs)

    monkeypatch.setattr(torch.jit, "load", simulated_load)

    detector = TorchImageDetectionModel(
        model=str(model_path),
        model_cfg=str(config_path),
        ontology_fname=str(ontology_path),
        device=torch.device("mps"),
    )

    assert loading_attempts == ["mps", "cpu"]
    assert detector.device.type == "cpu"
    assert detector.model_type == "compiled"


def test_native_pt_loading_preserves_original_mps_device(
    tmp_path, monkeypatch
):
    # Create a temporary model file
    model_path = tmp_path / "dummy.pt"
    model_path.write_text("dummy checkpoint")

    # Create model configuration and ontology
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"model_format": "yolo"}))

    ontology_path = tmp_path / "ontology.json"
    ontology_path.write_text(json.dumps({"object": {"idx": 0}}))

    loading_attempts = []

    def simulated_jit_load(path, map_location=None, **kwargs):
        loading_attempts.append(map_location.type)
        raise RuntimeError("Simulated TorchScript loading failure")

    native_loading_devices = []

    def simulated_torch_load(path, map_location=None, **kwargs):
        native_loading_devices.append(map_location.type)
        return DummyModel()

    # Avoid requiring actual MPS hardware for this test
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(torch.jit, "load", simulated_jit_load)
    monkeypatch.setattr(torch, "load", simulated_torch_load)

    detector = TorchImageDetectionModel(
        model=str(model_path),
        model_cfg=str(config_path),
        ontology_fname=str(ontology_path),
        device=torch.device("mps"),
    )

    assert loading_attempts == ["mps", "cpu"]
    assert native_loading_devices == ["mps"]
    assert detector.device.type == "mps"
    assert detector.model_type == "native"
