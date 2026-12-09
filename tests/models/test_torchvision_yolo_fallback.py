import sys
from unittest.mock import MagicMock, patch

from perceptionmetrics.models.utils.torchvision import postprocess_detection


def test_postprocess_detection_routes_tensor_to_yolo():
    """Raw tensor output (e.g., native YOLO .pt) should route to YOLO postprocessing."""
    fake_tensor = MagicMock()
    fake_tensor.shape = (84, 8400)
    expected = {"boxes": [], "labels": [], "scores": []}

    fake_yolo = MagicMock()
    fake_yolo.postprocess_detection.return_value = expected

    with patch.dict(sys.modules, {"perceptionmetrics.models.utils.yolo": fake_yolo}):
        result = postprocess_detection(
            fake_tensor, confidence_threshold=0.4, max_detections=25
        )

    assert result == expected
    fake_yolo.postprocess_detection.assert_called_once_with(
        fake_tensor, confidence_threshold=0.4, max_detections=25
    )


def test_postprocess_detection_keeps_torchvision_dict():
    """Standard torchvision dict output should still filter by confidence."""
    scores = MagicMock()
    mask = MagicMock()
    scores.__ge__ = MagicMock(return_value=mask)
    scores.shape = (1,)

    boxes = MagicMock()
    labels = MagicMock()
    boxes.__getitem__ = MagicMock(return_value=boxes)
    labels.__getitem__ = MagicMock(return_value=labels)
    scores.__getitem__ = MagicMock(return_value=scores)

    output = {"boxes": boxes, "labels": labels, "scores": scores}
    result = postprocess_detection(output, confidence_threshold=0.5, max_detections=-1)

    assert set(result.keys()) == {"boxes", "labels", "scores"}
    scores.__ge__.assert_called_once_with(0.5)


def test_infer_default_model_format():
    """Sidebar helper should infer YOLO for .pt or yolo-named files."""
    st_stub = MagicMock()
    with patch.dict(
        sys.modules,
        {
            "streamlit": st_stub,
            "streamlit_image_select": MagicMock(),
        },
    ):
        from gui.tasks.image_detection.sidebar import _infer_default_model_format

        assert _infer_default_model_format("yolov8n.pt") == "YOLO"
        assert _infer_default_model_format("custom_model.PT") == "YOLO"
        assert _infer_default_model_format("my_YOLO_detector.onnx") == "YOLO"
        assert _infer_default_model_format("fasterrcnn_resnet50.pth") == "torchvision"
