REGISTRY = {}

try:
    from perceptionmetrics.models.torch_segmentation import (
        TorchImageSegmentationModel,
        TorchLiDARSegmentationModel,
    )

    REGISTRY["torch_image_segmentation"] = TorchImageSegmentationModel
    REGISTRY["torch_lidar_segmentation"] = TorchLiDARSegmentationModel
except ImportError:
    print("Torch not available")

try:
    from perceptionmetrics.models.torch_detection import TorchImageDetectionModel

    REGISTRY["torch_image_detection"] = TorchImageDetectionModel
except ImportError:
    print("Torch detection not available")

try:
    from perceptionmetrics.models.tf_segmentation import (
        TensorflowImageSegmentationModel,
    )

    REGISTRY["tensorflow_image_segmentation"] = TensorflowImageSegmentationModel
except ImportError:
    print("Tensorflow not available")

try:
    from perceptionmetrics.models.onnx import OnnxImageSegmentationModel

    REGISTRY["onnx_image_segmentation"] = OnnxImageSegmentationModel
except ImportError:
    print("ONNX Runtime not available")

if not REGISTRY:
    print(
        "WARNING: No valid deep learning framework found. "
        "Only precomputed predictions can be evaluated."
    )
