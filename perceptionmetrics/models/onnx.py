import os
import time
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from tqdm import tqdm

from perceptionmetrics.datasets import segmentation as segmentation_dataset
from perceptionmetrics.models.segmentation import ImageSegmentationModel
import perceptionmetrics.utils.segmentation_metrics as um


class OnnxImageSegmentationModel(ImageSegmentationModel):
    """Image segmentation model for ONNX Runtime framework.

    :param model: Path to an ONNX model file or an already-loaded ``ort.InferenceSession``.
    :type model: Union[str, ort.InferenceSession]
    :param model_cfg: JSON file containing model configuration (e.g. resize, normalization).
    :type model_cfg: str
    :param ontology_fname: JSON file containing model output ontology.
    :type ontology_fname: str
    :param model_type: Model type identifier, defaults to "onnx".
    :type model_type: str, optional
    """

    def __init__(
        self,
        model: Union[str, ort.InferenceSession],
        model_cfg: str,
        ontology_fname: str,
        model_type: str = "onnx",
    ):
        providers = ort.get_available_providers()

        if isinstance(model, str):
            if not os.path.isfile(model):
                raise FileNotFoundError(f"ONNX model file not found: {model}")
            model_fname = model
            session = ort.InferenceSession(model_fname, providers=providers)
        elif isinstance(model, ort.InferenceSession):
            model_fname = None
            session = model
        else:
            raise ValueError(
                "Model must be either an ONNX filename or an ort.InferenceSession"
            )

        super().__init__(
            session,
            model_type,
            model_cfg,
            ontology_fname,
            model_fname,
        )

        self.input_name = self.model.get_inputs()[0].name
        self.output_name = self.model.get_outputs()[0].name

    def _preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Preprocess a PIL image into an NCHW float32 numpy array.

        :param image: Input PIL image.
        :type image: Image.Image
        :return: Preprocessed tensor of shape (1, C, H, W).
        :rtype: np.ndarray
        """
        img = image.convert("RGB")

        if "resize" in self.model_cfg:
            width = self.model_cfg["resize"].get("width")
            height = self.model_cfg["resize"].get("height")
            if width is not None and height is not None:
                img = img.resize((width, height), Image.BILINEAR)
        elif "size" in self.model_cfg:
            size = self.model_cfg["size"]
            if isinstance(size, (list, tuple)) and len(size) == 2:
                img = img.resize((size[1], size[0]), Image.BILINEAR)

        arr = np.asarray(img, dtype=np.float32) / 255.0

        if "normalization" in self.model_cfg:
            mean = np.asarray(self.model_cfg["normalization"]["mean"], dtype=np.float32)
            std = np.asarray(self.model_cfg["normalization"]["std"], dtype=np.float32)
            arr = (arr - mean) / std

        # HWC -> NCHW
        arr = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _preprocess_label(self, label: Image.Image) -> np.ndarray:
        """Preprocess a ground-truth segmentation mask to match model input size.

        :param label: Ground-truth PIL mask image.
        :type label: Image.Image
        :return: Label array of shape (H, W) with integer class indices.
        :rtype: np.ndarray
        """
        if "resize" in self.model_cfg:
            width = self.model_cfg["resize"].get("width")
            height = self.model_cfg["resize"].get("height")
            if width is not None and height is not None:
                label = label.resize((width, height), Image.NEAREST)
        elif "size" in self.model_cfg:
            size = self.model_cfg["size"]
            if isinstance(size, (list, tuple)) and len(size) == 2:
                label = label.resize((size[1], size[0]), Image.NEAREST)

        return np.asarray(label, dtype=np.int64)

    def inference(self, tensor_in: np.ndarray) -> np.ndarray:
        """Perform inference on a preprocessed numpy batch.

        :param tensor_in: Input image batch of shape (N, C, H, W).
        :type tensor_in: np.ndarray
        :return: Model output logits of shape (N, num_classes, H, W).
        :rtype: np.ndarray
        """
        tensor_out = self.model.run([self.output_name], {self.input_name: tensor_in})[0]
        # changing as the onnx some times works on float16
        tensor_out = np.asarray(tensor_out, dtype=np.float32)

        target_h, target_w = tensor_in.shape[-2:]

        if tensor_out.shape[-2:] != (target_h, target_w):
            # Resize each class logit map to match input spatial resolution
            resized = []
            for sample_logits in tensor_out:
                sample_channels = [
                    np.asarray(
                        Image.fromarray(ch).resize((target_w, target_h), Image.BILINEAR)
                    )
                    for ch in sample_logits
                ]
                resized.append(np.stack(sample_channels, axis=0))
            tensor_out = np.stack(resized, axis=0)

        return tensor_out

    def predict(
        self, image: Image.Image, return_sample: bool = False
    ) -> Union[Image.Image, Tuple[Image.Image, np.ndarray]]:
        """Perform prediction for a single image.

        :param image: PIL image.
        :type image: Image.Image
        :param return_sample: Whether to return the preprocessed input sample along with
            the prediction, defaults to False.
        :type return_sample: bool, optional
        :return: Segmentation result as a PIL image, or a tuple with the segmentation
            result and the preprocessed input array.
        :rtype: Union[Image.Image, Tuple[Image.Image, np.ndarray]]
        """
        sample = self._preprocess_image(image)
        logits = self.inference(sample)
        pred_mask = np.argmax(logits[0], axis=0).astype(np.uint8)
        result = Image.fromarray(pred_mask)

        # result.save("PerceptionMetrics\\local\\predicted_mask.png")

        if return_sample:
            return result, sample
        return result

    def eval(
        self,
        dataset: segmentation_dataset.ImageSegmentationDataset,
        split: Union[str, List[str]] = "test",
        ontology_translation: Optional[str] = None,
        translation_direction: str = "dataset_to_model",
        predictions_outdir: Optional[str] = None,
        results_per_sample: bool = False,
        progress_callback: Optional[Callable] = None,
        metrics_callback: Optional[Callable] = None,
    ) -> pd.DataFrame:
        """Perform evaluation for an image segmentation dataset.

        :param dataset: Image segmentation dataset for which evaluation will be performed.
        :type dataset: ImageSegmentationDataset
        :param split: Split or splits to be used from the dataset, defaults to "test".
        :type split: Union[str, List[str]], optional
        :param ontology_translation: JSON file containing translation between dataset
            and model output ontologies, defaults to None.
        :type ontology_translation: Optional[str], optional
        :param translation_direction: Direction of the ontology translation, either
            "dataset_to_model" or "model_to_dataset", defaults to "dataset_to_model".
        :type translation_direction: str, optional
        :param predictions_outdir: Directory to save predictions per sample, defaults to None.
        :type predictions_outdir: Optional[str], optional
        :param results_per_sample: Whether to store results per sample, defaults to False.
            If True, ``predictions_outdir`` must be provided.
        :type results_per_sample: bool, optional
        :param progress_callback: Optional callback called as ``progress_callback(processed, total)``.
        :type progress_callback: Optional[Callable], optional
        :param metrics_callback: Optional callback called as
            ``metrics_callback(metrics_df, processed, total)``.
        :type metrics_callback: Optional[Callable], optional
        :return: DataFrame containing evaluation results.
        :rtype: pd.DataFrame
        """
        if results_per_sample and predictions_outdir is None:
            raise ValueError(
                "If results_per_sample is True, predictions_outdir must be provided"
            )

        if predictions_outdir is not None:
            os.makedirs(predictions_outdir, exist_ok=True)

        splits = [split] if isinstance(split, str) else split
        dataset._validate_splits(splits)

        # making the all the relative path to global
        dataset.make_fname_global()

        lut_ontology, eval_ontology = self.get_eval_lut_ontology(
            dataset.ontology, ontology_translation, translation_direction
        )

        if lut_ontology is not None:
            lut_ontology = np.asarray(lut_ontology, dtype=np.int64)

        n_classes = len(eval_ontology)

        ignored_label_indices = []
        for ignored_class in self.model_cfg.get("ignored_classes", []):
            ignored_label_indices.append(dataset.ontology[ignored_class]["idx"])

        split_df = dataset.dataset[dataset.dataset["split"].isin(splits)]
        total_samples = len(split_df)
        metrics_factory = um.SegmentationMetricsFactory(n_classes)
        evaluation_step = self.model_cfg.get("evaluation_step", 1)

        for processed_samples, (sample_idx, row) in enumerate(
            tqdm(split_df.iterrows(), total=total_samples, leave=True), start=1
        ):
            image = Image.open(row["image"])
            label_img = Image.open(row["label"])

            sample_in = self._preprocess_image(image)
            logits = self.inference(sample_in)
            pred = np.argmax(logits[0], axis=0).astype(np.int64)
            label = self._preprocess_label(label_img)

            if ignored_label_indices:
                valid_mask = np.ones_like(label, dtype=bool)
                for ignored_idx in ignored_label_indices:
                    valid_mask &= label != ignored_idx
            else:
                valid_mask = None

            if lut_ontology is not None:
                if translation_direction == "dataset_to_model":
                    label = lut_ontology[label]
                else:
                    pred = lut_ontology[pred]

            metrics_factory.update(pred, label, valid_mask)

            if predictions_outdir is not None:
                if results_per_sample:
                    sample_mf = um.SegmentationMetricsFactory(n_classes=n_classes)
                    sample_mf.update(pred, label, valid_mask)
                    sample_df = um.get_metrics_dataframe(sample_mf, eval_ontology)
                    sample_df.to_csv(
                        os.path.join(predictions_outdir, f"{sample_idx}.csv")
                    )

                pred_img = Image.fromarray(np.squeeze(pred).astype(np.uint8))
                pred_img.save(os.path.join(predictions_outdir, f"{sample_idx}.png"))

            if progress_callback is not None:
                progress_callback(processed_samples, total_samples)

            if (
                metrics_callback is not None
                and evaluation_step is not None
                and evaluation_step > 0
                and (
                    processed_samples % evaluation_step == 0
                    or processed_samples == total_samples
                )
            ):
                metrics_callback(
                    um.get_metrics_dataframe(metrics_factory, eval_ontology),
                    processed_samples,
                    total_samples,
                )

        return um.get_metrics_dataframe(metrics_factory, eval_ontology)

    def get_computational_cost(
        self,
        image_size: Tuple[int, int] = (512, 512),
        runs: int = 30,
        warm_up_runs: int = 5,
    ) -> dict:
        """
        Get metrics related to the computational cost of the ONNX model.
        :param image_size: Image size (height, width) used for inference, defaults to (512, 512).
        :type image_size: Tuple[int, int], optional
        :param runs: Number of runs to measure inference time, defaults to 30.
        :type runs: int, optional
        :param warm_up_runs: Number of warm-up runs, defaults to 5.
        :type warm_up_runs: int, optional
        :return: Dictionary containing computational cost information.
        :rtype: dict
        """
        dummy_input = np.random.randn(1, 3, *image_size).astype(np.float32)

        size_mb = (
            os.path.getsize(self.model_fname) / 1024**2
            if self.model_fname is not None
            else None
        )

        for _ in range(warm_up_runs):
            self.inference(dummy_input)

        inference_times = []
        for _ in range(runs):
            start_time = time.perf_counter()
            self.inference(dummy_input)
            end_time = time.perf_counter()
            inference_times.append(end_time - start_time)

        result = {
            "input_shape": ["x".join(map(str, dummy_input.shape))],
            "n_params": [None],
            "size_mb": [size_mb],
            "inference_time_s": [float(np.mean(inference_times))],
        }
        return pd.DataFrame.from_dict(result)
