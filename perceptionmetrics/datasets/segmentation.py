from abc import abstractmethod
import os
import shutil
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from perceptionmetrics.datasets.perception import PerceptionDataset
import perceptionmetrics.utils.io as uio
import perceptionmetrics.utils.conversion as uc
import perceptionmetrics.utils.lidar as ul
import perceptionmetrics.utils.segmentation_metrics as um


class SegmentationDataset(PerceptionDataset):
    """Abstract perception dataset class."""

    @abstractmethod
    def read_label(self, fname: str) -> np.ndarray:
        """Read label from an image file

        :param fname: Image file containing labels
        :type fname: str
        :return: Numpy array containing labels
        :rtype: np.ndarray
        """
        raise NotImplementedError


class ImageSegmentationDataset(SegmentationDataset):
    """Parent image segmentation dataset class

    :param dataset: Image segmentation dataset as a pandas DataFrame
    :type dataset: pd.DataFrame
    :param dataset_dir: Dataset root directory
    :type dataset_dir: str
    :param ontology: Dataset ontology definition
    :type ontology: dict
    :param is_label_rgb: Whether the labels are in RGB format or not, defaults to False
    :type is_label_rgb: bool, optional
    """

    def __init__(
        self,
        dataset: pd.DataFrame,
        dataset_dir: str,
        ontology: dict,
        is_label_rgb: bool = False,
    ):
        super().__init__(dataset, dataset_dir, ontology)
        self.is_label_rgb = is_label_rgb

    def make_fname_global(self):
        """Get all relative filenames in dataset and make global"""
        if self.dataset_dir is not None:
            self.dataset["image"] = self.dataset["image"].apply(
                lambda x: os.path.join(self.dataset_dir, x) if x is not None else None
            )
            self.dataset["label"] = self.dataset["label"].apply(
                lambda x: os.path.join(self.dataset_dir, x) if x is not None else None
            )
            self.dataset_dir = None  # dataset_dir=None -> filenames must be relative

    def export(
        self,
        outdir: str,
        new_ontology: Optional[dict] = None,
        ontology_translation: Optional[dict] = None,
        classes_to_remove: Optional[List[str]] = None,
        resize: Optional[Tuple[int, int]] = None,
        include_label_count: bool = True,
    ):
        """Export dataset dataframe and image files in SemanticKITTI format. Optionally, modify ontology before exporting.

        :param outdir: Directory where Parquet and images files will be stored
        :type outdir: str
        :param new_ontology: Target ontology definition
        :type new_ontology: dict
        :param ontology_translation: Ontology translation dictionary, defaults to None
        :type ontology_translation: Optional[dict], optional
        :param classes_to_remove: Classes to remove from the old ontology, defaults to []
        :type classes_to_remove: Optional[List[str]], optional
        :param resize: Resize images and labels to the given dimensions, defaults to None
        :type resize: Optional[Tuple[int, int]], optional
        :param include_label_count: Whether to include class weights in the dataset, defaults to True
        :type include_label_count: bool, optional
        """
        os.makedirs(outdir, exist_ok=True)

        pbar = tqdm(self.dataset.iterrows())

        # Check if ontology conversion is needed and possible
        if new_ontology is not None and ontology_translation is None:
            raise ValueError("Ontology translation must be provided")
        if ontology_translation is not None and new_ontology is None:
            raise ValueError("New ontology must be provided")

        # Create ontology conversion lookup table if needed and get number of classes
        ontology_conversion_lut = None
        if new_ontology is not None:
            ontology_conversion_lut = uc.get_ontology_conversion_lut(
                old_ontology=self.ontology,
                new_ontology=new_ontology,
                ontology_translation=ontology_translation,
                classes_to_remove=classes_to_remove,
                lut_dtype=np.uint32,
            )
            n_classes = max(c["idx"] for c in new_ontology.values()) + 1
        else:
            n_classes = max(c["idx"] for c in self.ontology.values()) + 1

        # Check if label count is missing and create empty array if needed
        label_count_missing = include_label_count and (
            not self.has_label_count or new_ontology is not None
        )
        if label_count_missing:
            label_count = np.zeros(n_classes, dtype=np.uint64)

        # Export each sample
        for sample_name, row in pbar:
            pbar.set_description(f"Exporting sample: {sample_name}")

            # Create each split directory
            split = row["split"]
            split_dir = os.path.join(outdir, split)
            if not os.path.isdir(split_dir):
                os.makedirs(split_dir, exist_ok=True)

            # Init target filenames for both images and labels
            rel_image_fname = os.path.join(split, f"image-{sample_name}.png")
            rel_label_fname = os.path.join(split, f"label-{sample_name}.png")

            image_fname = row["image"]
            label_fname = row["label"]
            if self.dataset_dir is not None:
                image_fname = os.path.join(self.dataset_dir, image_fname)
                if label_fname:
                    label_fname = os.path.join(self.dataset_dir, label_fname)

            # If image mode is not appropriate: read, convert, and rewrite image
            if uio.get_image_mode(image_fname) != "RGB" or resize is not None:
                image = cv2.imread(image_fname, 1)  # convert to RGB

                # Resize image if needed
                if resize is not None:
                    image = cv2.resize(image, resize, interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(os.path.join(outdir, rel_image_fname), image)

            # If image mode is appropriate simply copy image to new location
            else:
                shutil.copy2(image_fname, os.path.join(outdir, rel_image_fname))
            self.dataset.at[sample_name, "image"] = rel_image_fname

            # Same for labels (plus ontology conversion and label count if needed)
            if label_fname:
                image_mode = uio.get_image_mode(label_fname)
                if (
                    image_mode != "L"
                    or ontology_conversion_lut is not None
                    or resize is not None
                    or label_count_missing
                ):
                    # Read and convert label from RGB to L
                    label = self.read_label(label_fname)

                    # Convert label to new ontology if needed
                    if ontology_conversion_lut is not None:
                        label = ontology_conversion_lut[label].astype(np.uint8)

                    # Resize label if needed
                    if resize is not None:
                        label = cv2.resize(
                            label, resize, interpolation=cv2.INTER_NEAREST
                        )

                    # Update label count if needed
                    if label_count_missing:
                        indices, counts = np.unique(label, return_counts=True)
                        label_count[indices] += counts.astype(np.uint64)

                    cv2.imwrite(os.path.join(outdir, rel_label_fname), label)
                else:
                    shutil.copy2(label_fname, os.path.join(outdir, rel_label_fname))

                self.dataset.at[sample_name, "label"] = rel_label_fname

        # Update dataset directory and ontology if needed
        self.dataset_dir = outdir
        self.ontology = new_ontology if new_ontology is not None else self.ontology

        # Write ontology and store relative path in dataset attributes
        if label_count_missing:
            for class_data in self.ontology.values():
                class_data["label_count"] = int(label_count[class_data["idx"]])

        ontology_fname = "ontology.json"
        self.dataset.attrs = {"ontology_fname": ontology_fname}
        uio.write_json(os.path.join(outdir, ontology_fname), self.ontology)

        # Store dataset as Parquet file containing relative filenames
        self.dataset.to_parquet(os.path.join(outdir, "dataset.parquet"))

    def _get_rgb_lookup(self):
        """Build or reuse a sorted lookup of RGB colours and class indices."""
        ontology_entries = []

        for class_data in self.ontology.values():
            try:
                rgb = tuple(class_data["rgb"])
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    "Each ontology RGB entry must contain exactly three channels."
                ) from exc

            if len(rgb) != 3:
                raise ValueError(
                    "Each ontology RGB entry must contain exactly three channels."
                )

            ontology_entries.append((class_data["idx"], rgb))

        # The signature detects changes to the ontology, including in-place edits.
        signature = tuple(ontology_entries)

        if signature != getattr(self, "_rgb_lookup_signature", None):
            keys = []
            indices = []

            for idx, (r, g, b) in ontology_entries:
                key = (int(r) << 16) | (int(g) << 8) | int(b)
                keys.append(key)
                indices.append(idx)

            keys = np.asarray(keys, dtype=np.uint32)
            indices = np.asarray(indices, dtype=np.uint8)

            # Stable sorting preserves ontology order for duplicate colours.
            order = np.argsort(keys, kind="stable")

            self._rgb_sorted_keys = keys[order]
            self._rgb_sorted_indices = indices[order]
            self._rgb_lookup_signature = signature

        return self._rgb_sorted_keys, self._rgb_sorted_indices


    def read_label(self, fname: str) -> np.ndarray:
        """Read label from an image file

        :param fname: Image file containing labels
        :type fname: str
        :return: Numpy array containing labels
        :rtype: np.ndarray
        """
        if self.is_label_rgb:
            label_rgb = cv2.imread(fname)[:, :, ::-1]

            sorted_keys, sorted_indices = self._get_rgb_lookup()

            # Pack every RGB pixel into a 24-bit integer.
            pixel_keys = (
                (label_rgb[:, :, 0].astype(np.uint32) << 16)
                | (label_rgb[:, :, 1].astype(np.uint32) << 8)
                | label_rgb[:, :, 2].astype(np.uint32)
            )

            flat_keys = pixel_keys.ravel()

            # Find the rightmost key <= each pixel key.
            positions = np.searchsorted(
                sorted_keys, flat_keys, side="right"
            ) - 1

            # A colour is valid only if the key matches exactly.
            valid_positions = positions >= 0
            matched = np.zeros(flat_keys.shape, dtype=bool)

            matched[valid_positions] = (
                sorted_keys[positions[valid_positions]]
                == flat_keys[valid_positions]
            )

            # Unknown colours remain zero.
            label = np.zeros(label_rgb.shape[:2], dtype=np.uint8)
            label.ravel()[matched] = sorted_indices[positions[matched]]
        else:
            label = cv2.imread(fname, 0)  # convert to L

        return label

    def get_label_count(self, splits: Optional[List[str]] = None):
        """Get label count for each class in the dataset

        :param splits: Dataset splits to consider, defaults to ["train", "val"]
        :type splits: List[str], optional
        :return: Label count for the dataset
        :rtype: np.ndarray
        """
        if splits is None:
            splits = ["train", "val"]

        df = self.dataset[self.dataset["split"].isin(splits)]
        n_classes = max(c["idx"] for c in self.ontology.values()) + 1
        label_count = np.zeros(n_classes, dtype=np.uint64)
        pbar = tqdm(df["label"], total=len(df))
        for label_fname in pbar:
            label = self.read_label(label_fname)
            indices, counts = np.unique(label, return_counts=True)
            label_count[indices] += counts.astype(np.uint64)

        return label_count

    def eval_preds(
        self,
        predictions_dir: str,
        split: Union[str, List[str]] = "test",
        ontology_translation: Optional[dict] = None,
        translation_direction: str = "dataset_to_model",
        pred_ontology: Optional[dict] = None,
        ignored_classes: Optional[List[str]] = None,
        results_per_sample: bool = False,
    ) -> pd.DataFrame:
        """Evaluate pre-computed predictions stored on disk against GT labels. The predictions directory must mirror the GT dataset layout.

        :param predictions_dir: Root directory containing prediction label images.
        :type predictions_dir: str
        :param split: Split or splits to evaluate, defaults to "test"
        :type split: Union[str, List[str]], optional
        :param ontology_translation: Translation dictionary between GT and prediction ontologies. Only required when the two ontologies differ.
        :type ontology_translation: Optional[dict], optional
        :param translation_direction: Direction of the ontology translation. ``"dataset_to_model"`` maps GT labels to the prediction ontology (metrics are reported in the prediction ontology). ``"model_to_dataset"`` maps predictions to the GT ontology (metrics are reported in the GT ontology). Defaults to ``"dataset_to_model"``.
        :type translation_direction: str, optional
        :param pred_ontology: Ontology used by the predictions. If ``None``, it is assumed to match the GT ontology.
        :type pred_ontology: Optional[dict], optional
        :param ignored_classes: List of class names to exclude from evaluation. These class names must exist in the GT ontology.
        :type ignored_classes: Optional[List[str]], optional
        :param results_per_sample: If ``True``, per-sample CSV results are saved next to each prediction file inside predictions_dir.
        :type results_per_sample: bool, optional
        :return: DataFrame containing evaluation results
        :rtype: pd.DataFrame
        """
        splits = [split] if isinstance(split, str) else split
        self._validate_splits(splits)

        df = self.dataset[self.dataset["split"].isin(splits)]

        # Determine the evaluation ontology and build a LUT if needed
        eval_ontology = self.ontology
        lut_ontology = None

        if pred_ontology is None:
            pred_ontology = self.ontology

        if pred_ontology != self.ontology:
            if ontology_translation is None:
                raise ValueError(
                    "'ontology_translation' must be provided when GT and prediction "
                    "ontologies differ."
                )
            if translation_direction == "dataset_to_model":
                eval_ontology = pred_ontology
                lut_ontology = uc.get_ontology_conversion_lut(
                    self.ontology, pred_ontology, ontology_translation
                )
            else:
                lut_ontology = uc.get_ontology_conversion_lut(
                    pred_ontology, self.ontology, ontology_translation
                )

        n_classes = len(eval_ontology)

        # Retrieve ignored label indices
        ignored_label_indices = []
        if ignored_classes:
            for cls_name in ignored_classes:
                ignored_label_indices.append(self.ontology[cls_name]["idx"])

        # Init metrics
        metrics_factory = um.SegmentationMetricsFactory(n_classes)

        pbar = tqdm(df.iterrows(), total=len(df), leave=True)
        for sample_name, row in pbar:
            pbar.set_description(f"Evaluating sample: {sample_name}")

            # Read GT label
            gt_label_fname = row["label"]
            if self.dataset_dir is not None:
                gt_label_fname = os.path.join(self.dataset_dir, gt_label_fname)
            gt = self.read_label(gt_label_fname)

            # Read prediction label
            pred_label_fname = row["label"]
            pred_label_fname = os.path.join(predictions_dir, pred_label_fname)
            if not os.path.isfile(pred_label_fname):
                raise FileNotFoundError(
                    f"Prediction file not found: {pred_label_fname}"
                )
            pred = cv2.imread(pred_label_fname, 0)

            # Build valid mask from ignored classes
            valid_mask = None
            if ignored_label_indices:
                valid_mask = np.ones(gt.shape, dtype=bool)
                for idx in ignored_label_indices:
                    valid_mask &= gt != idx

            # Apply ontology translation
            if lut_ontology is not None:
                if translation_direction == "dataset_to_model":
                    gt = lut_ontology[gt]
                else:
                    pred = lut_ontology[pred]

            metrics_factory.update(pred, gt, valid_mask)

            # Per-sample results
            if results_per_sample:
                sample_mf = um.SegmentationMetricsFactory(n_classes)
                sample_mf.update(pred, gt, valid_mask)
                sample_df = um.get_metrics_dataframe(sample_mf, eval_ontology)
                sample_csv = os.path.join(
                    predictions_dir, row["split"], f"{sample_name}.csv"
                )
                sample_df.to_csv(sample_csv)

        return um.get_metrics_dataframe(metrics_factory, eval_ontology)


class LiDARSegmentationDataset(SegmentationDataset):
    """Parent lidar segmentation dataset class

    :param dataset: LiDAR segmentation dataset as a pandas DataFrame
    :type dataset: pd.DataFrame
    :param dataset_dir: Dataset root directory
    :type dataset_dir: str
    :param ontology: Dataset ontology definition
    :type ontology: dict
    :param is_kitti_format: Whether the linked files in the dataset are stored in SemanticKITTI format or not, defaults to True
    :type is_kitti_format: bool, optional
    :param has_intensity: Whether the point cloud files contain intensity values, defaults to True
    :type has_intensity: bool, optional
    """

    def __init__(
        self,
        dataset: pd.DataFrame,
        dataset_dir: str,
        ontology: dict,
        is_kitti_format: bool = True,
        has_intensity: bool = True,
    ):
        super().__init__(dataset, dataset_dir, ontology)
        self.is_kitti_format = is_kitti_format
        self.has_intensity = has_intensity

    def make_fname_global(self):
        """Get all relative filenames in dataset and make global"""
        if self.dataset_dir is not None:
            self.dataset["points"] = self.dataset["points"].apply(
                lambda x: os.path.join(self.dataset_dir, x) if x is not None else None
            )
            self.dataset["label"] = self.dataset["label"].apply(
                lambda x: os.path.join(self.dataset_dir, x) if x is not None else None
            )
            self.dataset_dir = None  # dataset_dir=None -> filenames must be relative

    def export(
        self,
        outdir: str,
        new_ontology: Optional[dict] = None,
        ontology_translation: Optional[dict] = None,
        classes_to_remove: Optional[List[str]] = [],
        include_label_count: bool = True,
        remove_origin: bool = False,
    ):
        """Export dataset dataframe and LiDAR files in SemanticKITTI format. Optionally, modify ontology before exporting.

        :param outdir: Directory where Parquet and LiDAR files will be stored
        :type outdir: str
        :param new_ontology: Target ontology definition
        :type new_ontology: dict
        :param ontology_translation: Ontology translation dictionary, defaults to None
        :type ontology_translation: Optional[dict], optional
        :param classes_to_remove: Classes to remove from the old ontology, defaults to []
        :type classes_to_remove: Optional[List[str]], optional
        :param include_label_count: Whether to include class weights in the dataset, defaults to True
        :type include_label_count: bool, optional
        :param remove_origin: Whether to remove the origin from the point cloud (mostly for removing RELLIS-3D spurious points), defaults to False
        :type remove_origin: bool, optional
        """
        os.makedirs(outdir, exist_ok=True)

        if new_ontology is not None and ontology_translation is None:
            raise ValueError("Ontology translation must be provided")
        if ontology_translation is not None and new_ontology is None:
            raise ValueError("New ontology must be provided")

        # Create ontology conversion lookup table if needed and get number of classes
        ontology_conversion_lut = None
        if new_ontology is not None:
            ontology_conversion_lut = uc.get_ontology_conversion_lut(
                old_ontology=self.ontology,
                new_ontology=new_ontology,
                ontology_translation=ontology_translation,
                classes_to_remove=classes_to_remove,
            )
            n_classes = max(c["idx"] for c in new_ontology.values()) + 1
        else:
            n_classes = max(c["idx"] for c in self.ontology.values()) + 1

        # Check if label count is missing and create empty array if needed
        label_count_missing = include_label_count and (
            not self.has_label_count or new_ontology is not None or remove_origin
        )
        if label_count_missing:
            label_count = np.zeros(n_classes, dtype=np.uint64)

        pbar = tqdm(self.dataset.iterrows())

        for sample_name, row in pbar:
            pbar.set_description(f"Exporting sample: {sample_name}")

            # Create each split directory
            split = row["split"]
            split_dir = os.path.join(outdir, split)
            if not os.path.isdir(split_dir):
                os.makedirs(split_dir, exist_ok=True)

            # Init target filenames for both points and labels
            rel_points_fname = os.path.join(split, f"points-{sample_name}.bin")
            rel_label_fname = os.path.join(split, f"label-{sample_name}.label")

            points_fname = row["points"]
            label_fname = row["label"]
            if self.dataset_dir is not None:
                points_fname = os.path.join(self.dataset_dir, points_fname)
                if label_fname:
                    label_fname = os.path.join(self.dataset_dir, label_fname)

            # If format is not appropriate: read, convert, and rewrite sample
            if (
                not self.is_kitti_format
                or ontology_conversion_lut is not None
                or label_count_missing
                or remove_origin
            ):
                points = self.read_points(points_fname)
                label = self.read_label(label_fname)

                # Convert label to new ontology if needed
                if ontology_conversion_lut is not None:
                    label = ontology_conversion_lut[label].astype(np.uint32)

                # Remove points in coordinate origin if needed
                if remove_origin:
                    mask = np.all(points[:, :3] != 0, axis=1)
                    points = points[mask]
                    label = label[mask]

                points.tofile(os.path.join(outdir, rel_points_fname))
                label.tofile(os.path.join(outdir, rel_label_fname))

                indices, counts = np.unique(label, return_counts=True)
                label_count[indices] += counts.astype(np.uint64)
            else:
                new_points_fname = os.path.join(outdir, rel_points_fname)
                new_label_fname = os.path.join(outdir, rel_label_fname)
                try:
                    shutil.copy2(points_fname, new_points_fname)
                    shutil.copy2(label_fname, new_label_fname)
                except shutil.SameFileError:
                    pass  # Source and destination are the same file

            self.dataset.at[sample_name, "points"] = rel_points_fname
            self.dataset.at[sample_name, "label"] = rel_label_fname

        # Update dataset directory and ontology if needed
        self.dataset_dir = outdir
        self.ontology = new_ontology if new_ontology is not None else self.ontology

        # Write ontology and store relative path in dataset attributes
        if label_count_missing:
            for class_data in self.ontology.values():
                class_data["label_count"] = int(label_count[class_data["idx"]])

        ontology_fname = "ontology.json"
        self.dataset.attrs = {"ontology_fname": ontology_fname}
        uio.write_json(os.path.join(outdir, ontology_fname), self.ontology)

        # Store dataset as Parquet file containing relative filenames
        self.dataset.to_parquet(os.path.join(outdir, "dataset.parquet"))

    def read_points(self, fname: str) -> np.ndarray:
        """Read point cloud. Defaults to SemanticKITTI format

        :param fname: File containing point cloud
        :type fname: str
        :return: Numpy array containing points
        :rtype: np.ndarray
        """
        return ul.read_semantickitti_points(fname, self.has_intensity)

    def read_label(self, fname: str) -> Tuple[np.ndarray, np.ndarray]:
        """Read semantic labels. Defaults to SemanticKITTI format

        :param fname: Binary file containing labels
        :type fname: str
        :return: Numpy arrays containing semantic labels
        :rtype: np.ndarray
        """
        label, _ = ul.read_semantickitti_label(fname)
        return label

    def eval_preds(
        self,
        predictions_dir: str,
        split: Union[str, List[str]] = "test",
        ontology_translation: Optional[dict] = None,
        translation_direction: str = "dataset_to_model",
        pred_ontology: Optional[dict] = None,
        ignored_classes: Optional[List[str]] = None,
        results_per_sample: bool = False,
    ) -> pd.DataFrame:
        """Evaluate pre-computed predictions stored on disk against GT labels.

        :param predictions_dir: Root directory containing prediction label files.
        :type predictions_dir: str
        :param split: Split or splits to evaluate, defaults to "test"
        :type split: Union[str, List[str]], optional
        :param ontology_translation: Translation dictionary between GT and prediction ontologies. Only required when the two ontologies differ.
        :type ontology_translation: Optional[dict], optional
        :param translation_direction: Direction of the ontology translation. ``"dataset_to_model"`` maps GT labels to the prediction ontology. ``"model_to_dataset"`` maps predictions to the GT ontology. Defaults to ``"dataset_to_model"``.
        :type translation_direction: str, optional
        :param pred_ontology: Ontology used by the predictions. If ``None``, it is assumed to match the GT ontology.
        :type pred_ontology: Optional[dict], optional
        :param ignored_classes: List of class names to exclude from evaluation. These class names must exist in the GT ontology.
        :type ignored_classes: Optional[List[str]], optional
        :param results_per_sample: If ``True``, per-sample results are saved next to each prediction file inside predictions_dir.
        :type results_per_sample: bool, optional
        :return: DataFrame containing evaluation results
        :rtype: pd.DataFrame
        """
        raise NotImplementedError(
            "eval_preds is not yet implemented for LiDARSegmentationDataset"
        )

