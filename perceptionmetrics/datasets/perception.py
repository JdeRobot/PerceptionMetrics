from abc import ABC, abstractmethod
import os
from typing import List, Optional
from typing_extensions import Self

import pandas as pd


class PerceptionDataset(ABC):
    """Abstract perception dataset class.

    :param dataset: Segmentation/Detection dataset as a pandas DataFrame
    :type dataset: pd.DataFrame
    :param dataset_dir: Dataset root directory
    :type dataset_dir: str
    :param ontology: Dataset ontology definition
    :type ontology: dict
    """

    def __init__(self, dataset: pd.DataFrame, dataset_dir: str, ontology: dict):
        self.dataset = dataset
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.ontology = ontology
        self.has_label_count = all("label_count" in v for v in self.ontology.values())

    def __len__(self):
        return len(self.dataset)

    @abstractmethod
    def make_fname_global(self):
        """Get all relative filenames in dataset and make global"""
        raise NotImplementedError

    def append(self, new_dataset: Self):
        """Append another dataset with common ontology

        :param new_dataset: Dataset to be appended
        :type new_dataset: Self
        """
        if not self.has_label_count:
            assert self.ontology == new_dataset.ontology, "Ontologies don't match"
        else:
            # Check that both ontologies include label counts and match on all classes
            assert new_dataset.has_label_count, "Ontologies don't match"
            assert (
                self.ontology.keys() == new_dataset.ontology.keys()
            ), "Ontologies don't match"
            for class_name in self.ontology:
                src_class = self.ontology[class_name]
                new_class = new_dataset.ontology[class_name]
                assert src_class["idx"] == new_class["idx"], "Ontologies don't match"
                assert ("rgb" in src_class) == (
                    "rgb" in new_class
                ), "Ontologies don't match"
                if "rgb" in src_class:
                    assert (
                        src_class["rgb"] == new_class["rgb"]
                    ), "Ontologies don't match"

        # Global filenames to avoid dealing with each dataset relative location
        self.make_fname_global()
        new_dataset.make_fname_global()

        # Concatenate dataframes before mutating ontology counts so failures stay clean
        self.dataset = pd.concat(
            [self.dataset, new_dataset.dataset], verify_integrity=True
        )

        if self.has_label_count:
            for class_name in self.ontology:
                self.ontology[class_name]["label_count"] += new_dataset.ontology[
                    class_name
                ]["label_count"]

    def _validate_splits(self, splits: List[str]) -> None:
        """Raise ValueError if any requested split is absent from the loaded dataset.

        Prevents silent evaluation failures where filtering on a missing split
        produces an empty DataFrame and returns NaN/0.0 metrics without error.

        :param splits: List of split names to validate
        :type splits: List[str]
        :raises ValueError: If a requested split is not present in the dataset
        """
        available = (
            set(self.dataset["split"].unique()) if len(self.dataset) > 0 else set()
        )
        for split in splits:
            if split not in available:
                raise ValueError(
                    f"Split '{split}' is not present in the loaded dataset. "
                    f"Available splits: {sorted(available)}. "
                    f"Check that the split is defined in the dataset YAML."
                )

    def get_label_count(self, splits: Optional[List[str]] = None):
        """Get label count for each class in the dataset

        :param splits: Dataset splits to consider, defaults to ["train", "val"]
        :type splits: List[str], optional
        :return: Label count for the dataset
        :rtype: np.ndarray
        """
        raise NotImplementedError
