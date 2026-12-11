"""Federated partitions and train, adaptability, and test loaders for each client."""

from math import ceil
import random

import medmnist
import numpy as np
import torch
from datasets import ClassLabel, Dataset, Features, Image
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner
from torch.utils.data import DataLoader

from DatasetConfig import DATASETS, image_transforms, prepare_image_partition


def create_federated_dataset(dataset_path, num_clients, alpha, seed, *, merge_splits):
    return FederatedDataset(
        dataset=dataset_path,
        preprocessor={"train": ("train", "test")} if merge_splits else None,
        partitioners={
            "train": DirichletPartitioner(
                num_partitions=num_clients, partition_by="label", alpha=alpha, seed=seed,
            ),
        },
        seed=seed,
    )


def _medmnist_examples(images, labels):
    for image, label in zip(images, labels, strict=True):
        yield {"image": image, "label": int(label)}


def create_medmnist_federated_dataset(
    dataset_name, num_clients, alpha, seed, *, validation_fraction, adaptability_fraction=None,
):
    """Partition the official MedMNIST training split into Flower clients."""
    info = medmnist.INFO[dataset_name]
    medmnist_class = getattr(medmnist, info["python_class"])
    source = medmnist_class(split="train", size=28, download=True)
    labels = source.labels.reshape(-1)

    # Match the two local splits: ceil for test and floor for adaptability.
    for min_partition_size in range(10, len(labels) // num_clients + 1):
        train_pool = min_partition_size - ceil(min_partition_size * validation_fraction)
        if train_pool < 1:
            continue
        if adaptability_fraction is None or 1 <= int(train_pool * adaptability_fraction) < train_pool:
            break
    else:
        raise ValueError(
            f"{dataset_name} has too few training examples for {num_clients} clients "
            "with the requested local test and adaptability fractions."
        )

    names = [info["label"][str(index)] for index in range(DATASETS[dataset_name].num_classes)]
    partitioner = DirichletPartitioner(
        num_partitions=num_clients, partition_by="label", alpha=alpha, seed=seed,
        min_partition_size=min_partition_size,
    )
    # Local Ray workers can reuse the mapped Arrow file instead of copying all images.
    partitioner.dataset = Dataset.from_generator(
        _medmnist_examples,
        gen_kwargs={"images": source.imgs, "labels": labels},
        features=Features({"image": Image(), "label": ClassLabel(names=names)}),
    )
    return partitioner


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


class ClientDataset:
    def __init__(
        self, partition: Dataset, *, dataset_name="fashion-mnist", batch_size=32,
        validation_fraction=0.2, adaptability_fraction=None, seed=42,
        num_workers=0, shuffle=True, augment=True, fedapen_preprocessing=False,
        allow_small_adaptability=False,
    ):
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.shuffle = shuffle

        spec = DATASETS[dataset_name]
        partition = prepare_image_partition(partition, spec)
        splits = partition.train_test_split(test_size=validation_fraction, seed=seed)
        self.train_partition = splits["train"]
        self.test_partition = splits["test"]
        self.adaptability_partition = None
        if adaptability_fraction is not None:
            self._split_adaptability(adaptability_fraction, seed, allow_small_adaptability)

        self.train_transforms, self.eval_transforms = image_transforms(
            spec, augment=augment, fedapen=fedapen_preprocessing,
        )
        self._train_generator = torch.Generator().manual_seed(seed)
        self._adaptability_generator = torch.Generator().manual_seed(seed + 1)
        test_seed = seed if adaptability_fraction is None else seed + 2
        self._test_generator = torch.Generator().manual_seed(test_seed)

    def _split_adaptability(self, fraction, seed, allow_small):
        if not 0 < fraction < 1:
            raise ValueError("adaptability_fraction must be between zero and one.")
        train_size = len(self.train_partition)
        adaptability_size = int(train_size * fraction)
        if allow_small:
            # Reserve an example for adaptation when the train pool can spare one.
            adaptability_size = min(max(1, adaptability_size), train_size - 1)
        elif not 1 <= adaptability_size < train_size:
            raise ValueError("The partition must contain nonempty training and adaptability sets.")
        if adaptability_size:
            splits = self.train_partition.train_test_split(test_size=adaptability_size, seed=seed)
            self.train_partition = splits["train"]
            self.adaptability_partition = splits["test"]
        else:
            self.adaptability_partition = self.train_partition.select([])

    def apply_train_transforms(self, batch):
        batch["image"] = [self.train_transforms(image) for image in batch["image"]]
        return batch

    def apply_eval_transforms(self, batch):
        batch["image"] = [self.eval_transforms(image) for image in batch["image"]]
        return batch

    def _dataloader(self, partition, transform, *, shuffle=False, generator=None, batch_size=None):
        return DataLoader(
            partition.with_transform(transform),
            batch_size=self.batch_size if batch_size is None else batch_size,
            shuffle=shuffle, num_workers=self.num_workers,
            worker_init_fn=seed_worker, generator=generator,
        )

    def train_dataloader(self):
        return self._dataloader(
            self.train_partition, self.apply_train_transforms,
            shuffle=self.shuffle, generator=self._train_generator,
        )

    def adaptability_dataloader(self):
        return self._dataloader(
            self.adaptability_partition, self.apply_eval_transforms,
            batch_size=min(self.batch_size, len(self.adaptability_partition)),
            shuffle=True, generator=self._adaptability_generator,
        )

    def reference_dataloader(self):
        return self._dataloader(self.train_partition, self.apply_eval_transforms)

    def test_dataloader(self):
        return self._dataloader(
            self.test_partition, self.apply_eval_transforms, generator=self._test_generator,
        )
