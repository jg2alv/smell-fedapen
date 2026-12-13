"""Exercise the ResNet clients through the integrated runner without downloads."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from datasets import ClassLabel, Dataset, Features, Image as ImageFeature
from flwr.common import Context, RecordDict, parameters_to_ndarrays
from PIL import Image

from Dataset import ClientDataset, create_medmnist_federated_dataset
from Smell import PairDataset
from run import create_apps, parse_args


MEDMNIST_DATASETS = (("bloodmnist", "BloodMNIST", 8), ("pathmnist", "PathMNIST", 9))


class ResNetIntegrationTests(unittest.TestCase):
    def test_partitioning_uses_only_the_official_training_split(self):
        image_ids = np.arange(96, dtype=np.uint8)
        images = np.broadcast_to(image_ids[:, None, None, None], (96, 28, 28, 3)).copy()
        for name, dataset_class, num_classes in MEDMNIST_DATASETS:
            with self.subTest(dataset=name):
                raw = SimpleNamespace(imgs=images, labels=(image_ids % num_classes)[:, None])
                with patch(f"Dataset.medmnist.{dataset_class}", return_value=raw) as load_dataset:
                    federated = create_medmnist_federated_dataset(
                        name, 2, 0.3, 42, validation_fraction=1 / 6, adaptability_fraction=0.05,
                    )
                    partitions = [federated.load_partition(cid) for cid in range(2)]
                load_dataset.assert_called_once()
                self.assertEqual(load_dataset.call_args.kwargs["split"], "train")
                self.assertEqual(load_dataset.call_args.kwargs["size"], 28)
                self.assertCountEqual(
                    [int(np.asarray(row["image"])[0, 0, 0]) for partition in partitions for row in partition],
                    image_ids.tolist(),
                )
                for partition in partitions:
                    self.assertEqual(partition.features["label"].num_classes, num_classes)
                    dataset = ClientDataset(
                        partition, dataset_name=name, batch_size=4, augment=False,
                        validation_fraction=1 / 6, adaptability_fraction=0.05,
                    )
                    batch = next(iter(dataset.train_dataloader()))
                    self.assertEqual(batch["image"].shape, (4, 3, 28, 28))
                    self.assertEqual(batch["label"].shape, (4,))
                    self.assertEqual(batch["label"].dtype, torch.long)
                    self.assertGreater(len(dataset.adaptability_partition), 0)

    def test_fedapen_round_for_both_datasets_with_and_without_smell(self):
        for name, _, num_classes in MEDMNIST_DATASETS:
            for embedding_dim in (None, 7):
                with self.subTest(dataset=name, use_smell=embedding_dim is not None):
                    self.exercise_round(name, num_classes, embedding_dim)

    def test_fedapen_round_for_cifar10_with_and_without_smell(self):
        for embedding_dim in (None, 7):
            with self.subTest(use_smell=embedding_dim is not None):
                self.exercise_round(
                    "cifar10", 10, embedding_dim, image_column="img", image_size=32, feature_dim=2048,
                )

    def exercise_round(
        self, name, num_classes, embedding_dim, *, image_column="image", image_size=28, feature_dim=512,
    ):
        rng = np.random.default_rng(27)
        images = rng.integers(0, 256, (8, image_size, image_size, 3), dtype=np.uint8)
        partition = Dataset.from_dict(
            {
                image_column: [Image.fromarray(image) for image in images],
                "label": [0, num_classes - 1] * 4,
            },
            features=Features({image_column: ImageFeature(), "label": ClassLabel(num_classes=num_classes)}),
        )
        federated = Mock()
        federated.load_partition.return_value = partition
        args = parse_args([
            "--dataset", name, "--strategy", "fedapen", "--num-clients", "1", "--clients-per-round", "1",
            "--num-rounds", "1", "--local-epochs", "1", "--batch-size", "5", "--learning-rate", "0.001",
            "--validation-fraction", "0.125", "--adaptability-fraction", "0.2", "--adaptability-epochs", "1",
            "--no-augmentation",
            *(["--use-smell", "--embedding-dim", str(embedding_dim)] if embedding_dim is not None else []),
        ])
        self.assertEqual(args.embedding_dim, embedding_dim if embedding_dim is not None else 64)
        loader = "create_federated_dataset" if name == "cifar10" else "create_medmnist_federated_dataset"
        with (
            patch("run.ClientApp", side_effect=lambda client_fn: client_fn),
            patch("run.DEVICE", "cpu"),
            patch(f"run.{loader}", return_value=federated) as create_dataset,
        ):
            client_fn, server_app = create_apps(args)
            if name == "cifar10":
                create_dataset.assert_called_once_with(
                    "uoft-cs/cifar10", 1, args.alpha, args.seed, merge_splits=True,
                )
            else:
                create_dataset.assert_called_once_with(
                    name, 1, args.alpha, args.seed, validation_fraction=0.125, adaptability_fraction=0.2,
                )
            strategy = server_app._server_fn(None).server.strategy
            parameters = strategy.initial_parameters
            self.assertEqual(parameters_to_ndarrays(parameters)[-2].shape, (num_classes, feature_dim))
            context = Context(1, 1, {"partition-id": 0}, RecordDict(), {})
            manager = Mock()
            manager.num_available.return_value = 1
            manager.sample.return_value = [0]
            _, fit_instruction = strategy.configure_fit(1, parameters, manager)[0]
            # Keep real pair generation and backpropagation with a small number of pairs.
            with patch("Smell.PairDataset", side_effect=lambda data, size, **kwargs: PairDataset(data, 4, **kwargs)):
                fit_result = client_fn(context).fit(fit_instruction)
            self.assertEqual(fit_result.num_examples, 6)  # The last training batch has one image.
            self.assertEqual(len(fit_result.parameters.tensors), len(parameters.tensors))
            state_key, head_key = (
                ("fedapen.private_model", "fc.weight") if embedding_dim is None
                else ("fedapen_smell.private_model", "encoder.fc.weight")
            )
            trained_head = context.state[state_key].to_torch_state_dict()[head_key]
            aggregated, _ = strategy.aggregate_fit(1, [(0, fit_result)], [])
            _, evaluate_instruction = strategy.configure_evaluate(1, aggregated, manager)[0]
            recreated = client_fn(context)
            evaluation = recreated.evaluate(evaluate_instruction)
            self.assertTrue(np.isfinite(evaluation.loss))
            self.assertEqual(evaluation.num_examples, 1)

        client = recreated.numpy_client
        torch.testing.assert_close(client.private_model.state_dict()[head_key], trained_head)
        for metric in ("accuracy_local", "balanced_accuracy_local", "accuracy_final", "loss", "f1", "lambda"):
            self.assertTrue(np.isfinite(fit_result.metrics[metric]))
            self.assertTrue(np.isfinite(evaluation.metrics[metric]))
        if embedding_dim is None:
            self.assertEqual(tuple(trained_head.shape), (num_classes, feature_dim))
            return

        self.assertTrue(client.private_trained)
        self.assertEqual(tuple(trained_head.shape), (embedding_dim, feature_dim))
        knn = client.build_knn()
        self.assertEqual(knn.n_neighbors, 1)
        self.assertEqual(knn.classes_.tolist(), [0, num_classes - 1])
        shared, private, labels = client.predict(client.dataset.test_dataloader(), knn)
        self.assertEqual(shared.shape, (labels.numel(), num_classes))
        self.assertEqual(private.shape, shared.shape)
        torch.testing.assert_close(private.sum(dim=1), private.new_ones(labels.numel()))
        self.assertEqual(torch.count_nonzero(private[:, 1:-1]).item(), 0)
