"""Exercise SMELL and the original clients through the unified runner."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from datasets import ClassLabel, Dataset, Features, Image as ImageFeature
from flwr.common import Context, RecordDict, parameters_to_ndarrays
from flwr.server import History
from flwr.server.strategy import FedAvg, FedProx
from PIL import Image

from DatasetConfig import DATASETS
from FedAPEN import FedAPEN
from metrics import chart_series
from Model import MODEL_FACTORIES, ImageClassifier, create_model
from run import create_apps, parse_args
from Smell import FedAPENSmellExperiment, PairDataset


class LocalPartitions:
    def __init__(self):
        rng = np.random.default_rng(23)
        self.partitions = [
            Dataset.from_dict(
                {
                    "image": [
                        Image.fromarray(rng.integers(0, 256, (28, 28), dtype=np.uint8))
                        for _ in labels
                    ],
                    "label": labels,
                },
                features=Features({"image": ImageFeature(), "label": ClassLabel(num_classes=3)}),
            )
            for labels in ([0, 1] * 15, [2] * 30)
        ]

    def load_partition(self, cid):
        return self.partitions[cid]


class SmellIntegrationTests(unittest.TestCase):
    def test_four_experiment_configurations_report_the_expected_series(self):
        partitions = LocalPartitions()
        configurations = (
            ("fedavg", FedAvg, False), ("fedprox", FedProx, False),
            ("fedapen", FedAPEN, False), ("fedapen", FedAPEN, True),
        )
        for name, strategy_type, smell in configurations:
            with self.subTest(strategy=name, use_smell=smell):
                flags = ["--use-smell", "--embedding-dim", "7"] if smell else []
                args = parse_args([
                    "--strategy", name, "--num-clients", "2", "--clients-per-round", "2",
                    "--num-rounds", "1", "--local-epochs", "1", "--batch-size", "12",
                    "--adaptability-epochs", "1", "--mu", "3", "--no-augmentation", *flags,
                ])
                self.assertEqual(args.use_smell, smell)
                with patch("run.ClientApp", side_effect=lambda client_fn: client_fn):
                    client_fn, server_app = create_apps(args, partitions)
                strategy = server_app._server_fn(None).server.strategy
                self.assertIs(type(strategy), strategy_type)
                parameters = strategy.initial_parameters
                self.assertEqual(parameters_to_ndarrays(parameters)[-2].shape, (3, 216))

                contexts = [Context(1, cid + 1, {"partition-id": cid}, RecordDict(), {}) for cid in range(2)]
                manager = Mock()
                manager.num_available.return_value = len(contexts)
                manager.sample.return_value = list(range(len(contexts)))
                fit_results = [
                    (cid, client_fn(contexts[cid]).fit(ins))
                    for cid, ins in strategy.configure_fit(1, parameters, manager)
                ]
                global_parameters, fit_metrics = strategy.aggregate_fit(1, fit_results, [])
                evaluate_results = [
                    (cid, client_fn(contexts[cid]).evaluate(ins))
                    for cid, ins in strategy.configure_evaluate(1, global_parameters, manager)
                ]
                loss, eval_metrics = strategy.aggregate_evaluate(1, evaluate_results, [])
                self.assertTrue(np.isfinite(loss))
                if name == "fedapen":
                    expected = {
                        "accuracy_global", "accuracy_local", "accuracy_final",
                        "balanced_accuracy_global", "balanced_accuracy_local", "balanced_accuracy_final",
                        "loss", "f1", "lambda",
                    }
                else:
                    expected = {"accuracy", "balanced_accuracy", "loss", "f1"}
                self.assertEqual(set(fit_metrics), expected)
                self.assertEqual(set(eval_metrics), expected)

                history = History()
                history.add_metrics_distributed_fit(1, fit_metrics)
                history.add_metrics_distributed(1, eval_metrics)
                self.assertEqual(
                    set(chart_series(history)),
                    {f"{phase}_{metric}" for phase in ("train", "test") for metric in expected},
                )
                if smell:
                    for results, aggregate in ((fit_results, fit_metrics), (evaluate_results, eval_metrics)):
                        trained, untrained = (result.metrics for _, result in results)
                        self.assertEqual(untrained["lambda"], 0.0)
                        self.assertEqual(untrained["accuracy_final"], untrained["accuracy_global"])
                        self.assertEqual(untrained["balanced_accuracy_final"], untrained["balanced_accuracy_global"])
                        for key in ("accuracy_local", "balanced_accuracy_local"):
                            self.assertNotIn(key, untrained)
                            self.assertEqual(aggregate[key], trained[key])
                    self.assertTrue(contexts[0].state["fedapen_smell.personalization"]["private_trained"])
                    self.assertFalse(contexts[1].state["fedapen_smell.personalization"]["private_trained"])
                    client_state = contexts[0].state["fedapen_smell.private_model"].to_torch_state_dict()
                    self.assertEqual(tuple(client_state["encoder.fc.weight"].shape), (7, 216))

    def test_training_knn_excludes_each_query_from_its_neighbors(self):
        images = torch.tensor([[1.0], [2.0]])
        labels = torch.tensor([0, 1])
        dataset = SimpleNamespace(
            train_partition=labels, reference_dataloader=lambda: [{"image": images, "label": labels}],
        )
        shared = torch.nn.Linear(1, 2, bias=False)
        private = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            shared.weight.copy_(torch.tensor([[1.0], [0.0]]))
            private.weight.fill_(1.0)
        for weight in (0.9, 1.0):
            with self.subTest(weight=weight):
                client = FedAPENSmellExperiment(shared, private, dataset, RecordDict(), lambda_init=weight)
                client.private_trained = True

                with patch.object(private, "forward", wraps=private.forward) as encode:
                    num_examples, metrics = client.score_training_partition()

                encode.assert_called_once()
                self.assertEqual(num_examples, 2)
                self.assertEqual(metrics["lambda"], weight)
                self.assertTrue(np.isfinite(metrics["loss"]))
                self.assertEqual(metrics["f1"], 0.0)
                self.assertEqual(metrics["accuracy_final"], 0.0)
                self.assertEqual(metrics["accuracy_local"], 0.0)
                self.assertEqual(metrics["balanced_accuracy_local"], 0.0)
                self.assertEqual(metrics["accuracy_global"], 0.5)
                self.assertEqual(metrics["balanced_accuracy_global"], 0.5)

    def test_head_size_follows_backbone_features_and_requested_outputs(self):
        for dataset, features in (("fashion-mnist", 216), ("cifar10", 2048)):
            self.assertEqual(create_model(dataset).fc.in_features, features)
            self.assertEqual(create_model(dataset).fc.out_features, 10)
            self.assertEqual(create_model(dataset, output_size=64).fc.out_features, 64)

        class FlatBackbone(ImageClassifier):
            def __init__(self, output_size, *, input_shape):
                super().__init__()
                self.build_head(input_shape, output_size)

            def forward_features(self, images):
                return images.flatten(1)

        spec = replace(DATASETS["fashion-mnist"], input_shape=(1, 3, 4), num_classes=5, model_name="flat")
        with patch.dict(DATASETS, {"new-dataset": spec}), patch.dict(MODEL_FACTORIES, {"flat": FlatBackbone}):
            self.assertEqual(tuple(create_model("new-dataset").fc.weight.shape), (5, 12))
            self.assertEqual(tuple(create_model("new-dataset", output_size=64).fc.weight.shape), (64, 12))

    def test_pair_training_requires_positive_and_negative_pairs(self):
        for labels, has_both in (([0, 1, 2], False), ([0, 0, 0], False), ([0, 0, 1], True)):
            with self.subTest(labels=labels):
                pairs = PairDataset(Dataset.from_dict({"label": labels}), 2, seed=42, transform=None)
                self.assertEqual(pairs.has_both_pair_types, has_both)
