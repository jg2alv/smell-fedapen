"""Exercise SMELL and the original clients through the unified runner."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import torch
from datasets import ClassLabel, Dataset, Features, Image as ImageFeature
from flwr.common import Context, RecordDict, parameters_to_ndarrays
from flwr.server.strategy import FedAvg, FedProx
from PIL import Image

from DatasetConfig import DATASETS
from FedAPEN import FedAPEN
from Model import MODEL_FACTORIES, ImageClassifier, create_model
from run import create_apps, parse_args
from Smell import PairDataset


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
    def test_all_strategies_with_and_without_smell(self):
        partitions = LocalPartitions()
        proximal_comparison = {}
        for name, strategy_type in (("fedavg", FedAvg), ("fedprox", FedProx), ("fedapen", FedAPEN)):
            for smell in (False, True):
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
                    self.assertIn("accuracy", eval_metrics)
                    if not smell:
                        self.assertNotIn("loss_smell", fit_metrics)
                        continue

                    self.assertTrue(np.isfinite(fit_metrics["loss_smell"]))
                    self.assertEqual(fit_metrics["smell_training_skipped"], 0.5)
                    trained = evaluate_results[0][1].metrics
                    untrained = evaluate_results[1][1].metrics
                    self.assertEqual(trained["smell_private_trained"], 1.0)
                    self.assertEqual(untrained["smell_private_trained"], 0.0)
                    self.assertEqual(untrained["lambda"], 0.0)
                    self.assertEqual(untrained["accuracy"], untrained["accuracy_shared"])
                    self.assertEqual(eval_metrics["accuracy_private"], trained["accuracy_private"])
                    client_state = contexts[0].state["fedapen_smell.private_model"].to_torch_state_dict()
                    self.assertEqual(tuple(client_state["encoder.fc.weight"].shape), (7, 216))
                    proximal_comparison[name] = (fit_results[0][1].parameters, client_state)

        avg_shared, avg_private = proximal_comparison["fedavg"]
        prox_shared, prox_private = proximal_comparison["fedprox"]
        self.assertFalse(np.array_equal(
            parameters_to_ndarrays(avg_shared)[-2], parameters_to_ndarrays(prox_shared)[-2],
        ))
        for key in avg_private:
            torch.testing.assert_close(avg_private[key], prox_private[key], rtol=0, atol=0)

    def test_head_size_follows_backbone_features_and_requested_outputs(self):
        for dataset, features in (("fashion-mnist", 216), ("cifar10", 4096)):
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
