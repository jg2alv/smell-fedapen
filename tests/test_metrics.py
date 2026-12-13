"""Test the metrics export with synthetic training histories."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from metrics import save_metrics


class MetricsExportTests(unittest.TestCase):
    def test_latest_experiment_replaces_previous_metrics_and_preserves_rounds(self):
        history = SimpleNamespace(
            metrics_distributed_fit={
                "loss_shared": [(1, 7.0)],
                "loss": [(1, 0.9), (4, 0.5)],
                "accuracy_final": [(1, 0.75)],
                "accuracy_local": [(4, 0.25)],
                "loss_private": [(1, 0.7)],
            },
            metrics_distributed={"f1": [(4, 0.8)], "loss": [(4, 0.3)], "bmta": [(4, 0.8)]},
            losses_distributed=[(4, 0.4)],
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "output" / "metrics.json"
            save_metrics(history, path, {"dataset": "bloodmnist", "use_smell": True})
            content = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(content["metrics"]["train"], {
                "loss": [0.9, None, None, 0.5],
                "accuracy_final": [0.75, None, None, None],
                "accuracy_local": [None, None, None, 0.25],
            })
            self.assertEqual(content["metrics"]["test"], {
                "f1": [None, None, None, 0.8], "loss": [None, None, None, 0.3],
            })

            history.metrics_distributed_fit = {"loss": [(1, 0.7)]}
            history.metrics_distributed = {}
            history.losses_distributed = []
            save_metrics(history, path, {"dataset": "pathmnist", "use_smell": False})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {
                "experiment": {"dataset": "pathmnist", "use_smell": False},
                "metrics": {"train": {"loss": [0.7]}, "test": {}},
            })

    def test_failed_replacement_preserves_previous_file_and_cleans_temporary_file(self):
        history = SimpleNamespace(
            metrics_distributed_fit={}, metrics_distributed={}, losses_distributed=[],
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            original = '{"experiment": {"seed": 42}}\n'
            path.write_text(original, encoding="utf-8")
            with patch.object(Path, "replace", side_effect=OSError("falha de gravação")):
                with self.assertRaises(OSError):
                    save_metrics(history, path, {"seed": 43})
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual(list(path.parent.iterdir()), [path])
