"""Offline checks for charts generated from training and evaluation histories."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from metrics import save_metrics
from plots import plot_history, plt


class PlotHistoryTests(unittest.TestCase):
    def setUp(self):
        self.history = SimpleNamespace(
            metrics_distributed_fit={
                "accuracy_private": [(1, 0.7), (3, 0.8)],
                "accuracy_shared": [(1, 0.6), (3, 0.75)],
                "accuracy_local": [(1, 0.7), (3, 0.85)],
                "accuracy_global": [(1, 0.65), (3, 0.8)],
                "accuracy_final": [(1, 0.73), (3, 0.88)],
                "balanced_accuracy_local": [(1, 0.68), (3, 0.82)],
                "balanced_accuracy_global": [(1, 0.57), (3, 0.77)],
                "balanced_accuracy_final": [(1, 0.71), (3, 0.83)],
                "loss": [(1, 0.9), (3, 0.5)],
                "lambda": [(1, 0.5), (3, 0.6)],
                "f1": [(1, 0.65), (3, 0.8)],
                "loss_private": [(1, 0.8), (3, 0.4)],
                "loss_shared": [(1, 0.9), (3, 0.5)],
            },
            metrics_distributed={
                "accuracy_local": [(1, 0.7), (3, 0.83)],
                "accuracy_global": [(1, 0.6), (3, 0.75)],
                "accuracy_final": [(1, 0.75), (3, 0.85)],
                "balanced_accuracy_local": [(1, 0.7), (3, 0.81)],
                "balanced_accuracy_global": [(1, 0.55), (3, 0.7)],
                "balanced_accuracy_final": [(1, 0.73), (3, 0.84)],
                "loss": [(1, 0.7), (3, 0.3)],
                "lambda": [(1, 0.5), (3, 0.6)],
                "f1": [(1, 0.65), (3, 0.8)],
                "bmta": [(1, 0.75), (3, 0.85)],
            },
            losses_distributed=[(1, 0.7), (3, 0.3)],
        )

    def test_generates_only_the_selected_charts(self):
        with TemporaryDirectory() as directory:
            paths = plot_history(self.history, Path(directory) / "charts")
            metrics = (
                "accuracy_local", "accuracy_global", "accuracy_final",
                "balanced_accuracy_local", "balanced_accuracy_global", "balanced_accuracy_final",
                "loss", "f1", "lambda",
            )
            expected = {f"{stage}_{metric}.png" for stage in ("train", "test") for metric in metrics}
            self.assertEqual({path.name for path in paths}, expected)
            self.assertEqual(len(paths), len(expected))
            metrics_path = Path(directory) / "metrics.json"
            save_metrics(self.history, metrics_path, {"dataset": "fashion-mnist"})
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(
                {f"{stage}_{metric}.png" for stage, values in payload["metrics"].items() for metric in values},
                {path.name for path in paths},
            )
            for path in paths:
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(plt.get_fignums(), [])

    def test_baseline_exports_eight_charts_and_formats_both_accuracies_as_percentages(self):
        metrics = {key: [(1, 0.75)] for key in ("accuracy", "balanced_accuracy", "f1", "loss")}
        self.history.metrics_distributed_fit = metrics
        self.history.metrics_distributed = metrics
        formatted = set()

        def check_formatter(fig, path, **kwargs):
            if isinstance(fig.axes[0].yaxis.get_major_formatter(), PercentFormatter):
                formatted.add(path.stem)

        with TemporaryDirectory() as directory, patch.object(Figure, "savefig", check_formatter):
            paths = plot_history(self.history, directory)

        self.assertEqual({p.stem for p in paths}, {f"{stage}_{key}" for stage in ("train", "test") for key in metrics})
        self.assertEqual(formatted, {
            "train_accuracy", "train_balanced_accuracy", "test_accuracy", "test_balanced_accuracy",
        })

    def test_preserves_recorded_rounds_and_values_without_smoothing(self):
        self.history.metrics_distributed_fit = {"loss": [(1, 0.9), (4, 0.25), (9, 0.6)]}
        self.history.metrics_distributed = {}
        self.history.losses_distributed = []
        recorded = []
        original_plot = Axes.plot

        def record_plot(ax, rounds, values, *args, **kwargs):
            recorded.append((tuple(rounds), tuple(values)))
            return original_plot(ax, rounds, values, *args, **kwargs)

        with TemporaryDirectory() as directory, patch.object(Axes, "plot", record_plot):
            plot_history(self.history, directory)
        self.assertEqual(recorded, [((1, 4, 9), (0.9, 0.25, 0.6))])

    def test_uses_distributed_loss_when_not_present_in_metrics(self):
        self.history.metrics_distributed_fit = {}
        self.history.metrics_distributed = {}
        with TemporaryDirectory() as directory:
            paths = plot_history(self.history, directory)
            self.assertEqual([path.name for path in paths], ["test_loss.png"])

    def test_uses_metric_loss_once_when_also_available_as_distributed_loss(self):
        self.history.metrics_distributed_fit = {}
        self.history.metrics_distributed = {"loss": [(1, 0.1)]}
        recorded = []
        original_plot = Axes.plot

        def record_plot(ax, rounds, values, *args, **kwargs):
            recorded.append(tuple(values))
            return original_plot(ax, rounds, values, *args, **kwargs)

        with TemporaryDirectory() as directory, patch.object(Axes, "plot", record_plot):
            paths = plot_history(self.history, directory)
            self.assertEqual([path.name for path in paths], ["test_loss.png"])
        self.assertEqual(recorded, [(0.1,)])

    def test_only_exports_available_series_without_evaluation(self):
        self.history.metrics_distributed_fit = {"loss": [(1, 0.9)], "accuracy": []}
        self.history.metrics_distributed = {}
        self.history.losses_distributed = []
        with TemporaryDirectory() as directory:
            paths = plot_history(self.history, directory)
            self.assertEqual([path.name for path in paths], ["train_loss.png"])

    def test_propagates_save_errors_and_closes_figures(self):
        with TemporaryDirectory() as directory:
            with patch.object(Figure, "savefig", side_effect=OSError("Cannot save chart")):
                with self.assertRaisesRegex(OSError, "Cannot save chart"):
                    plot_history(self.history, directory)
        self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
