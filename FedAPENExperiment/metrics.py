"""Export aggregated per-round metrics from a Flower training history."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory


METRIC_NAMES = (
    "accuracy", "balanced_accuracy",
    "accuracy_global", "balanced_accuracy_global",
    "accuracy_local", "balanced_accuracy_local",
    "accuracy_final", "balanced_accuracy_final",
    "loss", "f1", "lambda",
)


def chart_series(history):
    """Select and name the available series for plotting and export."""
    evaluation = dict(history.metrics_distributed)
    evaluation["loss"] = evaluation.get("loss") or history.losses_distributed
    phases = {"train": history.metrics_distributed_fit, "test": evaluation}
    return {
        f"{phase}_{metric}": values[metric]
        for phase, values in phases.items()
        for metric in METRIC_NAMES
        if values.get(metric)
    }


def save_metrics(history, path, experiment):
    charts = chart_series(history)
    last_round = max((round_number for series in charts.values() for round_number, _ in series), default=0)
    sections = {"train": {}, "test": {}}
    for name, series in charts.items():
        stage, metric = name.split("_", 1)
        values = [None] * last_round
        # Distributed rounds start at 1, so their values start at index 0.
        for round_number, value in series:
            values[round_number - 1] = value
        sections[stage][metric] = values

    content = json.dumps(
        {"experiment": experiment, "metrics": sections},
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(content + "\n", encoding="utf-8")
        staged.replace(path)
