"""Save the selected experiment charts from a Flower training history."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from metrics import chart_series


def plot_history(history, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, series in chart_series(history).items():
        rounds, values = zip(*series)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        try:
            ax.plot(rounds, values, linewidth=1.8, marker="o", markersize=2.5)
            phase, metric = name.split("_", 1)
            label = "Treinamento" if phase == "train" else "Teste"
            ax.set_title(f"{name} — {label}")
            ax.set_xlabel("Rodada de treinamento")
            ax.set_ylabel(name)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if metric.startswith(("accuracy", "balanced_accuracy")):
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
                ax.set_ylabel("Acurácia balanceada (%)" if metric.startswith("balanced_") else "Acurácia (%)")
            ax.grid(alpha=0.25)
            fig.tight_layout()
            path = directory / f"{name}.png"
            fig.savefig(path, dpi=200)
            paths.append(path)
        finally:
            plt.close(fig)
    return paths
