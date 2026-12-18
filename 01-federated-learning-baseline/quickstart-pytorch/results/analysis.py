from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
from prettytable import PrettyTable


class ResultsVisualizer:
    """Multi-run analyzer for TP1 FL simulations."""

    def __init__(self) -> None:
        self.runs: Dict[str, List[dict]] = {}

    def add_run(self, name: str, file_name: str) -> None:
        """Load one JSON result file and register it under a readable label."""
        with open(file_name, "r") as f:
            self.runs[name] = json.load(f)

    def print_run_summary_table(self) -> None:
        """Print final-round metrics for all loaded runs."""
        table = PrettyTable()
        table.field_names = [
            "Run",
            "Final Train Loss",
            "Final Train Acc",
            "Final Eval Loss",
            "Final Eval Acc",
        ]

        for name, rounds in self.runs.items():
            final = rounds[-1]
            table.add_row(
                [
                    name,
                    round(final["train_loss"], 4),
                    round(final["train_acc"], 4),
                    round(final["fed_eval_loss"], 4),
                    round(final["fed_eval_acc"], 4),
                ]
            )

        print(table)

    def plot_metric(self, metric: str, fig_directory: str) -> None:
        """Plot one metric versus FL round for all runs on the same figure."""
        Path(fig_directory).mkdir(parents=True, exist_ok=True)

        plt.figure()

        for name, rounds in self.runs.items():
            x = [r["round"] for r in rounds]
            y = [r[metric] for r in rounds]
            plt.plot(x, y, marker="o", label=name)

        plt.xlabel("Round")
        plt.ylabel(metric)
        plt.title(f"{metric} comparison")
        plt.legend()
        plt.grid(True)

        output_path = Path(fig_directory) / f"{metric}.png"
        plt.savefig(output_path, bbox_inches="tight")
        plt.close()

        print(f"Saved figure: {output_path}")

    def plot_all(self, fig_directory: str) -> None:
        """Plot the standard TP1 metrics."""
        for metric in ["train_loss", "train_acc", "fed_eval_loss", "fed_eval_acc"]:
            self.plot_metric(metric, fig_directory)


# def main() -> None:
#     visualizer = ResultsVisualizer()

#     # Heterogeneity comparison
#     visualizer.add_run("alpha=0.1", "results/vary_alpha/alpha_0_1_20r_50c.json")
#     visualizer.add_run("alpha=5", "results/vary_alpha/alpha_5_20r_50c.json")
#     visualizer.add_run("alpha=100", "results/vary_alpha/alpha_100_20r_50c.json")

#     visualizer.print_run_summary_table()
#     visualizer.plot_all("results/vary_alpha/figures")

# def main() -> None:
#     visualizer = ResultsVisualizer()

#     visualizer.add_run("fraction=0.1", "results/vary_fraction/fraction_0_1.json")
#     visualizer.add_run("fraction=0.5", "results/vary_fraction/fraction_0_5.json")
#     visualizer.add_run("fraction=1.0", "results/vary_fraction/fraction_1.json")

#     visualizer.print_run_summary_table()
#     visualizer.plot_all("results/vary_fraction/figures")

def main() -> None:
    visualizer = ResultsVisualizer()

    visualizer.add_run("FedAvg + SGD", "results/step8/fedavg_sgd.json")
    visualizer.add_run("FedAvg + Adam", "results/step8/fedavg_adam.json")
    visualizer.add_run("FedSGD + SGD", "results/step8/fedsgd_sgd.json")

    visualizer.print_run_summary_table()
    visualizer.plot_all("results/step8/figures")



if __name__ == "__main__":
    main()