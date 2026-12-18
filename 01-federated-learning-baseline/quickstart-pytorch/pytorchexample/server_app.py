"""ServerApp for TP1 manual FedAvg simulation using Flower + PyTorch."""


from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp

from pytorchexample.model import CustomFashionModel


app = ServerApp()


def sample_clients(
    node_ids: List[int],
    fraction: float,
    global_rng: random.Random,
) -> List[int]:
    """
    Randomly sample a fraction of available clients.

    Example:
    10 clients and fraction=0.5 means select 5 clients.
    """

    num_available = len(node_ids)
    num_sampled = max(1, int(fraction * num_available))

    return global_rng.sample(node_ids, num_sampled)


def fedavg(
    state_dicts: List[Dict[str, torch.Tensor]],
    num_examples: List[int],
) -> Dict[str, torch.Tensor]:
    """
    Manual FedAvg aggregation.

    Each client's model parameters are weighted by that client's number of examples.
    """

    total_examples = sum(num_examples)
    aggregated_state_dict = {}

    for key in state_dicts[0].keys():
        weighted_sum = None

        for client_state_dict, n_examples in zip(state_dicts, num_examples):
            weight = n_examples / total_examples
            tensor = client_state_dict[key].float() * weight

            if weighted_sum is None:
                weighted_sum = tensor
            else:
                weighted_sum += tensor

        aggregated_state_dict[key] = weighted_sum

    return aggregated_state_dict


def aggregate_metrics(
    metrics: List[Dict[str, float]],
    num_examples: List[int],
) -> Dict[str, float]:
    """
    Weighted average of client metrics.

    Same idea as FedAvg, but applied to loss/accuracy instead of model weights.
    """

    total_examples = sum(num_examples)
    aggregated = {}

    for key in metrics[0].keys():
        if key == "num-examples":
            continue

        aggregated[key] = sum(
            metric[key] * n_examples / total_examples
            for metric, n_examples in zip(metrics, num_examples)
        )

    return aggregated


@app.main()
def main(grid: Grid, context: Context) -> None:
    """
    Main server orchestration loop.

    The server:
    1. Initializes global model
    2. Samples clients
    3. Sends train messages
    4. Receives updated weights
    5. Aggregates using FedAvg
    6. Sends evaluate messages
    7. Logs metrics to JSON
    """
    print("=== MY CUSTOM SERVER_APP IS RUNNING ===")
    # Read hyperparameters from pyproject.toml
    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_train = float(context.run_config["fraction-train"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    learning_rate = float(context.run_config["learning-rate"])
    seed = int(context.run_config.get("seed", 42))

    rng = random.Random(seed)

    # Create initial global model
    global_model = CustomFashionModel()
    global_state_dict = global_model.state_dict()

    results = []

    # Get currently available simulated clients
    node_ids = list(grid.get_node_ids())

    print(f"Available clients: {node_ids}")

    for server_round in range(1, num_rounds + 1):
        print(f"\n===== Round {server_round}/{num_rounds} =====")

        # -------------------------
        # Training phase
        # -------------------------
        train_node_ids = sample_clients(
            node_ids=node_ids,
            fraction=fraction_train,
            global_rng=rng,
        )

        print(f"Training clients: {train_node_ids}")

        train_messages = []

        for node_id in train_node_ids:
            content = RecordDict(
                {
                    "arrays": ArrayRecord(global_state_dict),
                    "config": ConfigRecord({"lr": learning_rate}),
                }
            )

            message = Message(
                content=content,
                message_type="train",
                dst_node_id=node_id,
                group_id=str(server_round),
            )

            train_messages.append(message)

        train_replies = grid.send_and_receive(train_messages)

        client_state_dicts = []
        train_metrics = []
        train_num_examples = []

        for reply in train_replies:
            state_dict = reply.content["arrays"].to_torch_state_dict()
            metrics = dict(reply.content["metrics"])

            client_state_dicts.append(state_dict)
            train_metrics.append(metrics)
            train_num_examples.append(int(metrics["num-examples"]))

        # Aggregate weights manually using FedAvg
        global_state_dict = fedavg(
            state_dicts=client_state_dicts,
            num_examples=train_num_examples,
        )

        # Aggregate training metrics
        aggregated_train_metrics = aggregate_metrics(
            metrics=train_metrics,
            num_examples=train_num_examples,
        )

        print(f"Train metrics: {aggregated_train_metrics}")

        # -------------------------
        # Evaluation phase
        # -------------------------
        eval_node_ids = sample_clients(
            node_ids=node_ids,
            fraction=fraction_evaluate,
            global_rng=rng,
        )

        print(f"Evaluation clients: {eval_node_ids}")

        eval_messages = []

        for node_id in eval_node_ids:
            content = RecordDict(
                {
                    "arrays": ArrayRecord(global_state_dict),
                }
            )

            message = Message(
                content=content,
                message_type="evaluate",
                dst_node_id=node_id,
                group_id=str(server_round),
            )

            eval_messages.append(message)

        eval_replies = grid.send_and_receive(eval_messages)

        eval_metrics = []
        eval_num_examples = []

        for reply in eval_replies:
            metrics = dict(reply.content["metrics"])

            eval_metrics.append(metrics)
            eval_num_examples.append(int(metrics["num-examples"]))

        aggregated_eval_metrics = aggregate_metrics(
            metrics=eval_metrics,
            num_examples=eval_num_examples,
        )

        print(f"Eval metrics: {aggregated_eval_metrics}")

        # Save round metrics
        round_result = {
            "round": server_round,
            "num_train_clients": len(train_node_ids),
            "num_eval_clients": len(eval_node_ids),
            "train_loss": aggregated_train_metrics.get("train_loss"),
            "train_acc": aggregated_train_metrics.get("train_acc"),
            "fed_eval_loss": aggregated_eval_metrics.get("eval_loss"),
            "fed_eval_acc": aggregated_eval_metrics.get("eval_acc"),
        }

        results.append(round_result)

    # Save results to JSON
    print("REACHED JSON SAVE BLOCK")
    results_dir = Path.cwd() / "results"
    results_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    output_file = results_dir / f"{context.run_id}.json"

    with output_file.open("w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved results to {output_file}")

    if context.run_config["save-model"]:
        torch.save(global_state_dict, "final_model.pt")
        print("Saved final model to final_model.pt")