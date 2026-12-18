"""ServerApp for TP2 manual FedAvg/FedProx/SCAFFOLD simulation using Flower + PyTorch."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, RecordDict
from flwr.serverapp import Grid, ServerApp

from pytorchexample.model import CustomFashionModel


app = ServerApp()


def sample_clients(
    node_ids: List[int],
    fraction: float,
    global_rng: random.Random,
) -> List[int]:
    """Randomly sample clients for one round."""

    num_available = len(node_ids)
    num_sampled = max(1, int(fraction * num_available))

    return global_rng.sample(node_ids, num_sampled)


def fedavg(
    state_dicts: List[Dict[str, torch.Tensor]],
    num_examples: List[int],
) -> Dict[str, torch.Tensor]:
    """Weighted FedAvg aggregation."""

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


def initialize_control_variates(
    model: CustomFashionModel,
) -> Dict[str, torch.Tensor]:
    """Initialize SCAFFOLD global control c for trainable parameters only."""

    return {
        name: torch.zeros_like(param.detach().cpu())
        for name, param in model.named_parameters()
    }


def update_global_control(
    global_control: Dict[str, torch.Tensor],
    client_control_deltas: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """
    Correct SCAFFOLD global control update.

    Server receives delta_c_k = c_k_new - c_k_old from each client.

    Full participation update:
        c = c + average(delta_c_k)
    """

    if not client_control_deltas:
        raise RuntimeError("No client control deltas received.")

    updated_control = {}

    for name in global_control.keys():
        delta_sum = torch.zeros_like(global_control[name])

        for delta_control in client_control_deltas:
            delta_sum += delta_control[name].cpu()

        updated_control[name] = (
            global_control[name] + delta_sum / len(client_control_deltas)
        ).detach().cpu()

    return updated_control


def aggregate_metrics(
    metrics: List[Dict[str, float]],
    num_examples: List[int],
) -> Dict[str, float]:
    """Weighted average of client metrics."""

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
    """Main server loop."""

    print("=== TP2 CUSTOM SERVER_APP IS RUNNING ===")

    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_train = float(context.run_config["fraction-train"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    learning_rate = float(context.run_config["learning-rate"])
    fedprox_mu = float(context.run_config["fedprox-mu"])
    seed = int(context.run_config.get("seed", 42))
    client_algorithm = str(context.run_config["client-algorithm"]).lower()

    rng = random.Random(seed)

    global_model = CustomFashionModel()
    global_state_dict = global_model.state_dict()

    # SCAFFOLD global control variate c.
    global_control = initialize_control_variates(global_model)

    results = []

    node_ids = list(grid.get_node_ids())
    print(f"Available clients: {node_ids}")

    for server_round in range(1, num_rounds + 1):
        print(f"\n===== Round {server_round}/{num_rounds} =====")

        train_node_ids = sample_clients(
            node_ids=node_ids,
            fraction=fraction_train,
            global_rng=rng,
        )

        print(f"Training clients: {train_node_ids}")

        train_messages = []

        for node_id in train_node_ids:
            content_dict = {
                "arrays": ArrayRecord(global_state_dict),
                "config": ConfigRecord(
                    {
                        "lr": learning_rate,
                        "fedprox_mu": fedprox_mu,
                    }
                ),
            }

            # SCAFFOLD clients also need global control c.
            if client_algorithm == "scaffold":
                content_dict["control"] = ArrayRecord(global_control)

            message = Message(
                content=RecordDict(content_dict),
                message_type="train",
                dst_node_id=node_id,
                group_id=str(server_round),
            )

            train_messages.append(message)

        train_replies = grid.send_and_receive(train_messages)

        client_state_dicts = []
        train_metrics = []
        train_num_examples = []
        client_control_deltas = []

        for reply in train_replies:
            state_dict = reply.content["arrays"].to_torch_state_dict()
            metrics = dict(reply.content["metrics"])

            client_state_dicts.append(state_dict)
            train_metrics.append(metrics)
            train_num_examples.append(int(metrics["num-examples"]))

            # For SCAFFOLD, receive delta_c_k.
            if client_algorithm == "scaffold":
                control_delta = reply.content["control_delta"].to_torch_state_dict()
                client_control_deltas.append(control_delta)

        # Model aggregation remains FedAvg-style for all methods.
        global_state_dict = fedavg(
            state_dicts=client_state_dicts,
            num_examples=train_num_examples,
        )

        # Correct global control update for SCAFFOLD.
        if client_algorithm == "scaffold":
            global_control = update_global_control(
                global_control=global_control,
                client_control_deltas=client_control_deltas,
            )

        aggregated_train_metrics = aggregate_metrics(
            metrics=train_metrics,
            num_examples=train_num_examples,
        )

        print(f"Train metrics: {aggregated_train_metrics}")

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

    print("REACHED JSON SAVE BLOCK")

    project_root = Path("/home/haider/dfl-labs/tp2/quickstart-pytorch")
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Results dir: {results_dir}")

    output_file = results_dir / f"{context.run_id}.json"

    with output_file.open("w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved results to {output_file}")

    if context.run_config["save-model"]:
        torch.save(global_state_dict, project_root / "final_model.pt")
        print("Saved final model to final_model.pt")