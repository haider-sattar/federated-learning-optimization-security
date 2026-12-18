"""ServerApp for TP3: FedAvg, FedMedian, and Krum under poisoning attacks."""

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
    """Randomly sample clients for one federated training/evaluation round."""

    num_available = len(node_ids)
    num_sampled = max(1, int(fraction * num_available))

    return global_rng.sample(node_ids, num_sampled)


def fedavg(
    state_dicts: List[Dict[str, torch.Tensor]],
    num_examples: List[int],
) -> Dict[str, torch.Tensor]:
    """
    Weighted FedAvg aggregation.

    Each client contributes according to its local dataset size.
    This is the baseline aggregation method and is vulnerable to poisoning.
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


def fedmedian(
    state_dicts: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """
    Coordinate-wise FedMedian aggregation.

    Instead of averaging client parameters, we take the median value for every
    coordinate of every tensor.

    This is more robust to extreme malicious updates than FedAvg.
    """

    aggregated_state_dict = {}

    for key in state_dicts[0].keys():
        stacked = torch.stack(
            [client_state_dict[key].float() for client_state_dict in state_dicts],
            dim=0,
        )

        median_values, _ = torch.median(stacked, dim=0)
        aggregated_state_dict[key] = median_values

    return aggregated_state_dict


def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Flatten one client's full model parameters into a single vector.

    Krum needs flat vectors to compute Euclidean distances between updates.
    """

    return torch.cat(
        [
            tensor.float().reshape(-1)
            for tensor in state_dict.values()
        ]
    )


def krum(
    state_dicts: List[Dict[str, torch.Tensor]],
    f: int,
) -> Dict[str, torch.Tensor]:
    """
    Krum robust aggregation.

    Krum selects the client update that is closest to the majority of other
    updates. It does not average; it returns one selected client model.

    f = expected number of malicious clients.
    Requirement:
        n > 2f + 2
    """

    n = len(state_dicts)

    if n <= 2 * f + 2:
        raise ValueError(
            f"Krum requires n > 2f + 2, but got n={n}, f={f}."
        )

    vectors = [flatten_state_dict(state_dict) for state_dict in state_dicts]

    scores = []

    for i in range(n):
        distances = []

        for j in range(n):
            if i == j:
                continue

            distance = torch.norm(vectors[i] - vectors[j], p=2).item() ** 2
            distances.append(distance)

        distances.sort()

        # Sum distances to n - f - 2 closest neighbors.
        num_neighbors = n - f - 2
        score = sum(distances[:num_neighbors])
        scores.append(score)

    selected_index = int(torch.argmin(torch.tensor(scores)).item())

    return state_dicts[selected_index]


def aggregate_model(
    strategy: str,
    state_dicts: List[Dict[str, torch.Tensor]],
    num_examples: List[int],
    krum_f: int,
) -> Dict[str, torch.Tensor]:
    """Select the aggregation method based on the TP3 strategy config."""

    if strategy == "fedavg":
        return fedavg(
            state_dicts=state_dicts,
            num_examples=num_examples,
        )

    if strategy == "fedmedian":
        return fedmedian(state_dicts=state_dicts)

    if strategy == "krum":
        return krum(
            state_dicts=state_dicts,
            f=krum_f,
        )

    raise ValueError(f"Unknown strategy: {strategy}")


def aggregate_metrics(
    metrics: List[Dict[str, float]],
    num_examples: List[int],
) -> Dict[str, float]:
    """Weighted average of client-side metrics."""

    total_examples = sum(num_examples)
    aggregated = {}

    for key in metrics[0].keys():
        if key in ["num-examples", "is_malicious"]:
            continue

        aggregated[key] = sum(
            metric[key] * n_examples / total_examples
            for metric, n_examples in zip(metrics, num_examples)
        )

    return aggregated


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main TP3 server loop."""

    print("=== TP3 CUSTOM SERVER_APP IS RUNNING ===")

    num_rounds = int(context.run_config["num-server-rounds"])
    fraction_train = float(context.run_config["fraction-train"])
    fraction_evaluate = float(context.run_config["fraction-evaluate"])
    learning_rate = float(context.run_config["learning-rate"])
    seed = int(context.run_config.get("seed", 42))

    strategy = str(context.run_config["strategy"]).lower()
    attack_type = str(context.run_config["attack-type"]).lower()
    malicious_ratio = float(context.run_config["malicious-ratio"])
    krum_f = int(context.run_config["krum-f"])
    output_dir = str(context.run_config["output-dir"])

    rng = random.Random(seed)

    global_model = CustomFashionModel()
    global_state_dict = global_model.state_dict()

    results = []

    node_ids = list(grid.get_node_ids())
    print(f"Available clients: {node_ids}")
    print(f"Strategy: {strategy}")
    print(f"Attack type: {attack_type}")
    print(f"Malicious ratio: {malicious_ratio}")
    print(f"Krum f: {krum_f}")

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
            content = RecordDict(
                {
                    "arrays": ArrayRecord(global_state_dict),
                    "config": ConfigRecord(
                        {
                            "lr": learning_rate,
                        }
                    ),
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
        malicious_clients_in_round = 0

        for reply in train_replies:
            state_dict = reply.content["arrays"].to_torch_state_dict()
            metrics = dict(reply.content["metrics"])

            client_state_dicts.append(state_dict)
            train_metrics.append(metrics)
            train_num_examples.append(int(metrics["num-examples"]))
            malicious_clients_in_round += int(metrics.get("is_malicious", 0))

        global_state_dict = aggregate_model(
            strategy=strategy,
            state_dicts=client_state_dicts,
            num_examples=train_num_examples,
            krum_f=krum_f,
        )

        aggregated_train_metrics = aggregate_metrics(
            metrics=train_metrics,
            num_examples=train_num_examples,
        )

        print(f"Train metrics: {aggregated_train_metrics}")
        print(f"Malicious clients in round: {malicious_clients_in_round}")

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
            "strategy": strategy,
            "attack_type": attack_type,
            "malicious_ratio": malicious_ratio,
            "krum_f": krum_f,
            "num_train_clients": len(train_node_ids),
            "num_eval_clients": len(eval_node_ids),
            "num_malicious_clients": malicious_clients_in_round,
            "train_loss": aggregated_train_metrics.get("train_loss"),
            "train_acc": aggregated_train_metrics.get("train_acc"),
            "fed_eval_loss": aggregated_eval_metrics.get("eval_loss"),
            "fed_eval_acc": aggregated_eval_metrics.get("eval_acc"),
        }

        results.append(round_result)

    print("REACHED JSON SAVE BLOCK")

    project_root = Path(__file__).resolve().parents[1]
    results_dir = Path.cwd() / "results"
    results_dir.mkdir(exist_ok=True)

    output_file = results_dir / f"{context.run_id}.json"

    with output_file.open("w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved results to {output_file}")

    if context.run_config["save-model"]:
        torch.save(global_state_dict, project_root / "final_model.pt")
        print("Saved final model to final_model.pt")