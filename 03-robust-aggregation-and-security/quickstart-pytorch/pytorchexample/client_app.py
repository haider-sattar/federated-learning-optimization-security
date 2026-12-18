"""ClientApp for TP3: poisoning attacks in Federated Learning."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.data import load_client_data
from pytorchexample.model import CustomFashionModel


app = ClientApp()


def is_malicious_client(partition_id: int, num_clients: int, malicious_ratio: float) -> bool:
    """
    Decide whether a client is malicious.

    We use a deterministic rule: first N clients are malicious.
    Example:
        num_clients = 50
        malicious_ratio = 0.25
        malicious clients = clients 0 to 11
    """

    num_malicious = int(num_clients * malicious_ratio)
    return partition_id < num_malicious


def poison_model_parameters(
    state_dict: dict[str, torch.Tensor],
    scale: float,
) -> dict[str, torch.Tensor]:
    """
    Model poisoning attack.

    The client trains normally, but before sending parameters to the server,
    it multiplies trainable model weights by a large factor.

    This makes the malicious update dominate FedAvg.
    """

    poisoned_state_dict = {}

    for key, value in state_dict.items():
        if torch.is_floating_point(value):
            poisoned_state_dict[key] = value * scale
        else:
            poisoned_state_dict[key] = value

    return poisoned_state_dict


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train one virtual client for TP3 attack simulation."""

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = CustomFashionModel().to(device)

    # Load global model sent by server.
    received_state_dict = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(received_state_dict, strict=True)

    partition_id = int(context.node_config["partition-id"])

    batch_size = int(context.run_config["batch-size"])
    local_epochs = int(context.run_config["local-epochs"])
    learning_rate = float(msg.content["config"]["lr"])
    data_dir = str(context.run_config["data-dir"])

    num_clients = int(context.run_config["num-clients"])
    malicious_ratio = float(context.run_config["malicious-ratio"])
    attack_type = str(context.run_config["attack-type"]).lower()
    model_poison_scale = float(context.run_config["model-poison-scale"])
    client_optimizer = str(context.run_config["client-optimizer"]).lower()

    malicious = is_malicious_client(
        partition_id=partition_id,
        num_clients=num_clients,
        malicious_ratio=malicious_ratio,
    )

    train_loader, _ = load_client_data(
        cid=partition_id,
        data_dir=data_dir,
        batch_size=batch_size,
    )

    criterion = torch.nn.CrossEntropyLoss()

    if client_optimizer == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    elif client_optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    else:
        raise ValueError(f"Unknown client optimizer: {client_optimizer}")

    total_loss = 0.0
    total_acc = 0.0

    # Data poisoning happens during local training.
    use_data_poisoning = malicious and attack_type == "data"

    for _ in range(local_epochs):
        train_loss, train_acc = model.train_epoch(
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            data_poisoning=use_data_poisoning,
        )

        total_loss += train_loss
        total_acc += train_acc

    avg_train_loss = total_loss / local_epochs
    avg_train_acc = total_acc / local_epochs

    state_dict = model.state_dict()

    # Model poisoning happens after local training, before sending update.
    if malicious and attack_type == "model":
        state_dict = poison_model_parameters(
            state_dict=state_dict,
            scale=model_poison_scale,
        )

    model_record = ArrayRecord(state_dict)

    metrics = {
        "train_loss": avg_train_loss,
        "train_acc": avg_train_acc,
        "num-examples": len(train_loader.dataset),
        "is_malicious": int(malicious),
    }

    content = RecordDict(
        {
            "arrays": model_record,
            "metrics": MetricRecord(metrics),
        }
    )

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the global model on one client's validation data."""

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = CustomFashionModel().to(device)

    received_state_dict = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(received_state_dict, strict=True)

    partition_id = int(context.node_config["partition-id"])
    batch_size = int(context.run_config["batch-size"])
    data_dir = str(context.run_config["data-dir"])

    _, val_loader = load_client_data(
        cid=partition_id,
        data_dir=data_dir,
        batch_size=batch_size,
    )

    criterion = torch.nn.CrossEntropyLoss()

    eval_loss, eval_acc = model.test_epoch(
        test_loader=val_loader,
        criterion=criterion,
        device=device,
    )

    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(val_loader.dataset),
    }

    content = RecordDict({"metrics": MetricRecord(metrics)})

    return Message(content=content, reply_to=msg)