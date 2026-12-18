"""ClientApp for TP1 Federated Learning simulation using Flower + PyTorch."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.data import load_client_data
from pytorchexample.model import CustomFashionModel


# Create the Flower ClientApp.
# Flower will run this app for each virtual client in simulation mode.
app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """
    Train the model on one client's local dataset.

    This function is called when the server sends a "train" message.
    """

    # Select GPU if available, otherwise CPU.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Create a fresh local model.
    model = CustomFashionModel().to(device)

    # Receive global model weights from server.
    received_state_dict = msg.content["arrays"].to_torch_state_dict()

    # Load server weights into local model.
    model.load_state_dict(received_state_dict, strict=True)

    # Each virtual client has a partition-id.
    # This tells us which client_X.pt file this client should load.
    partition_id = int(context.node_config["partition-id"])

    # Read training settings from pyproject.toml.
    batch_size = int(context.run_config["batch-size"])
    local_epochs = int(context.run_config["local-epochs"])
    learning_rate = float(msg.content["config"]["lr"])
    data_dir = str(context.run_config["data-dir"])

    # Read Step 8 settings from pyproject.toml.
    client_optimizer = str(context.run_config["client-optimizer"]).lower()
    client_algorithm = str(context.run_config["client-algorithm"]).lower()

    # Load this client's private local data.
    train_loader, _ = load_client_data(
        cid=partition_id,
        data_dir=data_dir,
        batch_size=batch_size,
    )

    # Standard classification loss for 10-class FashionMNIST.
    criterion = torch.nn.CrossEntropyLoss()

    # Choose local optimizer.
    # FedAvg + Local SGD: client_optimizer = "sgd"
    # FedAvg + Local Adam: client_optimizer = "adam"
    if client_optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
        )
    elif client_optimizer == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
        )
    else:
        raise ValueError(f"Unknown client optimizer: {client_optimizer}")

    # Choose local training algorithm.
    if client_algorithm == "fedavg":
        # FedAvg: train for local_epochs over local mini-batches.
        total_loss = 0.0
        total_acc = 0.0

        for _ in range(local_epochs):
            train_loss, train_acc = model.train_epoch(
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
            )

            total_loss += train_loss
            total_acc += train_acc

        avg_train_loss = total_loss / local_epochs
        avg_train_acc = total_acc / local_epochs

    elif client_algorithm == "fedsgd":
        # FedSGD: exactly one optimizer step on one random mini-batch.
        avg_train_loss, avg_train_acc = model.train_one_step(
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

    else:
        raise ValueError(f"Unknown client algorithm: {client_algorithm}")

    # Convert updated model weights into Flower ArrayRecord.
    model_record = ArrayRecord(model.state_dict())

    # Metrics returned to server for logging/aggregation.
    metrics = {
        "train_loss": avg_train_loss,
        "train_acc": avg_train_acc,
        "num-examples": len(train_loader.dataset),
    }

    metric_record = MetricRecord(metrics)

    # Reply contains both updated weights and metrics.
    content = RecordDict(
        {
            "arrays": model_record,
            "metrics": metric_record,
        }
    )

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """
    Evaluate the global model on one client's validation data.

    This function is called when the server sends an "evaluate" message.
    """

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Create model and load global weights sent by server.
    model = CustomFashionModel().to(device)
    received_state_dict = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(received_state_dict, strict=True)

    # Get client partition id.
    partition_id = int(context.node_config["partition-id"])

    # Read config.
    batch_size = int(context.run_config["batch-size"])
    data_dir = str(context.run_config["data-dir"])

    # Load validation data for this client.
    _, val_loader = load_client_data(
        cid=partition_id,
        data_dir=data_dir,
        batch_size=batch_size,
    )

    criterion = torch.nn.CrossEntropyLoss()

    # Evaluate without updating weights.
    eval_loss, eval_acc = model.test_epoch(
        test_loader=val_loader,
        criterion=criterion,
        device=device,
    )

    # Evaluation reply contains only metrics, no updated weights.
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(val_loader.dataset),
    }

    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})

    return Message(content=content, reply_to=msg)