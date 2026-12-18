"""ClientApp for TP2 Federated Learning simulation using Flower + PyTorch."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.data import load_client_data
from pytorchexample.model import CustomFashionModel


app = ClientApp()


def zeros_like_named_parameters(model: CustomFashionModel):
    """Create zero SCAFFOLD controls for trainable parameters only."""

    return {
        name: torch.zeros_like(param.detach().cpu())
        for name, param in model.named_parameters()
    }


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train one virtual client."""

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = CustomFashionModel().to(device)

    # Receive and load global model.
    received_state_dict = msg.content["arrays"].to_torch_state_dict()
    model.load_state_dict(received_state_dict, strict=True)

    # FedProx needs original global parameters.
    global_params = [
        param.detach().clone()
        for param in model.parameters()
    ]

    partition_id = int(context.node_config["partition-id"])

    batch_size = int(context.run_config["batch-size"])
    local_epochs = int(context.run_config["local-epochs"])
    learning_rate = float(msg.content["config"]["lr"])
    fedprox_mu = float(msg.content["config"]["fedprox_mu"])
    data_dir = str(context.run_config["data-dir"])

    client_optimizer = str(context.run_config["client-optimizer"]).lower()
    client_algorithm = str(context.run_config["client-algorithm"]).lower()

    train_loader, _ = load_client_data(
        cid=partition_id,
        data_dir=data_dir,
        batch_size=batch_size,
    )

    criterion = torch.nn.CrossEntropyLoss()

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

    updated_local_control = None
    delta_local_control = None

    if client_algorithm in ["fedavg", "fedprox"]:
        total_loss = 0.0
        total_acc = 0.0

        for _ in range(local_epochs):
            train_loss, train_acc = model.train_epoch(
                train_loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                global_params=global_params if client_algorithm == "fedprox" else None,
                fedprox_mu=fedprox_mu if client_algorithm == "fedprox" else 0.0,
            )

            total_loss += train_loss
            total_acc += train_acc

        avg_train_loss = total_loss / local_epochs
        avg_train_acc = total_acc / local_epochs

    elif client_algorithm == "fedsgd":
        avg_train_loss, avg_train_acc = model.train_one_step(
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

    elif client_algorithm == "scaffold":
        # Receive global control variate c from server.
        global_control = msg.content["control"].to_torch_state_dict()

        # Store local control c_k in Flower client state.
        state_key = "scaffold_local_control"

        if state_key in context.state:
            local_control = context.state[state_key].to_torch_state_dict()
        else:
            local_control = zeros_like_named_parameters(model)

        (
            avg_train_loss,
            avg_train_acc,
            updated_local_control,
            delta_local_control,
        ) = model.train_scaffold(
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            global_control=global_control,
            local_control=local_control,
            learning_rate=learning_rate,
            local_epochs=local_epochs,
        )

        # Store full updated local control c_k_new locally.
        context.state[state_key] = ArrayRecord(updated_local_control)

    else:
        raise ValueError(f"Unknown client algorithm: {client_algorithm}")

    model_record = ArrayRecord(model.state_dict())

    metrics = {
        "train_loss": avg_train_loss,
        "train_acc": avg_train_acc,
        "num-examples": len(train_loader.dataset),
    }

    content_dict = {
        "arrays": model_record,
        "metrics": MetricRecord(metrics),
    }

    # Send only delta_c_k to server, not full c_k_new.
    if client_algorithm == "scaffold":
        content_dict["control_delta"] = ArrayRecord(delta_local_control)

    content = RecordDict(content_dict)

    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate global model on one client's validation data."""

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