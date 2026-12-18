from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms


def generate_distributed_datasets(k: int, alpha: float, save_dir: str) -> None:
    """
    Generate non-IID FashionMNIST partitions for k clients using a Dirichlet distribution.

    alpha controls data heterogeneity:
    - large alpha, e.g. 100: almost IID
    - medium alpha, e.g. 1: moderately non-IID
    - small alpha, e.g. 0.01: highly non-IID

    The function also guarantees that every client receives at least one sample.
    This is important for very small alpha values, where Dirichlet sampling can
    otherwise create empty clients.
    """

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    transform = transforms.ToTensor()

    dataset = datasets.FashionMNIST(
        root="./dataset",
        train=True,
        download=True,
        transform=transform,
    )

    targets = np.array(dataset.targets)
    num_classes = 10

    # client_indices[cid] will contain the dataset indices assigned to client cid.
    client_indices = [[] for _ in range(k)]

    # Fixed seed keeps the same alpha split reproducible across FedAvg/FedProx/SCAFFOLD.
    rng = np.random.default_rng(seed=42)

    # Partition each class separately among clients.
    # This creates label-distribution skew when alpha is small.
    for class_id in range(num_classes):
        class_indices = np.where(targets == class_id)[0]
        rng.shuffle(class_indices)

        # Dirichlet gives a probability distribution over clients for this class.
        proportions = rng.dirichlet(alpha * np.ones(k))

        # Convert proportions to split points.
        split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
        splits = np.split(class_indices, split_points)

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    # Very small alpha, e.g. 0.01, can produce empty clients.
    # Move one sample from the largest client to each empty client.
    empty_clients = [
        client_id
        for client_id in range(k)
        if len(client_indices[client_id]) == 0
    ]

    for empty_client_id in empty_clients:
        donor_client_id = max(
            range(k),
            key=lambda client_id: len(client_indices[client_id]),
        )

        if len(client_indices[donor_client_id]) <= 1:
            raise RuntimeError(
                "Cannot fix empty clients because no donor client has enough samples."
            )

        moved_index = client_indices[donor_client_id].pop()
        client_indices[empty_client_id].append(moved_index)

    client_sample_counts = [
        len(client_indices[client_id])
        for client_id in range(k)
    ]

    print(f"Client sample counts: {client_sample_counts}")
    print(f"Minimum client samples: {min(client_sample_counts)}")
    print(f"Maximum client samples: {max(client_sample_counts)}")

    # Save one .pt file per client.
    for client_id in range(k):
        indices = client_indices[client_id]
        rng.shuffle(indices)

        if len(indices) == 0:
            raise RuntimeError(f"Client {client_id} has zero samples.")

        x_data = []
        y_data = []

        for idx in indices:
            x, y = dataset[idx]
            x_data.append(x)
            y_data.append(y)

        x_tensor = torch.stack(x_data)
        y_tensor = torch.tensor(y_data, dtype=torch.long)

        torch.save(
            {"x": x_tensor, "y": y_tensor},
            save_path / f"client_{client_id}.pt",
        )

        print(f"Saved client_{client_id}.pt with {len(y_tensor)} samples")


def load_client_data(
    cid: int,
    data_dir: str,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load one client's dataset and return train/validation dataloaders.
    """

    file_path = Path(data_dir) / f"client_{cid}.pt"

    data = torch.load(file_path)
    dataset = TensorDataset(data["x"], data["y"])

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    # If a client has only one sample, random_split would create an empty train set.
    # Keep the single sample in the training set and use the same sample for validation.
    if train_size == 0:
        train_dataset = dataset
        val_dataset = dataset
    elif val_size == 0:
        train_dataset = dataset
        val_dataset = dataset
    else:
        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, val_loader