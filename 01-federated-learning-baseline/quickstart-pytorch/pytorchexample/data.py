from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms


def generate_distributed_datasets(k: int, alpha: float, save_dir: str) -> None:
    """
    Generate non-IID FashionMNIST partitions for k clients using Dirichlet distribution.

    k:
        Number of clients.

    alpha:
        Dirichlet parameter.
        Small alpha = highly non-IID.
        Large alpha = closer to IID.

    save_dir:
        Folder where client_0.pt, client_1.pt, ... will be saved.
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

    client_indices = [[] for _ in range(k)]
    rng = np.random.default_rng(seed=42)

    # Partition each class separately among clients
    for class_id in range(num_classes):
        class_indices = np.where(targets == class_id)[0]
        rng.shuffle(class_indices)

        # Dirichlet gives proportions for this class across clients
        proportions = rng.dirichlet(alpha * np.ones(k))

        # Convert proportions into split sizes
        split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
        splits = np.split(class_indices, split_points)

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    # Save one .pt file per client
    for client_id in range(k):
        indices = client_indices[client_id]
        rng.shuffle(indices)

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

    cid:
        Client ID / partition ID.

    data_dir:
        Folder containing client_X.pt files.

    batch_size:
        Mini-batch size used during local training.
    """

    file_path = Path(data_dir) / f"client_{cid}.pt"

    data = torch.load(file_path)
    dataset = TensorDataset(data["x"], data["y"])

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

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
