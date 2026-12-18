from __future__ import annotations

from collections import OrderedDict
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


class CustomFashionModel(nn.Module):
    """
    CNN model for FashionMNIST.

    This class also contains helper methods needed in Federated Learning:
    - local training
    - local evaluation
    - exporting model weights
    - loading received model weights
    """

    def __init__(self) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run one forward pass."""
        return self.net(x)

    def train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> Tuple[float, float]:
        """Train the model for one local epoch."""

        self.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            outputs = self(x)
            loss = criterion(outputs, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == y).sum().item()
            total += y.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total

        return avg_loss, accuracy
    def train_one_step(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> Tuple[float, float]:
        """
        Train the model using exactly one mini-batch.

        This is used for FedSGD:
        - take one random batch
        - forward pass
        - compute loss
        - backward pass
        - one optimizer step
        """

        self.train()

        x, y = next(iter(train_loader))

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        outputs = self(x)
        loss = criterion(outputs, y)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)
        accuracy = (predictions == y).sum().item() / y.size(0)

        return loss.item(), accuracy

    @torch.no_grad()
    def test_epoch(
        self,
        test_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> Tuple[float, float]:
        """Evaluate the model on validation/test data."""

        self.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            outputs = self(x)
            loss = criterion(outputs, y)

            total_loss += loss.item() * y.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == y).sum().item()
            total += y.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    def get_model_parameters(self) -> List[np.ndarray]:
        """
        Export model parameters as NumPy arrays.

        Flower sends model weights as arrays, so we convert PyTorch tensors
        into NumPy arrays.
        """

        return [
            tensor.cpu().numpy()
            for _, tensor in self.state_dict().items()
        ]

    def set_model_parameters(self, params: List[np.ndarray]) -> None:
        """
        Load model parameters received from the server.

        The order must match get_model_parameters().
        """

        state_dict = self.state_dict()

        new_state_dict = OrderedDict(
            {
                key: torch.tensor(value)
                for key, value in zip(state_dict.keys(), params)
            }
        )

        self.load_state_dict(new_state_dict, strict=True)
