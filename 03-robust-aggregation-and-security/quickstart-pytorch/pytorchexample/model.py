from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


class CustomFashionModel(nn.Module):
    """CNN model for FashionMNIST used for FedAvg, FedProx, FedSGD and SCAFFOLD."""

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
        """Forward pass."""
        return self.net(x)

    def train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        data_poisoning: bool = False,
    ) -> Tuple[float, float]:
        """
        Train one local epoch.

        For TP3, data poisoning is implemented here.
        If data_poisoning=True, labels are flipped before loss calculation.

        Example:
            label 0 becomes 1
            label 1 becomes 2
            ...
            label 9 becomes 0
        """

        self.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            # Keep original labels for reporting local accuracy.
            original_y = y.clone()

            # Data poisoning: only labels are modified.
            # Images remain unchanged.
            if data_poisoning:
                y = (y + 1) % 10

            optimizer.zero_grad()
            outputs = self(x)
            loss = criterion(outputs, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)

            predictions = outputs.argmax(dim=1)

            # Accuracy is measured against original labels to show attack damage.
            correct += (predictions == original_y).sum().item()
            total += original_y.size(0)

        return total_loss / total, correct / total
    def train_scaffold(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        global_control: Dict[str, torch.Tensor],
        local_control: Dict[str, torch.Tensor],
        learning_rate: float,
        local_epochs: int,
    ) -> Tuple[
        float,
        float,
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
    ]:
        """
        Train using SCAFFOLD.

        SCAFFOLD correction:
            grad <- grad - c_k + c

        Client returns:
            1. updated local control c_k_new, stored locally
            2. delta control c_k_new - c_k_old, sent to server
        """

        self.train()

        # Initial trainable parameters w_t before local training.
        wt = {
            name: param.detach().clone()
            for name, param in self.named_parameters()
        }

        total_loss = 0.0
        correct = 0
        total = 0
        total_steps = 0

        for _ in range(local_epochs):
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)

                optimizer.zero_grad()

                outputs = self(x)
                loss = criterion(outputs, y)

                # Compute normal gradients first.
                loss.backward()

                # Apply SCAFFOLD gradient correction.
                for name, param in self.named_parameters():
                    if param.grad is not None:
                        ck = local_control[name].to(device)
                        c = global_control[name].to(device)

                        param.grad = param.grad - ck + c

                optimizer.step()

                total_loss += loss.item() * y.size(0)
                predictions = outputs.argmax(dim=1)
                correct += (predictions == y).sum().item()
                total += y.size(0)
                total_steps += 1

        if total_steps == 0:
            raise RuntimeError("SCAFFOLD total_steps is zero.")

        # Final trainable parameters w_{t+1}.
        wt_plus_1 = {
            name: param.detach().clone()
            for name, param in self.named_parameters()
        }

        new_local_control = {}
        delta_local_control = {}

        for name in wt.keys():
            old_ck = local_control[name].to(device)
            c = global_control[name].to(device)

            # SCAFFOLD local control update:
            # c_k_new = c_k_old - c + (w_t - w_{t+1}) / (eta * T)
            new_ck = (
                old_ck
                - c
                + (wt[name].to(device) - wt_plus_1[name].to(device))
                / (learning_rate * total_steps)
            )

            new_local_control[name] = new_ck.detach().cpu()

            # Server needs delta_c_k, not the full c_k_new.
            delta_local_control[name] = (
                new_ck - old_ck
            ).detach().cpu()

        return (
            total_loss / total,
            correct / total,
            new_local_control,
            delta_local_control,
        )

    def train_one_step(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> Tuple[float, float]:
        """Train using exactly one mini-batch for FedSGD."""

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
        """Evaluate model on validation/test data."""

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

        return total_loss / total, correct / total

    def get_model_parameters(self) -> List[np.ndarray]:
        """Export model parameters as NumPy arrays."""

        return [
            tensor.cpu().numpy()
            for _, tensor in self.state_dict().items()
        ]

    def set_model_parameters(self, params: List[np.ndarray]) -> None:
        """Load model parameters from NumPy arrays."""

        state_dict = self.state_dict()

        new_state_dict = OrderedDict(
            {
                key: torch.tensor(value)
                for key, value in zip(state_dict.keys(), params)
            }
        )

        self.load_state_dict(new_state_dict, strict=True)