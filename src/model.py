from __future__ import annotations

from typing import List, Tuple
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import models

from src.config import (
    CLASS_NAMES,
    DEVICE,
    OUTPUT_DIR,
    NUM_EPOCHS,
    LEARNING_RATE,
)

def build_model(num_classes: int = len(CLASS_NAMES)) -> nn.Module:
    model = models.resnet18(
        weights=models.ResNet18_Weights.IMAGENET1K_V1
    )

    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Fine-tune only layer4 and the classification head
    for param in model.layer4.parameters():
        param.requires_grad = True

    for param in model.fc.parameters():
        param.requires_grad = True

    return model.to(DEVICE)


def set_train_mode(model: nn.Module) -> None:
    """Keep frozen BatchNorm layers in evaluation mode."""
    model.train()

    frozen_blocks = [
        model.conv1,
        model.bn1,
        model.layer1,
        model.layer2,
        model.layer3,
    ]

    for block in frozen_blocks:
        block.eval()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    set_train_mode(model)

    running_loss = 0.0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total += labels.size(0)

    return running_loss / total


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()

    targets = []
    predictions = []
    probabilities = []

    for images, labels in loader:
        images = images.to(DEVICE)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)

        targets.append(labels.cpu())
        predictions.append(probs.argmax(dim=1).cpu())
        probabilities.append(probs.cpu())

    return (
        torch.cat(targets).numpy(),
        torch.cat(predictions).numpy(),
        torch.cat(probabilities).numpy(),
    )


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> dict:
    model.eval()

    running_loss = 0.0
    targets = []
    predictions = []
    probabilities = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            running_loss += loss.item() * images.size(0)
            targets.extend(labels.cpu().tolist())
            predictions.extend(probs.argmax(dim=1).cpu().tolist())
            probabilities.extend(probs.cpu().numpy())

    return {
        "loss": running_loss / len(loader.dataset),
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets, predictions,
            average="macro",
            zero_division=0,
        ),
        "y_true": np.array(targets),
        "y_pred": np.array(predictions),
        "probabilities": np.array(probabilities),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = NUM_EPOCHS,
    lr: float = LEARNING_RATE,
    checkpoint_path: str | Path | None = None,) -> tuple[nn.Module, pd.DataFrame]:

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_path is None:
        checkpoint_path = output_dir / "resnet18_brain_mri.pt"
    else:
        checkpoint_path = Path(checkpoint_path)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
    )

    best_f1 = -1.0
    best_state = None
    history = []

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        print(f"\nEpoch {epoch}/{epochs} started...", flush=True)

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_results = evaluate_model(
            model, val_loader, criterion
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_results["loss"],
            "val_acc": val_results["accuracy"],
            "val_macro_f1": val_results["macro_f1"],
        })

        epoch_time = time.time() - start_time

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_results['loss']:.4f} | "
            f"val acc: {val_results['accuracy']:.4f} | "
            f"val macro-F1: {val_results['macro_f1']:.4f} | "
            f"time: {epoch_time:.1f}s",
            flush=True,
        )

        if val_results["macro_f1"] > best_f1:
            best_f1 = val_results["macro_f1"]

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            torch.save(best_state, checkpoint_path)

    # Restore the best model, not just the final epoch
    if best_state is not None:
        model.load_state_dict(best_state)

    history_df = pd.DataFrame(history)
    history_df.to_csv(
        output_dir / "training_history.csv",
        index=False,
    )

    elapsed = (time.time() - start_time) / 60

    print(f"\nTraining completed in {elapsed:.1f} minutes.")
    print(f"Best validation macro-F1: {best_f1:.4f}")
    print(f"Best checkpoint saved to: {checkpoint_path}")

    return model, history_df