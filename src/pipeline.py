
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATA_DIR,
    OUTPUT_DIR,
    SEED,
)
from src.data import (
    MRIDataset,
    list_samples,
    make_transforms,
    set_seed,
    split_data,
)
from src.explainability import explain_image
from src.model import build_model, train_model, evaluate_model


def plot_class_distribution(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
) -> None:
    distribution = pd.DataFrame(
        {
            "Train": df_train["label"].value_counts(),
            "Validation": df_val["label"].value_counts(),
            "Test": df_test["label"].value_counts(),
        }
    ).reindex(range(len(CLASS_NAMES)), fill_value=0)

    distribution.index = CLASS_NAMES

    ax = distribution.plot(kind="bar", figsize=(8, 4), width=0.8)
    ax.set_title("Class Distribution Across Dataset Splits")
    ax.set_xlabel("MRI class")
    ax.set_ylabel("Number of images")
    ax.set_xticklabels(CLASS_NAMES, rotation=0)
    ax.legend(title="Dataset split")
    ax.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(container, fmt="%d")

    plt.tight_layout()
    plt.show()


def plot_sample_images(
    df: pd.DataFrame,
    rows: int = 4,
    cols: int = 4,
) -> None:
    fig, axes = plt.subplots(rows, cols, figsize=(8, 8))

    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_samples = df[
            df["label"] == class_idx
        ].sample(n=rows, random_state=SEED)

        for col, (_, sample) in enumerate(class_samples.iterrows()):
            image = Image.open(sample["path"]).convert("RGB")
            axes[class_idx, col].imshow(image)
            axes[class_idx, col].axis("off")

            if col == 0:
                axes[class_idx, col].set_ylabel(
                    class_name, fontsize=11
                )

    plt.suptitle("Representative MRI images by class", fontsize=14)
    plt.tight_layout()
    plt.show()


def evaluate_and_save_predictions(
    model: nn.Module,
    test_loader: DataLoader,
    df_test: pd.DataFrame,
) -> pd.DataFrame:
    criterion = nn.CrossEntropyLoss()
    results = evaluate_model(model, test_loader, criterion)

    targets = results["y_true"]
    pred = results["y_pred"]

    print(f"Test loss: {results['loss']:.4f}")
    print(f"Test accuracy: {results['accuracy']:.4f}")
    print(f"Test macro-F1: {results['macro_f1']:.4f}")

    print(
        classification_report(
            targets,
            pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        targets,
        pred,
        labels=list(range(len(CLASS_NAMES))),
    )

    print("Confusion matrix:")
    print(pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result_df = pd.DataFrame(
        {
            "file": [
                str(Path(path))
                for path in df_test["path"]
            ],
            "true_class": [
                CLASS_NAMES[label]
                for label in targets
            ],
            "pred_class": [
                CLASS_NAMES[p]
                for p in pred
            ],
            "correct": targets == pred,
        }
    )

    result_df.to_csv(
        OUTPUT_DIR / "pilot_classification_results.csv",
        index=False,
    )

    pd.DataFrame(
        cm, index=CLASS_NAMES, columns=CLASS_NAMES
    ).to_csv(OUTPUT_DIR / "test_confusion_matrix.csv")

    return result_df


def run_experiment() -> None:
    set_seed(SEED)

    train_transform, eval_transform = make_transforms()

    df_trainval = list_samples(DATA_DIR / "Training")
    df_test = list_samples(DATA_DIR / "Testing")

    if df_trainval.empty:
        raise ValueError(
            f"No training images were found in {DATA_DIR / 'Training'}"
        )

    if df_test.empty:
        raise ValueError(
            f"No test images were found in {DATA_DIR / 'Testing'}"
        )

    df_train, df_val, df_test = split_data(df_trainval, df_test)

    plot_class_distribution(df_train, df_val, df_test)

    train_dataset = MRIDataset(
        df_train, transform=train_transform
    )
    val_dataset = MRIDataset(
        df_val, transform=eval_transform
    )
    test_dataset = MRIDataset(
        df_test, transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    model = build_model()

    model, history = train_model(
        model,
        train_loader,
        val_loader,
    )

    print("\nTraining history:")
    print(history.tail())

    evaluate_and_save_predictions(
        model, test_loader, df_test
    )

    sample_path = df_test.iloc[0]["path"]

    heatmap = explain_image(
        model,
        sample_path,
        eval_transform,
        method_name="GradCAM",
    )

    print("Sample Grad-CAM shape:", heatmap.shape)
    print("Pipeline finished successfully.")


if __name__ == "__main__":
    run_experiment()
