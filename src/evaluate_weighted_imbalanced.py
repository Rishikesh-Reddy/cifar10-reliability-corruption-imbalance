import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse

from sklearn.metrics import (
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from data import get_dataloaders
from models import BaselineCNN


CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


def main(seed):
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Using device:", device)

    _, test_loader = get_dataloaders(
        batch_size=128,
        num_workers=0
    )

    model = BaselineCNN().to(device)

    model.load_state_dict(
        torch.load(
            f"results/baseline_cnn_imbalanced_weighted_seed{seed}.pth",
            map_location=device
        )
    )

    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1).cpu()

            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.numpy())

    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)

    accuracy = (
        100
        * (all_predictions == all_labels).mean()
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro"
    )

    print()
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print(f"Macro F1: {macro_f1:.4f}")
    print()
    print("Per-Class Accuracy")

    for class_id, class_name in enumerate(CLASSES):
        mask = all_labels == class_id

        class_accuracy = (
            100
            * (
                all_predictions[mask]
                == all_labels[mask]
            ).mean()
        )

        print(
            f"{class_name}: "
            f"{class_accuracy:.2f}%"
        )

    cm = confusion_matrix(
        all_labels,
        all_predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    display.plot(
        ax=ax,
        xticks_rotation=45
    )

    plt.title(
        "Weighted Imbalanced CNN Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        f"results/confusion_matrix_imbalanced_weighted_seed{seed}.png",
        dpi=300,
        bbox_inches="tight"
    )

    print()
    print(
        f"Saved confusion matrix to "
        f"results/confusion_matrix_imbalanced_weighted_seed{seed}.png"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    main(args.seed)