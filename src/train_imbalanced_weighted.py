import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from models import BaselineCNN
from data import get_imbalanced_dataloader, get_dataloaders
from train import evaluate
from utils import set_seed


def train_weighted_imbalanced(
    epochs=10,
    batch_size=128,
    lr=0.001,
    num_workers=0,
    seed=42,
):
    set_seed(seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    train_loader = get_imbalanced_dataloader(
        batch_size=batch_size,
        num_workers=num_workers
    )

    _, test_loader = get_dataloaders(
        batch_size=batch_size,
        num_workers=num_workers
    )

    model = BaselineCNN().to(device)

    # Original imbalanced training counts:
    # classes 0-4: 5000 samples
    # classes 5-9: 1000 samples
    #
    # Inverse-frequency class weights:
    # total / (num_classes * class_count)
    class_weights = torch.tensor(
        [
            0.6, 0.6, 0.6, 0.6, 0.6,
            3.0, 3.0, 3.0, 3.0, 3.0,
        ],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
    )

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()
            optimizer.step()

            running_loss += (
                loss.item()
                * images.size(0)
            )

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

        train_loss = (
            running_loss / total
        )

        train_acc = (
            100.0 * correct / total
        )

        test_loss, test_acc = evaluate(
            model,
            test_loader,
            device,
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_acc:.2f}%"
        )

    save_path = (
        f"results/"
        f"baseline_cnn_imbalanced_weighted_seed{seed}.pth"
    )

    torch.save(
        model.state_dict(),
        save_path,
    )

    print(
        f"Model saved to {save_path}"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    train_weighted_imbalanced(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        seed=args.seed,
    )