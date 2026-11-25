import torch
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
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
    "truck",
]

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


def normalize(image):
    return (image - MEAN) / STD


def add_noise(image, std=0.10):
    noise = torch.randn_like(image) * std
    return torch.clamp(image + noise, 0.0, 1.0)


def predict(model, image, device):
    x = normalize(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x)
        pred = output.argmax(dim=1).item()

    return pred


def main():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=False,
        transform=transforms.ToTensor(),
    )

    model = BaselineCNN().to(device)

    model.load_state_dict(
        torch.load(
            "results/baseline_cnn.pth",
            map_location=device,
        )
    )

    model.eval()

    examples = []

    # Find examples that are correct when clean
    # but become incorrect after Gaussian noise.
    for image, label in dataset:
        clean_pred = predict(model, image, device)

        if clean_pred != label:
            continue

        noisy_image = add_noise(image, std=0.10)
        noisy_pred = predict(model, noisy_image, device)

        if noisy_pred != label:
            examples.append(
                (
                    image,
                    noisy_image,
                    label,
                    clean_pred,
                    noisy_pred,
                )
            )

        if len(examples) == 6:
            break

    fig, axes = plt.subplots(
        len(examples),
        2,
        figsize=(6, 10),
    )

    for i, (
        clean_image,
        noisy_image,
        label,
        clean_pred,
        noisy_pred,
    ) in enumerate(examples):

        axes[i, 0].imshow(
            clean_image.permute(1, 2, 0)
        )

        axes[i, 0].set_title(
            f"Clean\nTrue: {CLASSES[label]} | Pred: {CLASSES[clean_pred]}",
            fontsize=8,
        )

        axes[i, 0].axis("off")

        axes[i, 1].imshow(
            noisy_image.permute(1, 2, 0)
        )

        axes[i, 1].set_title(
            f"Noise std=0.10\nTrue: {CLASSES[label]} | Pred: {CLASSES[noisy_pred]}",
            fontsize=8,
        )

        axes[i, 1].axis("off")

    plt.tight_layout()

    plt.savefig(
        "results/qualitative_noise_failures.png",
        dpi=300,
        bbox_inches="tight",
    )

    print(
        "Saved qualitative examples to "
        "results/qualitative_noise_failures.png"
    )


if __name__ == "__main__":
    main()