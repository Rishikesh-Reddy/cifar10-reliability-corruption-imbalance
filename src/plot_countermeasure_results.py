import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def main():
    classes = [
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

    # Mean per-class accuracy across seeds 42, 123, 2026
    ordinary = [
        86.57,
        90.37,
        66.17,
        77.17,
        80.67,
        17.03,
        60.83,
        49.33,
        55.53,
        64.00,
    ]

    weighted = [
        78.77,
        88.07,
        52.13,
        45.77,
        46.13,
        60.00,
        79.80,
        72.97,
        76.63,
        73.17,
    ]

    df = pd.DataFrame({
        "class": classes,
        "ordinary_imbalanced_mean": ordinary,
        "weighted_imbalanced_mean": weighted,
    })

    df.to_csv(
        "results/countermeasure_per_class.csv",
        index=False
    )

    summary = pd.DataFrame([
        {
            "model": "Ordinary Imbalanced CNN",
            "mean_accuracy": 64.77,
            "std_accuracy": 0.71,
            "mean_macro_f1": 0.6396,
        },
        {
            "model": "Weighted Imbalanced CNN",
            "mean_accuracy": 67.34,
            "std_accuracy": 0.10,
            "mean_macro_f1": 0.6708,
        },
    ])

    summary.to_csv(
        "results/countermeasure_summary.csv",
        index=False
    )

    x = np.arange(len(classes))
    width = 0.38

    plt.figure(figsize=(11, 5))

    plt.bar(
        x - width / 2,
        ordinary,
        width,
        label="Ordinary Imbalanced"
    )

    plt.bar(
        x + width / 2,
        weighted,
        width,
        label="Weighted Imbalanced"
    )

    plt.xticks(
        x,
        classes,
        rotation=45,
        ha="right"
    )

    plt.ylabel("Mean Per-Class Accuracy (%)")
    plt.xlabel("CIFAR-10 Class")
    plt.title(
        "Effect of Class-Weighted Loss Under Imbalanced Training"
    )

    plt.ylim(0, 100)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "results/countermeasure_per_class.png",
        dpi=300,
        bbox_inches="tight"
    )

    print(
        "Saved results/countermeasure_per_class.csv"
    )

    print(
        "Saved results/countermeasure_summary.csv"
    )

    print(
        "Saved results/countermeasure_per_class.png"
    )


if __name__ == "__main__":
    main()