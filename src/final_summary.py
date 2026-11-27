import pandas as pd
import matplotlib.pyplot as plt


def main():
    rows = [
        {
            "experiment": "Clean",
            "model": "Baseline CNN",
            "condition": "Clean",
            "severity": 0.0,
            "accuracy": 76.18,
            "macro_f1": 0.7608,
        },
        {
            "experiment": "Clean",
            "model": "MobileNetV2",
            "condition": "Clean",
            "severity": 0.0,
            "accuracy": 77.34,
            "macro_f1": 0.7739,
        },
        {
            "experiment": "Class Imbalance",
            "model": "Baseline CNN",
            "condition": "Imbalanced Training",
            "severity": 0.2,
            "accuracy": 64.08,
            "macro_f1": 0.6377,
        },

        # Gaussian noise - Baseline CNN
        {
            "experiment": "Gaussian Noise",
            "model": "Baseline CNN",
            "condition": "Noise",
            "severity": 0.05,
            "accuracy": 66.29,
            "macro_f1": None,
        },
        {
            "experiment": "Gaussian Noise",
            "model": "Baseline CNN",
            "condition": "Noise",
            "severity": 0.10,
            "accuracy": 44.41,
            "macro_f1": None,
        },
        {
            "experiment": "Gaussian Noise",
            "model": "Baseline CNN",
            "condition": "Noise",
            "severity": 0.20,
            "accuracy": 15.42,
            "macro_f1": None,
        },

        # Gaussian noise - MobileNetV2
        {
            "experiment": "Gaussian Noise",
            "model": "MobileNetV2",
            "condition": "Noise",
            "severity": 0.05,
            "accuracy": 13.05,
            "macro_f1": None,
        },
        {
            "experiment": "Gaussian Noise",
            "model": "MobileNetV2",
            "condition": "Noise",
            "severity": 0.10,
            "accuracy": 10.12,
            "macro_f1": None,
        },
        {
            "experiment": "Gaussian Noise",
            "model": "MobileNetV2",
            "condition": "Noise",
            "severity": 0.20,
            "accuracy": 10.01,
            "macro_f1": None,
        },

        # Gaussian blur - Baseline CNN
        {
            "experiment": "Gaussian Blur",
            "model": "Baseline CNN",
            "condition": "Blur",
            "severity": 0.5,
            "accuracy": 71.65,
            "macro_f1": None,
        },
        {
            "experiment": "Gaussian Blur",
            "model": "Baseline CNN",
            "condition": "Blur",
            "severity": 1.0,
            "accuracy": 46.86,
            "macro_f1": None,
        },
        {
            "experiment": "Gaussian Blur",
            "model": "Baseline CNN",
            "condition": "Blur",
            "severity": 1.5,
            "accuracy": 36.70,
            "macro_f1": None,
        },

        # Gaussian blur - MobileNetV2
        {
            "experiment": "Gaussian Blur",
            "model": "MobileNetV2",
            "condition": "Blur",
            "severity": 0.5,
            "accuracy": 71.66,
            "macro_f1": None,
        },
        {
            "experiment": "Gaussian Blur",
            "model": "MobileNetV2",
            "condition": "Blur",
            "severity": 1.0,
            "accuracy": 50.14,
            "macro_f1": None,
        },
        {
            "experiment": "Gaussian Blur",
            "model": "MobileNetV2",
            "condition": "Blur",
            "severity": 1.5,
            "accuracy": 44.59,
            "macro_f1": None,
        },
    ]

    df = pd.DataFrame(rows)

    df.to_csv(
        "results/final_summary.csv",
        index=False
    )

    print("Saved results/final_summary.csv")

    # Multi-seed reliability results
    reliability = pd.DataFrame([
        {
            "training_setup": "Balanced CNN",
            "mean_accuracy": 76.09,
            "std_accuracy": 0.69,
            "mean_test_loss": 0.6831,
        },
        {
            "training_setup": "Imbalanced CNN",
            "mean_accuracy": 64.82,
            "std_accuracy": 0.89,
            "mean_test_loss": 0.9977,
        },
    ])

    reliability.to_csv(
        "results/reliability_summary.csv",
        index=False
    )

    print("Saved results/reliability_summary.csv")

    # Final comparison plot
    noise_cnn = [76.18, 66.29, 44.41, 15.42]
    noise_mobile = [77.34, 13.05, 10.12, 10.01]
    noise_levels = [0.00, 0.05, 0.10, 0.20]

    blur_cnn = [76.18, 71.65, 46.86, 36.70]
    blur_mobile = [77.34, 71.66, 50.14, 44.59]
    blur_levels = [0.00, 0.50, 1.00, 1.50]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4)
    )

    axes[0].plot(
        noise_levels,
        noise_cnn,
        marker="o",
        label="Baseline CNN"
    )

    axes[0].plot(
        noise_levels,
        noise_mobile,
        marker="s",
        label="MobileNetV2"
    )

    axes[0].set_title(
        "Gaussian Noise Robustness"
    )

    axes[0].set_xlabel(
        "Noise Standard Deviation"
    )

    axes[0].set_ylabel(
        "Test Accuracy (%)"
    )

    axes[0].set_ylim(0, 100)

    axes[0].grid(
        True,
        alpha=0.3
    )

    axes[0].legend()

    axes[1].plot(
        blur_levels,
        blur_cnn,
        marker="o",
        label="Baseline CNN"
    )

    axes[1].plot(
        blur_levels,
        blur_mobile,
        marker="s",
        label="MobileNetV2"
    )

    axes[1].set_title(
        "Gaussian Blur Robustness"
    )

    axes[1].set_xlabel(
        "Blur Sigma"
    )

    axes[1].set_ylabel(
        "Test Accuracy (%)"
    )

    axes[1].set_ylim(0, 100)

    axes[1].grid(
        True,
        alpha=0.3
    )

    axes[1].legend()

    plt.tight_layout()

    plt.savefig(
        "results/final_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("Saved results/final_summary.png")


if __name__ == "__main__":
    main()