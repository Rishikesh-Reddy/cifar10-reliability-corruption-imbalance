# CIFAR-10 Reliability Under Image Corruption and Class Imbalance

This project evaluates the reliability of deep learning image classifiers when test images are corrupted and when the training data is class-imbalanced.

The experiments compare a baseline convolutional neural network trained from scratch with a MobileNetV2 model using transfer learning. Reliability is evaluated using clean test accuracy, Macro F1, Gaussian noise, Gaussian blur, class imbalance, per-class accuracy, confusion matrices, multi-seed experiments, qualitative failure examples, and a class-weighted loss countermeasure.

## Dataset

The project uses the CIFAR-10 dataset:

- 50,000 training images
- 10,000 test images
- 10 classes
- RGB images
- Original image size: 32 x 32

The baseline CNN operates on the original 32 x 32 images.

MobileNetV2 inputs are resized to 96 x 96 and normalized using ImageNet statistics.

## Models

### Baseline CNN

The baseline model is trained from scratch and contains three convolutional blocks followed by fully connected layers.

Main architecture:

- Conv2D: 3 -> 32
- ReLU
- Max Pooling
- Conv2D: 32 -> 64
- ReLU
- Max Pooling
- Conv2D: 64 -> 128
- ReLU
- Max Pooling
- Fully connected layer: 256 units
- Dropout: 0.5
- Output layer: 10 classes

### MobileNetV2

MobileNetV2 uses pretrained ImageNet weights.

The convolutional feature extractor is frozen and the final classifier is replaced with a 10-class output layer for CIFAR-10.

## Experiments

The final project includes:

- Clean CIFAR-10 evaluation
- Baseline CNN and MobileNetV2 comparison
- Gaussian noise robustness
- Gaussian blur robustness
- Class-imbalanced training
- Per-class accuracy analysis
- Macro F1 evaluation
- Confusion matrices
- Three-seed reliability analysis
- Class-weighted loss countermeasure for imbalanced training
- Qualitative corruption failure examples

## Final Results

### Clean Test Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline CNN | 76.18% | 0.7608 |
| MobileNetV2 | 77.34% | 0.7739 |
| Imbalanced CNN | 64.08% | 0.6377 |

MobileNetV2 achieved slightly better clean-data performance than the baseline CNN.

## Gaussian Noise Robustness

| Noise Std | Baseline CNN | MobileNetV2 |
|---:|---:|---:|
| 0.00 | 76.18% | 77.34% |
| 0.05 | 66.29% | 13.05% |
| 0.10 | 44.41% | 10.12% |
| 0.20 | 15.42% | 10.01% |

Both models lose accuracy as Gaussian noise increases, but MobileNetV2 is much more sensitive under the current experimental setup.

At noise standard deviation 0.05, MobileNetV2 falls from 77.34% to 13.05%, while the baseline CNN remains at 66.29%.

![Gaussian Noise Robustness](results/noise_robustness.png)

## Gaussian Blur Robustness

| Blur Sigma | Baseline CNN | MobileNetV2 |
|---:|---:|---:|
| 0.00 | 76.18% | 77.34% |
| 0.50 | 71.65% | 71.66% |
| 1.00 | 46.86% | 50.14% |
| 1.50 | 36.70% | 44.59% |

Unlike the Gaussian noise experiment, MobileNetV2 maintained slightly higher accuracy than the baseline CNN at stronger blur levels.

This shows that robustness depends on the type of image corruption and cannot be inferred only from clean test accuracy.

![Gaussian Blur Robustness](results/blur_robustness.png)

## Combined Corruption Comparison

The final comparison plot summarizes model accuracy under both Gaussian noise and Gaussian blur.

![Final Corruption Summary](results/final_summary.png)

## Class Imbalance Experiment

For the imbalanced training experiment:

- Classes 0-4 retain 100% of their training samples.
- Classes 5-9 retain only 20% of their training samples.

This reduces the training set from 50,000 to approximately 30,000 images.

The original single-run test accuracy decreased from 76.18% to 64.08%, while Macro F1 decreased from 0.7608 to 0.6377.

### Per-Class Accuracy

| Class | Balanced CNN | Imbalanced CNN |
|---|---:|---:|
| airplane | 85.30% | 80.70% |
| automobile | 88.00% | 90.50% |
| bird | 56.10% | 67.20% |
| cat | 63.00% | 82.00% |
| deer | 73.20% | 79.60% |
| dog | 66.90% | 20.90% |
| frog | 83.00% | 37.00% |
| horse | 74.90% | 52.50% |
| ship | 88.40% | 63.00% |
| truck | 83.00% | 67.40% |

All five reduced-frequency classes showed lower accuracy after imbalanced training.

The largest drops occurred for dog, frog, horse, ship, and truck, while several majority classes improved.

This behavior suggests that imbalanced training shifts the model's decision behavior toward the majority classes rather than reducing performance uniformly across all classes.

![Balanced vs Imbalanced Accuracy](results/balanced_vs_imbalanced.png)

## Confusion Matrix Analysis

### Balanced CNN

![Balanced CNN Confusion Matrix](results/confusion_matrix_balanced.png)

### Imbalanced CNN

![Imbalanced CNN Confusion Matrix](results/confusion_matrix_imbalanced.png)

The confusion matrices show that class imbalance changes not only overall accuracy but also the types of mistakes made by the model.

For example, the imbalanced model frequently predicts minority-class dog images as cat and shows substantial degradation for frog and horse.

## Multi-Seed Reliability Analysis

To determine whether the class-imbalance result was caused by a single training run, the balanced and imbalanced CNN models were trained using three random seeds:

- 42
- 123
- 2026

| Training Setup | Mean Accuracy | Std. Dev. | Mean Test Loss |
|---|---:|---:|---:|
| Balanced CNN | 76.09% | 0.69% | 0.6831 |
| Imbalanced CNN | 64.82% | 0.89% | 0.9977 |

The approximately 11 percentage-point performance gap remained across the three runs, showing that the reduction caused by class imbalance was consistent across seeds.

## Class-Weighted Imbalance Countermeasure

To test a practical response to class imbalance, the same baseline CNN was trained on the imbalanced dataset using class-weighted cross-entropy.

The training distribution remained unchanged:

- Classes 0-4: 5,000 training samples each
- Classes 5-9: 1,000 training samples each

The only change was the loss function.

Inverse-frequency weighting was used so that classification errors on the underrepresented classes contributed more strongly during optimization.

The weighted model was trained using the same three seeds:

- 42
- 123
- 2026

### Countermeasure Results

| Training Setup | Mean Accuracy | Std. Dev. | Mean Macro F1 |
|---|---:|---:|---:|
| Ordinary Imbalanced CNN | 64.77% | 0.71% | 0.6396 |
| Weighted Imbalanced CNN | 67.34% | 0.10% | 0.6708 |

Class-weighted training improved mean test accuracy by approximately **2.58 percentage points** and increased mean Macro F1 from **0.6396 to 0.6708**.

### Minority-Class Recovery

Mean per-class accuracy across the three seeds:

| Class | Ordinary Imbalanced | Weighted Imbalanced |
|---|---:|---:|
| dog | 17.03% | 60.00% |
| frog | 60.83% | 79.80% |
| horse | 49.33% | 72.97% |
| ship | 55.53% | 76.63% |
| truck | 64.00% | 73.17% |

All five reduced-frequency classes improved under class-weighted training.

The strongest recovery occurred for dog, whose mean accuracy increased from 17.03% to 60.00%.

However, this improvement came with a tradeoff. Several majority classes lost accuracy under class weighting, particularly cat and deer.

Therefore, class-weighted cross-entropy partially mitigates the class-imbalance problem, but it does not solve the problem without cost. Instead, it redistributes model performance toward the underrepresented classes.

![Class-Weighted Imbalance Countermeasure](results/countermeasure_per_class.png)

## Qualitative Failure Analysis

The project also examines examples where the baseline CNN correctly classifies a clean image but changes its prediction after Gaussian noise is applied.

![Qualitative Gaussian Noise Failures](results/qualitative_noise_failures.png)

These examples provide a visual interpretation of the quantitative robustness results.

## Main Findings

The final experiments produced five main findings:

1. The baseline CNN and MobileNetV2 achieve similar clean CIFAR-10 performance, with MobileNetV2 obtaining slightly higher accuracy and Macro F1.

2. Similar clean-data accuracy does not imply similar corruption robustness. Under the current setup, MobileNetV2 is substantially more sensitive to Gaussian noise while the baseline CNN degrades more gradually.

3. Robustness depends on corruption type. MobileNetV2 performs slightly better than the baseline CNN under stronger Gaussian blur despite performing much worse under Gaussian noise.

4. Class imbalance produces a large and repeatable reduction in overall performance and disproportionately harms the classes with fewer training samples. Several majority classes improve, showing that imbalanced training changes the model's decision behavior rather than reducing every class uniformly.

5. Class-weighted cross-entropy partially mitigates the imbalance problem. Mean accuracy increases from 64.77% to 67.34% and Macro F1 increases from 0.6396 to 0.6708. All five minority classes improve, although several majority classes lose accuracy.

These results demonstrate that clean test accuracy alone is not sufficient for evaluating model reliability.

They also show that reliability countermeasures should be evaluated with class-level metrics because improving performance for one group of classes can introduce tradeoffs elsewhere.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## Training

Train the baseline CNN:

```bash
python src/train.py --epochs 10 --num-workers 0
```

Train MobileNetV2:

```bash
python src/train_mobilenet.py
```

Train the class-imbalanced CNN:

```bash
python src/train_imbalanced.py --epochs 10 --num-workers 0
```

Train the class-weighted imbalanced CNN:

```bash
python src/train_imbalanced_weighted.py --epochs 10 --seed 42 --num-workers 0
```

### Multi-Seed Training

Example balanced training:

```bash
python src/train.py --epochs 10 --seed 42 --num-workers 0
```

Example imbalanced training:

```bash
python src/train_imbalanced.py --epochs 10 --seed 42 --num-workers 0
```

Example weighted imbalanced training:

```bash
python src/train_imbalanced_weighted.py --epochs 10 --seed 42 --num-workers 0
```

The reliability experiments use seeds 42, 123, and 2026.

## Evaluation

Evaluate the weighted imbalanced model:

```bash
python src/evaluate_weighted_imbalanced.py --seed 42
```

Evaluate an ordinary imbalanced checkpoint:

```bash
python src/evaluate_imbalanced_seeds.py --seed 42
```

## Corruption Evaluation

Evaluate the baseline CNN under Gaussian noise:

```bash
python src/evaluate_corruption.py --type noise --severity 0.10 --num-workers 0
```

Evaluate the baseline CNN under Gaussian blur:

```bash
python src/evaluate_corruption.py --type blur --severity 1.0 --num-workers 0
```

Evaluate MobileNetV2 under Gaussian blur:

```bash
python src/evaluate_mobilenet_corruption.py --type blur --severity 1.0 --num-workers 0
```

## Generate Final Results

Generate the consolidated corruption result files and summary visualization:

```bash
python src/final_summary.py
```

Generate qualitative corruption failure examples:

```bash
python src/qualitative_examples.py
```

Generate the class-weighted countermeasure comparison:

```bash
python src/plot_countermeasure_results.py
```

## Project Report

The final IEEE-format project report is available in the `report/` directory.