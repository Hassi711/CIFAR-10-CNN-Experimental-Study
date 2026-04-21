# 🧠 CIFAR-10 CNN Experimental Study

A structured ablation study on the CIFAR-10 image classification dataset using Convolutional Neural Networks (CNNs) built with **PyTorch**. The project systematically investigates how different architectural choices and training strategies affect model performance.

---

## 📌 Overview

This notebook implements a modular CNN framework for CIFAR-10 classification, enabling easy comparison across a wide range of configurations. The study serves as a comprehensive empirical guide to understanding the impact of:

- **Optimizers** — SGD, Adam, RMSProp
- **Activation Functions** — ReLU, LeakyReLU, Tanh
- **Regularization Techniques** — Dropout (0.3, 0.5), L2 Weight Decay (1e-4, 1e-3)
- **Batch Normalization** — Enabled vs. Disabled
- **Network Architecture Depth** — Shallow (2 conv layers) vs. Deep (4 conv layers)

---

## 📂 Project Structure

```
Deep_Learning/
│
└── project.ipynb          # Main Jupyter Notebook with all experiments
```

---

## 🗂️ Dataset

- **Dataset:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- **Train Size:** 50,000 images
- **Test Size:** 10,000 images
- **Classes:** plane, car, bird, cat, deer, dog, frog, horse, ship, truck

### Preprocessing
- **Training:** Random crop (32×32, padding=4) + Random horizontal flip + Normalize
- **Testing:** Normalize only
- **Normalization:** Mean `(0.4914, 0.4822, 0.4465)`, Std `(0.2023, 0.1994, 0.2010)`

---

## 🏗️ Model Architecture — `FlexibleCNN`

A configurable CNN that supports:

| Parameter        | Options                          |
|-----------------|----------------------------------|
| Activation       | `ReLU`, `LeakyReLU`, `Tanh`      |
| Batch Norm       | `True` / `False`                 |
| Dropout Rate     | `0.0`, `0.3`, `0.5`              |
| Architecture     | `shallow` (2 conv), `deep` (4 conv) |

### Shallow Architecture
```
Conv(3→32) → Pool → Conv(32→64) → Pool → FC(512) → FC(10)
```

### Deep Architecture
```
Conv(3→32) → Conv(32→64) → Pool → Conv(64→128) → Conv(128→256) → Pool → FC(512) → FC(10)
```

---

## ⚙️ Experiment Configurations

### Baseline
| Component       | Config                |
|----------------|-----------------------|
| Optimizer       | SGD (lr=0.01, momentum=0.9) |
| Activation      | ReLU                  |
| Regularization  | None                  |
| Batch Norm      | False                 |
| Architecture    | Shallow               |

> **Baseline Accuracy: 76.05%** (10 epochs, ~202 seconds)

### Full Experiment Space
- 3 optimizers × 3 activations × 5 regularizations × 2 BN options × 2 architectures = **180 total combinations**

---

## 📊 Selected Experiment Results

| Optimizer | Activation  | Regularization | Batch Norm | Architecture | Test Accuracy |
|-----------|-------------|----------------|------------|--------------|---------------|
| SGD       | ReLU        | None           | False      | Shallow      | 74.15%        |
| **Adam**  | **ReLU**    | **None**       | **False**  | **Shallow**  | **75.82%**    |
| RMSProp   | ReLU        | None           | False      | Shallow      | 70.81%        |
| SGD       | LeakyReLU   | None           | False      | Shallow      | 75.58%        |
| SGD       | Tanh        | None           | False      | Shallow      | 72.78%        |
| SGD       | ReLU        | Dropout (0.3)  | False      | Shallow      | 74.69%        |
| SGD       | ReLU        | L2 (1e-4)      | False      | Shallow      | 73.86%        |
| SGD       | ReLU        | None           | **True**   | Shallow      | **77.47%**    |
| SGD       | ReLU        | None           | False      | **Deep**     | **77.69%**    |

---

## 🔍 Key Findings

- **Batch Normalization** consistently improves convergence and final accuracy.
- **Deeper architectures** benefit from more layers even without over-fitting mitigation strategies.
- **Adam** converges faster than SGD in the early epochs.
- **Tanh** underperforms compared to ReLU-based activations on this task.
- **Dropout** can slightly reduce accuracy at 10 epochs but benefits generalization over longer training.

---

## 🚀 Getting Started

### Requirements

```bash
pip install torch torchvision matplotlib numpy scikit-learn pandas
```

### Run

Open the notebook in Jupyter:

```bash
jupyter notebook project.ipynb
```

Make sure a CUDA-compatible GPU is available for faster training. The notebook auto-detects the device:

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

---

## 📈 Evaluation Metrics

Each experiment tracks:
- Training Loss (per epoch)
- Validation Loss (per epoch)
- Validation Accuracy (per epoch)
- Final Test Accuracy
- Training Time (seconds)
- Confusion Matrix (on test set)

---

## 🧪 Extending the Study

To run all 180 experiment combinations:

```python
all_experiments = generate_experiments()
results = run_multiple_experiments(all_experiments, train_loader, test_loader, epochs=20)
```

> ⚠️ This may take a significant amount of time depending on hardware.

---

## 📝 Notes

- Trained for **10 epochs** per experiment in the selected subset.
- Full study requires training for **20 epochs** across all 180 configs.
- All experiments use **batch size = 128**.
- The test set is used as the validation set for simplicity in this study.
