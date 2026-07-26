# 🧠 Brain Stroke Prediction & MRI Diagnostic Framework

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-green.svg)](https://xgboost.ai/)
[![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-orange.svg)](https://www.gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning pipeline and web interface for brain stroke prediction. This repository contains both empirical tabular classification models (XGBoost & Logistic Regression) and a conceptual deep learning architecture design for transitioning to 3D MRI neuroimaging analysis.

---

## 📌 Project Overview

This repository addresses stroke prediction through two distinct analytical paradigms:

1. **Tabular Health Indicator Models:** Trained on clinical risk factors ($N=5,110$) including age, hypertension, heart disease, average glucose levels, and BMI.
2. **Conceptual 3D Neuroimaging Pipeline:** A theoretical design for 3D Convolutional Neural Networks (3D CNNs) and U-Net architectures targeting direct MRI lesion detection and segmentation.

---

## 📊 Dataset & Baseline Results

The tabular pipeline processes the `healthcare-dataset-stroke-data.csv` dataset featuring a **19.5:1 class imbalance** ($95.13\%$ Non-Stroke vs $4.87\%$ Stroke).

| Model | Accuracy | Class Imbalance Strategy | Primary Strength |
| :--- | :---: | :--- | :--- |
| **Logistic Regression** | `74.56%` | Class-Weighted (`balanced`) | High Recall (captures positive stroke risks) |
| **XGBoost Classifier** | **`89.92%`** | `scale_pos_weight = 19.44` | High Precision & Overall Operational Accuracy |

---

## 🚀 Quickstart Guide

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/brain-stroke-prediction.git](https://github.com/your-username/brain-stroke-prediction.git)
cd brain-stroke-prediction
