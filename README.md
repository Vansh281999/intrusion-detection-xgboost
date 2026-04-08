# Intrusion Detection System using XGBoost for Cloud Environments

A machine learning-based security system that detects network intrusions in cloud computing environments using XGBoost, Neural Networks, and Random Forest classifiers.

## Project Overview

This project implements an Intrusion Detection System (IDS) for cloud environments that analyzes network traffic data to identify malicious activities such as DDoS attacks, insider threats, and unauthorized access attempts.

## Features

- Multi-model comparison: XGBoost, Neural Network, and Random Forest
- KDD Cup 99 dataset for training and evaluation
- Feature engineering with one-hot encoding and standardization
- Stratified data splitting for handling class imbalance
- Performance metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Cloud deployment ready (AWS S3, SageMaker)

## Dataset

The project uses the KDD Cup 99 dataset, a standard benchmark for intrusion detection research containing:
- ~4.9 million network connection records
- 23 different attack types across 5 main categories
- 41 features including network traffic metrics

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python train.py
```

## Results

| Model | Accuracy | ROC-AUC | Training Time |
|-------|----------|---------|---------------|
| XGBoost | 99.92% | 0.9999 | ~1.12 sec |
| Random Forest | 99.92% | 0.9943 | ~1.70 sec |
| Neural Network | 99.71% | 0.7813 | ~88 sec |

**Conclusion**: XGBoost is recommended for its superior accuracy and near-perfect ROC-AUC score while being 80x faster than Neural Network.

## Tech Stack

- Python 3.x
- XGBoost (Primary model)
- TensorFlow/Keras (Neural Network)
- scikit-learn (Random Forest, evaluation)
- pandas, numpy (Data processing)
- matplotlib (Visualization)

## Project Structure

```
intrusion-detection-system/
├── train.py           # Main training and evaluation script
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## Academic Details

- **Course**: B.Tech BCSE497J - Project-I
- **Institution**: VIT Vellore
- **Team**: Vansh Mahajan, Mudunuri Rahul Varma, Aman Jaiswal
- **Guide**: Dr. Kathiravan S
- **Date**: November 2025