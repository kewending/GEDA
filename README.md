# Guided Easy Data Augmentation (GEDA)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Datasets](#datasets)
- [Usage](#usage)
  - [Data Preparation](#data-preparation)
  - [CBERT Training](#cbert-training)
  - [GEDA Augmentation](#geda-augmentation)
  - [Classifier Training](#classifier-training)
  - [Hyperparameter Tuning](#hyperparameter-tuning)
- [Baseline Methods](#baseline-methods)
- [Evaluation](#evaluation)
- [References](#references)
- [Contact](#contact)
- [License](#license)

## 🔍 Overview

**GEDA (Guided Easy Data Augmentation)** is a novel two-stage, label-aware augmentation framework designed to enhance the performance of text classification tasks in low-resource scenarios.

### Key Innovations
![Framework Diagram](Methodology.svg)
1. **Stage 1 - Label-Aware Language Modeling**: We utilize Conditional BERT (CBERT) to fine-tune a language model that incorporates class label information, ensuring that synthetic substitutions remain label-compatible.

2. **Stage 2 - Gradient-Guided Operations**: We move beyond random operations by introducing gradient-based saliency to guide replacement, insertion, swap, and deletion modifications, targeting the most informative words for augmentation.

## ✨ Features

- 🎯 **Label-aware augmentation** using Conditional BERT
- 📊 **Gradient-based saliency** for intelligent word selection
- 🔄 **Four augmentation operations**: Replacement, Insertion, Swap, and Deletion
- 📦 **Multiple baseline implementations**: EDA, CBERT, SSMBA, LADAM
- 🔬 **Comprehensive evaluation** on six text classification benchmarks
- 🎨 **Visualization tools** for saliency analysis and UMAP projections
- ⚙️ **Hyperparameter optimization** with Optuna

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- Anaconda or Miniconda (optional but recommended)

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/GEDA.git
   cd GEDA
   ```

2. **Create a virtual environment** (optional but recommended):
   ```bash
   conda create -n geda python=3.8
   conda activate geda
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download spaCy language model**:
   ```bash
   python -m spacy download en_core_web_sm
   ```

## 📁 Project Structure

```
GEDA/
├── 📄 README.md                      # Project documentation
├── 📄 requirements.txt               # Python dependencies
├── 📄 LICENSE                        # MIT License
│
├── 🔧 Core Implementation
│   ├── geda.py                       # Main GEDA augmentation method
│   ├── geda_augment.py               # GEDA dataset augmentation script
│   ├── cbert.py                      # Conditional BERT implementation
│   ├── utils.py                      # Utility functions
│   └── classifier.py                 # Text classifier for each method
│
├── 📊 Experiment Scripts
│   ├── CV.py                         # 5-fold cross-validation (ADReSS)
│   ├── full_classifier.py            # Full dataset classifier
│   ├── optuna_tuning.py              # Hyperparameter tuning for Threshold
│   └── saliency_compare.py           # Saliency visualization helper code
│
├── 🗂️ Data Preparation
│   ├── prepare_datasets.py           # Download & prepare datasets
│   └── prepare_adress_dataset.py     # ADReSS dataset preparation
│
├── 📓 Notebooks
│   └── Visualization.ipynb           # UMAP & saliency visualization
│
├── 🔬 Baseline Methods
│   ├── methods/EDA/
│   │   └── eda_augment.py            # EDA augmentation
│   ├── methods/CBERT/
│   │   ├── cbert_training.py         # CBERT fine-tuning
│   │   └── cbert_augment.py          # CBERT augmentation
│   ├── methods/SSMBA/
│   │   └── ssmba_augment.py          # SSMBA augmentation
│   └── methods/LADAM/
│       └── ladam_augment.py          # LADAM augmentation
│
├── 📦 Data Directories
│   ├── datasets/                     # Original datasets
│   │   ├── sst2/                     # Stanford Sentiment Treebank (binary)
│   │   ├── sst5/                     # Stanford Sentiment Treebank (5-class)
│   │   ├── subj/                     # Subjectivity dataset
│   │   ├── rt/                       # Rotten Tomatoes reviews
│   │   ├── imdb/                     # IMDB movie reviews
│   │   ├── trec/                     # TREC question classification
│   │   └── adress/                   # ADReSS dataset
│   │
│   ├── aug_datasets/                 # Augmented datasets
│   │   └── [dataset]/[method]/      # Organized by dataset and method
│   │
│   ├── models/                       # Trained models
│   │   ├── cbert/                    # GEDA CBERT models
│   │   ├── cbert_model/              # CBERT method's models
│   │   └── classifier/               # Classification models
│   │
│   └── results/                      # Experiment results
│       └── [dataset]/                # Results per dataset
```

## ⚡ Quick Start

### End-to-End Pipeline

```bash
# 1. Prepare datasets
python prepare_datasets.py

# 2. Train CBERT for label-aware augmentation
python cbert.py

# 3. Generate augmented data with GEDA
python geda_augment.py

# 4. Train classifier on augmented data
python classifier.py

# 5. Evaluate and visualize results
jupyter notebook Visualization.ipynb
```

## 📊 Datasets

The project supports six text classification benchmarks:

| Dataset | Task | Classes | Average Sample Length | Vocabulary | Size |
|---------|------|---------|-----------|-----------|-----------|
| **SST-2** | Sentiment Analysis | 2 | 19 | 16,185 | 9,613 |
| **Subj** | Subjectivity Detection | 2 | 23 | 21,323 | 10,000 |
| **RT** | Sentiment Analysis | 2 | 21 | 20,287 | 10,662 |
| **IMDB** | Sentiment Analysis | 2 | 231 | 392,752 | 50,000 |
| **SST-5** | Sentiment Analysis | 5 | 18 | 17,836  | 11,855 |
| **TREC** | Question Classification | 6 | 10 | 9,592 | 5,952 |
| **ADReSS** | Alzheimer's Detection | 2 | 97 | 1,012 | 156 |

### Low-Resource Settings

The project evaluates performance under low-resource conditions with training samples of **10, 25, and 50** per class.

## 📖 Usage

### Data Preparation

```bash
# Download and prepare all datasets (except ADReSS)
python prepare_datasets.py

# Prepare ADReSS dataset with 5-fold cross-validation
python prepare_adress_dataset.py
```

### CBERT Training

Train Conditional BERT models for each dataset:

```bash
python cbert.py
```

This will:
- Fine-tune BERT with conditional masking
- Train separate models for each dataset
- Save models to `models/cbert/[dataset]_[Size]_[Seed]`

### GEDA Augmentation

Generate augmented training data:

```bash
python geda_augment.py
```

**Parameters**:
- `alpha_r`: Replacement rate
- `alpha_i`: Insertion rate
- `alpha_s`: Swap rate
- `alpha_d`: Deletion rate
- `r_high`: Replacement saliency thresholds
- `i_high`: Insertion saliency thresholds
- `s_high`: Swap saliency thresholds
- `d_high`: Deletion saliency thresholds

### Classifier Training

Train BERT classifiers on augmented datasets:

```bash
# Train on full dataset
python full_classifier.py

# Train on specific configuration
python classifier.py
```

### Hyperparameter Tuning

Optimize GEDA parameters using Optuna:

```bash
python optuna_tuning.py
```

Or for cross-validation:

```bash
python CV.py
```

## 🔄 Baseline Methods

The project includes implementations of four baseline augmentation methods:

### 1. **EDA (Easy Data Augmentation)**

```bash
cd methods/EDA
python eda_augment.py
```

Random operations: Synonym replacement, random insertion, random swap, random deletion.

### 2. **CBERT (Conditional BERT)**

```bash
cd methods/CBERT
python cbert_training.py  # Train CBERT
python cbert_augment.py   # Generate augmentations
```

Label-conditional masked language modeling.

### 3. **SSMBA (Self-Supervised Manifold Based Augmentation)**

```bash
cd methods/SSMBA
python ssmba_augment.py
```

BERT-based reconstruction with masked tokens.

### 4. **LADAM (Lightweight Attention-based Data Augmentation)**

```bash
cd methods/LADAM
python ladam_augment.py
```

## 📈 Evaluation

### Label Verification

Check if augmented data maintains correct labels:

```bash
python label_check.py
```

### Visualization

Analyze saliency scores and augmented data distributions:

```bash
jupyter notebook Visualization.ipynb
```

Features:
- 🎨 UMAP projections of original vs. augmented data
- 📊 Saliency score distributions
- 🔍 Word-level gradient analysis

## 📚 References

This project builds upon and compares with the following methods:

- **CBERT**: [Conditional BERT Contextual Augmentation](https://github.com/1024er/cbert_aug)
  - *Conditional BERT Contextual Augmentation*
  
- **EDA**: [Easy Data Augmentation](https://github.com/jasonwei20/eda_nlp)
  - *EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks*
  
- **LADAM**: [Lightweight Attention-based Data Augmentation](https://github.com/kalpa093/ladam)
  - *All You Need is Attention: Lightweight Attention-based Data  Augmentation for Text Classification*
  
- **SSMBA**: [Self-Supervised Manifold Based Augmentation](https://github.com/nng555/ssmba)
  - *SSMBA: Self-Supervised Manifold Based Data Augmentation for Improving Out-of-Domain Robustness*

## 💬 Contact

If you have any questions about the code or the paper, please feel free to:

- 📧 Open an issue in this repository

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**⭐ If you find this work helpful, please consider giving it a star! ⭐**

</div>