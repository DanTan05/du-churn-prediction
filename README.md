# Customer Churn Prediction for du (UAE Telecom)

CSCI323 — Modern Artificial Intelligence
University of Wollongong Dubai · Spring 2026

## Project Overview

A machine learning system that predicts which du telecom customers are likely to churn (cancel their subscription), enabling proactive retention outreach. Four models are trained and compared: Logistic Regression (baseline), Random Forest, XGBoost, and a Multi-Layer Perceptron neural network. A Streamlit demo app exposes both single-customer and batch prediction modes.

## Repository Structure

```
.
├── data/
│   ├── raw/            # Original Kaggle CSV (gitignored — download separately)
│   └── processed/      # Cleaned, engineered datasets
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_preprocessing.ipynb  # Cleaning and feature engineering
│   ├── 03_modeling.ipynb       # Model training and tuning
│   └── 04_evaluation.ipynb     # Evaluation and comparison
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── evaluation.py
├── models/             # Saved trained models (gitignored)
├── app/
│   └── streamlit_app.py
├── reports/
│   ├── figures/        # Generated plots
│   └── diagrams/       # Architecture diagrams
├── requirements.txt
└── README.md
```

## Setup

### 1. Prerequisites
- Python 3.10+
- Git

### 2. Clone the repo and create a virtual environment

```powershell
git clone <repo-url>
cd "CSCI323 - Project"

python -m venv .venv
.\.venv\Scripts\Activate.ps1   # PowerShell
# or: .\.venv\Scripts\activate.bat   (cmd.exe)

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download the dataset

Download the IBM Telco Customer Churn dataset from Kaggle and place the CSV in `data/raw/`:

- Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Expected filename: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Running the Pipeline

Run the notebooks in order:

```powershell
jupyter notebook
```

1. `notebooks/01_eda.ipynb` — exploratory data analysis
2. `notebooks/02_preprocessing.ipynb` — cleaning, encoding, feature engineering
3. `notebooks/03_modeling.ipynb` — train all four models with hyperparameter tuning
4. `notebooks/04_evaluation.ipynb` — evaluation, comparison, business impact

## Running the Demo App

Once models are trained:

```powershell
streamlit run app/streamlit_app.py
```

## Team

| Name | Student ID |
|------|-----------|
| Danish Tanwar | 8551248 |
| Mohammed Asim | 8408385 |
| Abdul Bari | 8554900 |
| Ahmed Hassan | 8940812 |

## Instructors

Dr. Milan Dordevic · Dr. Abdullah El Nokiti · Ms. Asma Damankesh · Ms. Syama Kurungodathil

## Dataset

IBM Telco Customer Churn dataset (Kaggle). Used as a public proxy for du customer data; justification for this choice is discussed in the project report.
