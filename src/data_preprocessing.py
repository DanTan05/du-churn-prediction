"""
Data preprocessing utilities for the IBM Telco Customer Churn dataset.

The classic dataset has 7,043 rows and 21 columns. The target is `Churn` (Yes/No).
TotalCharges contains blanks for customers with tenure = 0 — handled here.

All functions are deterministic given the same random_state (default: 42).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# Columns expected in the raw IBM Telco CSV.
RAW_NUMERICAL = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_BINARY = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
RAW_MULTICAT = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]
TARGET = "Churn"


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load the raw IBM Telco CSV exactly as Kaggle distributes it."""
    df = pd.read_csv(path)
    return df


def clean_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """
    TotalCharges is shipped as object dtype because ~11 rows have a blank string
    for customers with tenure = 0 (they haven't been billed yet). Coerce to float
    and set those rows to 0 — they correspond to brand-new customers.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Yes/No churn label to 1/0."""
    df = df.copy()
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def drop_identifier(df: pd.DataFrame) -> pd.DataFrame:
    """customerID has no predictive value."""
    return df.drop(columns=["customerID"], errors="ignore")


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the standard cleaning steps in order."""
    return (
        df.pipe(drop_identifier)
        .pipe(clean_total_charges)
        .pipe(encode_target)
    )


def build_preprocessor(
    numerical: list[str],
    binary: list[str],
    multicat: list[str],
) -> ColumnTransformer:
    """
    ColumnTransformer with:
      - StandardScaler on numerical features
      - OneHotEncoder(drop='if_binary') on binary features
      - OneHotEncoder(handle_unknown='ignore') on multi-category features
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical),
            (
                "bin",
                OneHotEncoder(drop="if_binary", sparse_output=False),
                binary,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                multicat,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


@dataclass
class SplitData:
    """Container for a train/test split — keeps notebooks tidy."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def stratified_split(
    df: pd.DataFrame,
    target: str = TARGET,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> SplitData:
    """
    Stratified 80/20 split — preserves the class imbalance ratio in both halves.
    Use this for all model training to keep results comparable.
    """
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return SplitData(X_train, X_test, y_train, y_test)


def apply_smote(X_train, y_train, random_state: int = RANDOM_STATE):
    """
    SMOTE oversamples the minority (churn) class in the training set.
    Apply ONLY on training data — never on the test set, or evaluation leaks.
    """
    from imblearn.over_sampling import SMOTE

    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    return X_res, y_res
