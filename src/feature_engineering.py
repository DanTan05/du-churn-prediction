"""
Feature engineering for the IBM Telco Customer Churn dataset.

Each engineered feature has a business rationale, summarized in the docstring of
the function that creates it. These rationales also appear in the report's
methodology section.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def add_charges_per_month_of_tenure(df: pd.DataFrame) -> pd.DataFrame:
    """
    TotalCharges / (tenure + 1) — normalized lifetime spend per month-of-tenure.
    Useful because TotalCharges grows mechanically with tenure; the ratio
    isolates spending intensity from sheer time as a customer.
    """
    df = df.copy()
    df["charges_per_month_of_tenure"] = df["TotalCharges"] / (df["tenure"] + 1)
    return df


def add_services_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Count of services the customer subscribes to. Literature consistently shows
    that customers with more bundled services churn less (higher switching cost).
    """
    df = df.copy()

    def _is_active(value) -> int:
        if pd.isna(value):
            return 0
        s = str(value).strip().lower()
        return int(s not in {"no", "no internet service", "no phone service"})

    df["services_count"] = df[SERVICE_COLUMNS].applymap(_is_active).sum(axis=1)
    return df


def add_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bucket tenure into 0-12, 13-24, 25-48, 49+ months. Captures the well-known
    'early churn cliff' in the first year as a categorical signal.
    """
    df = df.copy()
    bins = [-0.1, 12, 24, 48, np.inf]
    labels = ["0-12", "13-24", "25-48", "49+"]
    df["tenure_group"] = pd.cut(df["tenure"], bins=bins, labels=labels).astype(str)
    return df


def add_charge_to_service_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    MonthlyCharges / services_count — average monthly cost per service.
    High values indicate the customer is paying a lot for relatively few
    services, a known dissatisfaction signal.
    """
    df = df.copy()
    if "services_count" not in df.columns:
        df = add_services_count(df)
    df["charge_to_service_ratio"] = df["MonthlyCharges"] / df["services_count"].replace(
        0, 1
    )
    return df


def add_monthly_contract_high_charges_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Interaction feature: month-to-month customers with above-median MonthlyCharges
    are the highest-risk segment. The flag lets linear models capture this
    interaction without needing explicit polynomial terms.
    """
    df = df.copy()
    monthly_threshold = df["MonthlyCharges"].median()
    df["monthly_contract_high_charges"] = (
        (df["Contract"] == "Month-to-month")
        & (df["MonthlyCharges"] > monthly_threshold)
    ).astype(int)
    return df


def engineer_all(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply every engineered feature in the correct dependency order.
    Call this once in preprocessing — the pipeline downstream is agnostic to
    which features are engineered vs. raw.
    """
    return (
        df.pipe(add_charges_per_month_of_tenure)
        .pipe(add_services_count)
        .pipe(add_tenure_group)
        .pipe(add_charge_to_service_ratio)
        .pipe(add_monthly_contract_high_charges_flag)
    )
