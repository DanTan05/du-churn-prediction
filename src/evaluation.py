"""
Evaluation utilities: metrics, plots, and a business-impact calculator.

All plotting functions save figures to reports/figures/ at high DPI so they
embed cleanly in the report and slide deck.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

FIGURES_DIR = Path("reports/figures")
DPI = 200


def _ensure_figures_dir(path: Path = FIGURES_DIR) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class ModelResult:
    """Container for one model's evaluation artifacts."""

    name: str
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray

    @property
    def metrics(self) -> dict:
        return {
            "accuracy": accuracy_score(self.y_true, self.y_pred),
            "precision": precision_score(self.y_true, self.y_pred),
            "recall": recall_score(self.y_true, self.y_pred),
            "f1": f1_score(self.y_true, self.y_pred),
            "roc_auc": roc_auc_score(self.y_true, self.y_proba),
            "pr_auc": average_precision_score(self.y_true, self.y_proba),
        }


def evaluate_classifier(name: str, model, X_test, y_test, threshold: float = 0.5) -> ModelResult:
    """Score an sklearn-style classifier and bundle the predictions."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return ModelResult(name=name, y_true=np.asarray(y_test), y_pred=y_pred, y_proba=y_proba)


def evaluate_keras(name: str, model, X_test, y_test, threshold: float = 0.5) -> ModelResult:
    """Score a Keras binary classifier."""
    y_proba = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_proba >= threshold).astype(int)
    return ModelResult(name=name, y_true=np.asarray(y_test), y_pred=y_pred, y_proba=y_proba)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_confusion_matrix(result: ModelResult, save_dir: Path = FIGURES_DIR) -> Path:
    save_dir = _ensure_figures_dir(save_dir)
    cm = confusion_matrix(result.y_true, result.y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {result.name}")
    fig.tight_layout()
    out = save_dir / f"confusion_matrix_{_slug(result.name)}.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_roc_curves(results: Iterable[ModelResult], save_dir: Path = FIGURES_DIR) -> Path:
    """All models on a single ROC plot — the headline comparison chart."""
    save_dir = _ensure_figures_dir(save_dir)
    fig, ax = plt.subplots(figsize=(7, 6))
    for r in results:
        fpr, tpr, _ = roc_curve(r.y_true, r.y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{r.name} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = save_dir / "roc_curves_comparison.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_pr_curves(results: Iterable[ModelResult], save_dir: Path = FIGURES_DIR) -> Path:
    save_dir = _ensure_figures_dir(save_dir)
    fig, ax = plt.subplots(figsize=(7, 6))
    for r in results:
        prec, rec, _ = precision_recall_curve(r.y_true, r.y_proba)
        ap = average_precision_score(r.y_true, r.y_proba)
        ax.plot(rec, prec, label=f"{r.name} (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Model Comparison")
    ax.legend(loc="lower left")
    fig.tight_layout()
    out = save_dir / "pr_curves_comparison.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    model_name: str,
    top_k: int = 15,
    save_dir: Path = FIGURES_DIR,
) -> Path:
    save_dir = _ensure_figures_dir(save_dir)
    idx = np.argsort(importances)[::-1][:top_k]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        x=importances[idx],
        y=[feature_names[i] for i in idx],
        orient="h",
        ax=ax,
        color="steelblue",
    )
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    ax.set_title(f"Top {top_k} Feature Importances — {model_name}")
    fig.tight_layout()
    out = save_dir / f"feature_importance_{_slug(model_name)}.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def comparison_table(results: Iterable[ModelResult]) -> pd.DataFrame:
    """Side-by-side metrics table — goes straight into the report."""
    rows = []
    for r in results:
        row = {"Model": r.name, **{k: round(v, 4) for k, v in r.metrics.items()}}
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df.sort_values("f1", ascending=False).reset_index(drop=True)
    return df


def print_classification_report(result: ModelResult) -> str:
    """Returns the classification report string and prints it."""
    text = classification_report(
        result.y_true,
        result.y_pred,
        target_names=["No Churn", "Churn"],
        digits=4,
    )
    print(f"\n=== {result.name} ===")
    print(text)
    return text


# ---------------------------------------------------------------------------
# Business impact
# ---------------------------------------------------------------------------
@dataclass
class BusinessImpactInputs:
    """
    Defaults sourced from du investor relations material and industry reports.
    All AED values; tweak in the notebook if newer figures land.

    model_precision is what fraction of the targeted top-N are *actual* churners.
    Only those true-positive churners can be retained — the false positives
    incur offer cost without any retention benefit.
    """

    subscriber_base: int = 8_000_000
    monthly_churn_rate: float = 0.0175       # midpoint of industry 1.5–2%
    arpu_monthly_aed: float = 100.0
    target_at_risk_per_month: int = 1_000
    retention_offer_cost_aed: float = 75.0
    retention_success_rate: float = 0.30
    model_precision: float = 0.60            # fraction of targeted who are real churners
    customer_lifetime_months: int = 24       # avg months a retained customer stays


def estimate_business_impact(inputs: BusinessImpactInputs = BusinessImpactInputs()) -> dict:
    """
    Returns a dict of key figures used in the Results section's business impact box.

    Annual steady-state model:
      • Each month we target `target_at_risk_per_month` highest-risk customers.
      • Of these, `model_precision` fraction are actual churners (true positives).
      • Of the true-positive churners, `retention_success_rate` are retained.
      • Each retained customer is worth `arpu * customer_lifetime_months` to du.
      • Costs accrue on every offer made — false positives waste the offer cost.
    """
    monthly_churners = int(inputs.subscriber_base * inputs.monthly_churn_rate)
    annual_revenue_at_risk = monthly_churners * inputs.arpu_monthly_aed * 12

    # True churners among the monthly targeted set
    true_positive_targets = inputs.target_at_risk_per_month * inputs.model_precision
    retained_per_month = int(true_positive_targets * inputs.retention_success_rate)
    retained_per_year = retained_per_month * 12

    revenue_preserved_annual = (
        retained_per_year * inputs.arpu_monthly_aed * inputs.customer_lifetime_months
    )
    offer_cost_annual = (
        inputs.target_at_risk_per_month * inputs.retention_offer_cost_aed * 12
    )
    net_benefit_annual = revenue_preserved_annual - offer_cost_annual

    return {
        "monthly_churners": monthly_churners,
        "annual_revenue_at_risk_aed": annual_revenue_at_risk,
        "retained_per_month": retained_per_month,
        "retained_per_year": retained_per_year,
        "revenue_preserved_annual_aed": revenue_preserved_annual,
        "offer_cost_annual_aed": offer_cost_annual,
        "net_benefit_annual_aed": net_benefit_annual,
    }


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------
def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_")
