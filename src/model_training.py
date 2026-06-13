"""
Training pipelines for the four models used in the churn project.

Each function returns a fitted, tuned model along with the search object so
the notebook can record the chosen hyperparameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from xgboost import XGBClassifier

RANDOM_STATE = 42
N_JOBS = -1
CV_FOLDS = 5
SCORING = "f1"  # F1 on the positive (churn) class — appropriate for imbalanced data


def _cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


@dataclass
class TrainedModel:
    """Bundle returned by every training function."""

    name: str
    estimator: Any
    best_params: dict
    cv_best_score: float


# ---------------------------------------------------------------------------
# 1. Logistic Regression — baseline
# ---------------------------------------------------------------------------
def train_logistic_regression(X_train, y_train) -> TrainedModel:
    """
    Baseline model. GridSearchCV over regularization strength, penalty type,
    and solver. liblinear supports both l1 and l2; lbfgs is l2-only but faster.
    """
    param_grid = [
        {
            "C": [0.01, 0.1, 1.0, 10.0],
            "penalty": ["l2"],
            "solver": ["lbfgs"],
            "max_iter": [2000],
            "class_weight": ["balanced", None],
        },
        {
            "C": [0.01, 0.1, 1.0, 10.0],
            "penalty": ["l1", "l2"],
            "solver": ["liblinear"],
            "max_iter": [2000],
            "class_weight": ["balanced", None],
        },
    ]
    search = GridSearchCV(
        LogisticRegression(random_state=RANDOM_STATE),
        param_grid=param_grid,
        scoring=SCORING,
        cv=_cv(),
        n_jobs=N_JOBS,
        refit=True,
    )
    search.fit(X_train, y_train)
    return TrainedModel(
        name="Logistic Regression",
        estimator=search.best_estimator_,
        best_params=search.best_params_,
        cv_best_score=float(search.best_score_),
    )


# ---------------------------------------------------------------------------
# 2. Random Forest
# ---------------------------------------------------------------------------
def train_random_forest(X_train, y_train, n_iter: int = 30) -> TrainedModel:
    """
    RandomizedSearchCV across n_estimators, max_depth, min_samples_split,
    min_samples_leaf, max_features, and class_weight.
    """
    param_distributions = {
        "n_estimators": [200, 400, 600, 800],
        "max_depth": [None, 6, 10, 14, 20],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2", None],
        "class_weight": ["balanced", "balanced_subsample", None],
    }
    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS),
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=SCORING,
        cv=_cv(),
        n_jobs=N_JOBS,
        random_state=RANDOM_STATE,
        refit=True,
    )
    search.fit(X_train, y_train)
    return TrainedModel(
        name="Random Forest",
        estimator=search.best_estimator_,
        best_params=search.best_params_,
        cv_best_score=float(search.best_score_),
    )


# ---------------------------------------------------------------------------
# 3. XGBoost
# ---------------------------------------------------------------------------
def train_xgboost(X_train, y_train, n_iter: int = 40) -> TrainedModel:
    """
    RandomizedSearchCV across learning_rate, max_depth, n_estimators,
    subsample, colsample_bytree, and scale_pos_weight.

    scale_pos_weight = (#neg / #pos) gives a baseline for imbalanced data;
    the search explores values around it.
    """
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    base_spw = neg / max(pos, 1.0)

    param_distributions = {
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "max_depth": [3, 4, 5, 6, 8],
        "n_estimators": [200, 400, 600, 800],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5, 7],
        "gamma": [0.0, 0.1, 0.5, 1.0],
        "scale_pos_weight": [1.0, base_spw, base_spw * 0.5, base_spw * 1.5],
    }
    search = RandomizedSearchCV(
        XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
        ),
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=SCORING,
        cv=_cv(),
        n_jobs=N_JOBS,
        random_state=RANDOM_STATE,
        refit=True,
    )
    search.fit(X_train, y_train)
    return TrainedModel(
        name="XGBoost",
        estimator=search.best_estimator_,
        best_params=search.best_params_,
        cv_best_score=float(search.best_score_),
    )


# ---------------------------------------------------------------------------
# 4. Neural Network (MLP) — built with Keras
# ---------------------------------------------------------------------------
def build_mlp(input_dim: int, dropout: float = 0.3, learning_rate: float = 1e-3):
    """
    3 hidden layers (64 -> 32 -> 16) with ReLU + Dropout.
    Output: single sigmoid neuron for binary churn probability.
    Loss: binary_crossentropy. Optimizer: Adam.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(32, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def train_mlp(
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    epochs: int = 100,
    batch_size: int = 64,
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
):
    """
    Train an MLP with early stopping on validation loss.
    Returns (model, history). If no validation set is passed, splits 80/20 from
    the training data using validation_split.
    """
    import tensorflow as tf

    tf.random.set_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    model = build_mlp(
        input_dim=X_train.shape[1],
        dropout=dropout,
        learning_rate=learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
        ),
    ]

    fit_kwargs = dict(
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    if X_val is not None and y_val is not None:
        fit_kwargs["validation_data"] = (X_val, y_val)
    else:
        fit_kwargs["validation_split"] = 0.2

    history = model.fit(X_train, y_train, **fit_kwargs)
    return model, history
