"""Shared helpers for notebooks 02 and 03.

Keeping preprocessing, the model definition and evaluation in one place guarantees
that the baseline and the extension are compared under identical conditions.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

SPLIT_DIR = Path("../data/processed")
TARGET = "Attrition"


def load_splits(split_dir=SPLIT_DIR):
    """Load the train/val/test CSVs created by notebook 01."""
    out = {}
    for name in ["train", "val", "test"]:
        df = pd.read_csv(Path(split_dir) / f"{name}.csv")
        out[name] = (df.drop(columns=[TARGET]), df[TARGET].to_numpy())
    return out


def build_preprocessor(X_train):
    """One-hot encode categoricals and min-max scale numerics, as in the paper.

    The returned transformer must be fitted on the training set only.
    """
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer([
        ("num", MinMaxScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])


def build_paper_dnn(n_inputs, n_hidden_layers=7, units=100, activation="softplus",
                    learning_rate=0.01, dropout=0.0):
    """DNN described by Al-Darraji et al. (2021).

    Input -> 7 hidden layers x 100 neurons (softplus) -> 1 sigmoid output.
    Loss: binary cross-entropy. Optimizer: Adam (initial learning rate 0.01).
    `dropout` is 0 for the paper's model; notebook 03 also leaves it disabled.
    """
    from tensorflow import keras
    layers = [keras.Input(shape=(n_inputs,))]
    for _ in range(n_hidden_layers):
        layers.append(keras.layers.Dense(units, activation=activation))
        if dropout > 0:
            layers.append(keras.layers.Dropout(dropout))
    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def evaluate(y_true, y_prob, threshold=0.5):
    """Return accuracy, weighted metrics (as typically reported in the paper)
    and metrics for the attrition class (Yes = 1) only."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_yes": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_yes": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_yes": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def summarize(rows):
    """Mean and standard deviation over repeated runs (different random seeds)."""
    df = pd.DataFrame(rows)
    group_cols = [c for c in ["experiment", "split"] if c in df.columns]
    metric_cols = [c for c in df.columns if c not in group_cols + ["seed"]]
    agg = df.groupby(group_cols, sort=False)[metric_cols].agg(["mean", "std"])
    return agg.round(3)
