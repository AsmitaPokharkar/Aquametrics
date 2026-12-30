"""Preserved original LSTM architecture and corrected context-preserved evaluation wrapper.

Original notebook architecture (Al-Based Water Demand Forecasting for Campus Operations.ipynb):
    Sequential([
        Input(shape=(lookback, n_features)),
        LSTM(64, activation='tanh', return_sequences=False),
        Dropout(0.2),
        Dense(1),
    ])
    Optimizer: Adam | Loss: MSE | Batch size: 16 | EarlyStopping(patience=10, restore_best_weights=True)

NOTE: TensorFlow/Keras is NOT installed in this preview container. Original
recorded metrics remain archived separately in docs/MODEL_RESULTS_ORIGINAL.md.
Run ``train_and_evaluate_preserved_lstm(...)`` locally with Python 3.11 +
requirements-ml.txt to execute both the original 13-day reproduction and the
corrected 20-day context-preserved test evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from water_intelligence.models.splits import build_context_preserved_sequences


@dataclass(frozen=True)
class LSTMConfig:
    lookback: int = 7
    units: int = 64
    dropout: float = 0.2
    batch_size: int = 16
    epochs: int = 100
    patience: int = 10
    seed: int = 42


def build_preserved_lstm_model(lookback: int, n_features: int, cfg: LSTMConfig | None = None) -> Any:
    """Construct the exact preserved original LSTM architecture using Keras Input(shape)."""
    c = cfg or LSTMConfig(lookback=lookback)
    try:
        import tensorflow as tf  # type: ignore[import-untyped]
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input  # type: ignore[import-untyped]
        from tensorflow.keras.models import Sequential  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow/Keras is not installed in this container. "
            "Install requirements-ml.txt locally to train the LSTM model."
        ) from exc

    tf.random.set_seed(c.seed)
    model = Sequential(
        [
            Input(shape=(lookback, n_features)),
            LSTM(c.units, activation="tanh", return_sequences=False),
            Dropout(c.dropout),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def prepare_lstm_eval_sequences_corrected(
    train_scaled: list[list[float]],
    test_scaled: list[list[float]],
    test_dates: list[str],
    lookback: int = 7,
    target_col_idx: int = 0,
) -> tuple[list[list[list[float]]], list[float], list[str]]:
    """Prepare test sequences WITH the preceding ``lookback`` training rows as context.

    Fixes the original notebook boundary bug that dropped the first 7 test days
    (2026-03-22 through 2026-03-28), yielding all 20 aligned test targets.
    """
    return build_context_preserved_sequences(
        prior_rows=train_scaled,
        eval_rows=test_scaled,
        lookback=lookback,
        target_col_idx=target_col_idx,
        eval_dates=test_dates,
    )


def train_and_evaluate_preserved_lstm(
    X_train,
    y_train,
    X_test,
    y_test,
    scaler,
    n_features: int,
    cfg: LSTMConfig | None = None,
    validation_data=None,
):
    """Fit preserved LSTM strictly on training data and inverse-transform predictions."""
    c = cfg or LSTMConfig()
    try:
        import numpy as np  # type: ignore[import-untyped]
        from tensorflow.keras.callbacks import EarlyStopping  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow and NumPy are required to train the LSTM model locally."
        ) from exc

    np.random.seed(c.seed)
    model = build_preserved_lstm_model(c.lookback, n_features, c)
    early_stop = EarlyStopping(monitor="val_loss", patience=c.patience, restore_best_weights=True)

    fit_kwargs: dict[str, Any] = {
        "epochs": c.epochs,
        "batch_size": c.batch_size,
        "callbacks": [early_stop],
        "verbose": 0,
    }
    if validation_data is not None:
        fit_kwargs["validation_data"] = validation_data
    else:
        fit_kwargs["validation_split"] = 0.2

    history = model.fit(X_train, y_train, **fit_kwargs)
    y_pred_scaled = model.predict(X_test, verbose=0).flatten()

    dummy_pred = np.zeros((len(y_pred_scaled), n_features))
    dummy_pred[:, 0] = y_pred_scaled
    y_pred = scaler.inverse_transform(dummy_pred)[:, 0]

    dummy_actual = np.zeros((len(y_test), n_features))
    dummy_actual[:, 0] = y_test
    y_actual = scaler.inverse_transform(dummy_actual)[:, 0]

    return model, history.history, y_actual, y_pred
