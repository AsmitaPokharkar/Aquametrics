"""Tabular regression models: pure-Python Ridge Linear Regression + local ML wrappers.

- ``RidgeLinearModel`` executes in pure Python stdlib (zero external dependencies)
  using Gauss-Jordan elimination on ``(X^T X + alpha * I) b = X^T y`` with a
  train-only ``TrainOnlyStandardImputerScaler``.
- ``train_sklearn_linear``, ``train_random_forest``, and ``train_xgboost`` are
  declared with deterministic seeds and clear dependency guards for local
  Python 3.11 execution (never fabricated when packages are unavailable).
"""

from __future__ import annotations

from typing import Any

from water_intelligence.models.splits import TrainOnlyStandardImputerScaler


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve A x = b via Gauss-Jordan elimination with partial pivoting."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix encountered in Ridge solver.")
        aug[col], aug[pivot] = aug[pivot], aug[col]

        div = aug[col][col]
        aug[col] = [val / div for val in aug[col]]
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                if factor != 0.0:
                    aug[r] = [aug[r][j] - factor * aug[col][j] for j in range(n + 1)]

    return [aug[i][n] for i in range(n)]


class RidgeLinearModel:
    """Deterministic L2-regularized linear regression (stdlib Python)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.scaler = TrainOnlyStandardImputerScaler()
        self.intercept: float = 0.0
        self.coef: list[float] = []
        self.is_fitted: bool = False

    def fit(self, X_train: list[list[float | None]], y_train: list[float]) -> "RidgeLinearModel":
        if not X_train or len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must be non-empty and equal length.")
        Xs = self.scaler.fit_transform(X_train)
        n = len(Xs)
        p = len(Xs[0])

        self.intercept = sum(y_train) / n
        yc = [y - self.intercept for y in y_train]

        xtx = [[0.0] * p for _ in range(p)]
        xty = [0.0] * p
        for i in range(n):
            row = Xs[i]
            yi = yc[i]
            for j in range(p):
                xty[j] += row[j] * yi
                for k in range(p):
                    xtx[j][k] += row[j] * row[k]
        for j in range(p):
            xtx[j][j] += self.alpha

        self.coef = _solve_linear_system(xtx, xty)
        self.is_fitted = True
        return self

    def predict(self, X: list[list[float | None]]) -> list[float]:
        if not self.is_fitted:
            raise RuntimeError("RidgeLinearModel must be fit before predict().")
        Xs = self.scaler.transform(X)
        preds: list[float] = []
        for row in Xs:
            val = self.intercept + sum(c * x for c, x in zip(self.coef, row))
            preds.append(max(0.0, val))  # Physical non-negative water demand constraint
        return preds


def check_local_ml_availability() -> dict[str, bool]:
    """Report which optional external ML libraries are importable in this runtime."""
    status: dict[str, bool] = {}
    for pkg in ("numpy", "pandas", "sklearn", "xgboost", "tensorflow"):
        try:
            __import__(pkg)
            status[pkg] = True
        except ImportError:
            status[pkg] = False
    return status


def train_random_forest(X_train, y_train, seed: int = 42, n_estimators: int = 200) -> Any:
    """Train RandomForestRegressor with median imputation pipeline (local Python 3.11)."""
    try:
        from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-untyped]
        from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
        from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is not installed in this container. Install requirements.txt locally."
        ) from exc

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=12,
                    min_samples_leaf=3,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def train_sklearn_linear(X_train, y_train, alpha: float = 1.0) -> Any:
    """Train Scikit-learn Ridge pipeline (local Python 3.11 equivalent of RidgeLinearModel)."""
    try:
        from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
        from sklearn.linear_model import Ridge  # type: ignore[import-untyped]
        from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
        from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is not installed in this container. Install requirements.txt locally."
        ) from exc

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def train_xgboost(X_train, y_train, X_val=None, y_val=None, seed: int = 42) -> Any:
    """Train XGBRegressor with train-only median imputation and optional early stopping."""
    try:
        from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
        from xgboost import XGBRegressor  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "xgboost and scikit-learn are not installed in this container. "
            "Install requirements.txt and requirements-ml.txt locally."
        ) from exc

    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X_train)
    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.04,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=seed,
        early_stopping_rounds=25 if (X_val is not None and y_val is not None) else None,
    )
    if X_val is not None and y_val is not None:
        X_va_imp = imputer.transform(X_val)
        model.fit(X_tr_imp, y_train, eval_set=[(X_va_imp, y_val)], verbose=False)
    else:
        model.fit(X_tr_imp, y_train, verbose=False)
    return imputer, model
