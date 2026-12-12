"""
train.py - Member 5 (Regression - Split, Train & Predict)

Takes (X, y) from Member 4 and runs train-test split, model training
(Linear Regression and Random Forest Regressor), and prediction on new rows.
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

import config

MODELS_DIR = getattr(config, "MODELS_DIR", config.PROJECT_ROOT / "src" / "models")

_REGRESSORS = {
    "linear": lambda: LinearRegression(),
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=100, max_depth=10, random_state=config.RANDOM_STATE, n_jobs=-1
    ),
}


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple:
    """Train-test split returning (X_train, X_test, y_train, y_test)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(
        f"[split_data] train {X_train.shape}, test {X_test.shape} "
        f"(test_size={test_size}, random_state={random_state})"
    )
    return X_train, X_test, y_train, y_test


def train_regressor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "linear",
) -> object:
    """Train a regression model, save it in models/, and return it."""
    if model_type not in _REGRESSORS:
        raise ValueError(
            f"Unknown model_type: {model_type!r} (choose from {list(_REGRESSORS)})"
        )

    model = _REGRESSORS[model_type]()
    model.fit(X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"student_{model_type}.joblib"
    joblib.dump(model, path, compress=3)
    print(f"[train_regressor] trained {model_type} on {X_train.shape}; saved to {path}")
    return model


def predict_new(model: object, X_new: pd.DataFrame) -> pd.Series:
    """Predict Performance Index for new student rows (D)."""
    if isinstance(X_new, pd.DataFrame) and hasattr(model, "feature_names_in_"):
        cols = list(model.feature_names_in_)
        if set(cols).issubset(X_new.columns):
            X_new = X_new[cols]
    preds = model.predict(X_new)
    index = getattr(X_new, "index", None)
    return pd.Series(preds, index=index, name=config.STUDENT_TARGET)
