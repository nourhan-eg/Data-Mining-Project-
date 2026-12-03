"""
train.py - Member 3 (Classification - Split, Train & Evaluate)

Order of work (no data leakage):
  1. split_data            -> stratified train/test split FIRST, before any fitting
  2. fit_preprocess        -> (member 2) fit on TRAIN only
  3. transform             -> (member 2) on train and test, never refit
  4. resample_train        -> (member 2) SMOTE on TRAIN only
  5. train_model           -> train + save model and transformers together
  6. evaluation            -> see evaluate.py, on the untouched test set
"""

import warnings
from collections import Counter

import joblib
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

import config
from src.classification.clean import get_feature_types
from src.classification.preprocess import build_preprocessor, transform

# config.py has no models folder, so use the existing src/models package.
MODELS_DIR = getattr(config, "MODELS_DIR", config.PROJECT_ROOT / "src" / "models")


def _make_classifier(model_type: str, class_weight=None):
    """Build an unfitted classifier by name."""
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            class_weight=class_weight,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    if model_type == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=config.RANDOM_STATE,
        )
    raise ValueError(
        f"Unknown model_type: {model_type!r} (use 'random_forest' or 'logistic_regression')"
    )


def _model_path(model_type: str):
    return MODELS_DIR / f"nsl_kdd_{model_type}.joblib"


def split_data(X: pd.DataFrame, y: pd.Series,
               test_size: float = config.TEST_SIZE,
               random_state: int = config.RANDOM_STATE) -> tuple:
    """FIRST step, before any fitting. stratified train-test split.
    Returns (X_train, X_test, y_train, y_test) of RAW-CLEANED rows"""

    # NSL-KDD has attack types with only 1 row. sklearn cannot stratify a class
    # with 1 row, so for the stratification ONLY those rows share one "rare" group.
    # The real labels are not changed.
    counts = y.value_counts()
    too_rare = set(counts[counts < 2].index)
    strat = y.where(~y.isin(too_rare), "__rare__") if too_rare else y
    if too_rare:
        print(f"[split_data] {len(too_rare)} class(es) with 1 row grouped together "
              f"for stratification only: {sorted(too_rare)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat
    )
    print(f"[split_data] train {X_train.shape}, test {X_test.shape} "
          f"(test_size={test_size}, random_state={random_state})")
    return X_train, X_test, y_train, y_test


def train_model(X_train_t: pd.DataFrame, y_train: pd.Series,
                transformers: object,
                model_type: str = "random_forest",
                class_weight: str = None) -> object:
    """Train on the transformed (and, if used, resampled) TRAIN set.
    Saves model + transformers together in models/. Returns the model"""

    model = _make_classifier(model_type, class_weight)
    model.fit(X_train_t, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = _model_path(model_type)
    joblib.dump({"model": model, "transformers": transformers}, path)
    print(f"[train_model] trained {model_type} on {X_train_t.shape}; saved model + transformers")
    return model


def _rare_to_min(min_count: int):
    """Sampling strategy: lift classes with fewer than min_count rows up to min_count."""
    def strategy(y):
        return {c: min_count for c, n in Counter(y).items() if n < min_count}
    return strategy


def _cap_to(target: int):
    """Sampling strategy for SMOTE: lift every class below `target` rows up to `target`."""
    def strategy(y):
        return {c: target for c, n in Counter(y).items() if n < target}
    return strategy


def cross_validate_model(X_train: pd.DataFrame, y_train: pd.Series,
                         model_type: str = "random_forest", cv: int = 5) -> dict:
    """CV on TRAIN only. Preprocessing + SMOTE sit inside an imblearn Pipeline,
    so selection/scaling/resampling are re-fit inside each fold"""

    categorical_cols, numeric_cols = get_feature_types(X_train)
    # imblearn does not allow a Pipeline inside a Pipeline, so unpack member 2's steps
    prep_steps = list(build_preprocessor(categorical_cols, numeric_cols).steps)
    pipe = ImbPipeline(steps=prep_steps + [
        # very rare classes (<6 rows in a fold) first get duplicated so SMOTE can work
        ("rare_oversample", RandomOverSampler(
            sampling_strategy=_rare_to_min(6), random_state=config.RANDOM_STATE)),
        # lighter SMOTE for CV speed: small classes are raised to 500 rows
        ("smote", SMOTE(sampling_strategy=_cap_to(500), k_neighbors=5,
                        random_state=config.RANDOM_STATE)),
        ("clf", _make_classifier(model_type)),
    ])
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=config.RANDOM_STATE)

    with warnings.catch_warnings():
        # some attack types have fewer rows than the number of folds
        warnings.filterwarnings("ignore", message=".*least populated class.*")
        scores = cross_validate(
            pipe, X_train, y_train, cv=skf,
            scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
            n_jobs=1, error_score="raise",
        )

    result = {}
    for name in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
        vals = scores[f"test_{name}"]
        result[f"{name}_mean"] = float(vals.mean())
        result[f"{name}_std"] = float(vals.std())
    print(f"[cross_validate_model] {model_type}, {cv}-fold on TRAIN only: "
          f"accuracy {result['accuracy_mean']:.4f} +/- {result['accuracy_std']:.4f}, "
          f"f1_macro {result['f1_macro_mean']:.4f} +/- {result['f1_macro_std']:.4f}")
    return result


def load_model(model_type: str = "random_forest") -> tuple:
    """Load (model, transformers) saved together in models/"""
    path = _model_path(model_type)
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}. Run train_model first.")
    bundle = joblib.load(path)
    return bundle["model"], bundle["transformers"]


def predict_new(model: object, transformers: object, X_new: pd.DataFrame) -> pd.Series:
    """transform(X_new, transformers) then predict. Never refits (D)"""
    X_new_t = transform(X_new, transformers)
    return pd.Series(model.predict(X_new_t), index=X_new.index, name=config.NSL_KDD_TARGET)
