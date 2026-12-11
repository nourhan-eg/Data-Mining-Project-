"""
preprocess.py - Member 2 (Classification — Preprocessing)

Leakage-free sklearn preprocessing and SMOTE resampling for NSL-KDD.
All fitted objects (imputer, one-hot encoder, scaler, SelectKBest) are fit
on X_train/y_train only and returned as a single picklable sklearn Pipeline.
"""

import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.classification.clean import get_feature_types


def build_preprocessor(categorical_cols: list, numeric_cols: list, k: int = 20) -> object:

    transformers_list = []
    # create the numeric_cols pipline
    if numeric_cols:
        numeric_pipe = Pipeline(
            steps=[
                # if there is missing values-> replace with the median
                ("imputer", SimpleImputer(strategy="median")),
                # to make the feature in the relevant scale
                ("scaler", StandardScaler()),
            ]
        )
        transformers_list.append(("num", numeric_pipe, list(numeric_cols)))

    # create the categorical_cols pipline
    if categorical_cols:
        categorical_pipe = Pipeline(
            steps=[
                # if there is missing values-> replace with the most frequent value
                ("imputer", SimpleImputer(strategy="most_frequent")),
                # encoding the category fields
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers_list.append(("cat", categorical_pipe, list(categorical_cols)))

    column_transformer = ColumnTransformer(
        transformers=transformers_list,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", column_transformer),
            # compute the different with values , remove any feature with variance =0
            ("variance", VarianceThreshold(threshold=0.0)),
            # select the best 20 column
            ("selector", SelectKBest(score_func=f_classif, k=k)),
        ]
    )
    pipeline.set_output(transform="pandas")
    return pipeline


def _resolve_feature_types(X_train: pd.DataFrame) -> tuple[list, list]:
    """Identify categorical and numeric columns using clean.get_feature_types."""
    categorical_cols, numeric_cols = get_feature_types(X_train)

    # ensure the numeric columns is numeric values
    extra_cat = [
        c for c in numeric_cols
        if not pd.api.types.is_numeric_dtype(X_train[c])
    ]
    if extra_cat:
        categorical_cols = categorical_cols + extra_cat
        numeric_cols = [c for c in numeric_cols if c not in extra_cat]
    return categorical_cols, numeric_cols


def fit_preprocess(X_train: pd.DataFrame, y_train: pd.Series, k: int = 20) -> object:
    """Fit encoder + scaler + selector on TRAIN ONLY.
    Returns the fitted transformers object (saved by member 3 in models/)"""

    categorical_cols, numeric_cols = _resolve_feature_types(X_train)
    pipeline = build_preprocessor(categorical_cols, numeric_cols, k=k)

    # Fit up to variance threshold first so k is safely bounded by active features
    pre_steps = Pipeline(pipeline.steps[:-1])
    pre_steps.set_output(transform="pandas")
    X_pre = pre_steps.fit_transform(X_train, y_train)

    selector = pipeline.named_steps["selector"]
    if isinstance(k, int) and k > X_pre.shape[1]:
        print(f"[fit_preprocess] clamping k from {k} to {X_pre.shape[1]} available features")
        selector.set_params(k=X_pre.shape[1])

    selector.fit(X_pre, y_train)
    fitted = Pipeline(
        steps=[
            ("preprocessor", pre_steps.named_steps["preprocessor"]),
            ("variance", pre_steps.named_steps["variance"]),
            ("selector", selector),
        ]
    )
    fitted.set_output(transform="pandas")

    selected = list(fitted.get_feature_names_out())
    print(
        f"[fit_preprocess] fit on {X_train.shape[0]} rows "
        f"({X_pre.shape[1]} non-constant features -> selected top {len(selected)})"
    )
    return fitted


def transform(X: pd.DataFrame, transformers: object) -> pd.DataFrame:
    """Apply the fitted transformers to any rows (train, test, new). Never refits"""

    result = transformers.transform(X)
    if isinstance(result, pd.DataFrame):
        return result

    feature_names = (
        list(transformers.get_feature_names_out())
        if hasattr(transformers, "get_feature_names_out")
        else [f"f_{i}" for i in range(result.shape[1])]
    )
    return pd.DataFrame(result, columns=feature_names, index=X.index)


def resample_train(
    X_train_t: pd.DataFrame,
    y_train: pd.Series,
    method: str = "smote",
    random_state: int = config.RANDOM_STATE,
) -> tuple:

    # Normalization
    method_norm = method.lower().strip()

    if method_norm == "none":
        return X_train_t.copy(), y_train.copy()

    if method_norm in ("random", "oversample", "random_oversample"):
        sampler = RandomOverSampler(random_state=random_state)
        X_res, y_res = sampler.fit_resample(X_train_t, y_train)


    elif method_norm == "smote":
        #generate Synthetic Samples
        class_counts = y_train.value_counts()
        min_count = int(class_counts.min())
        X_work, y_work = X_train_t, y_train

        if min_count < 2:
            # SMOTE cannot interpolate singleton classes; pre-upsample ultra-rare (<6) classes first
            target_min = 6
            rare_strategy = {
                cls: target_min for cls, cnt in class_counts.items() if cnt < target_min
            }
            print(
                f"[resample_train] pre-upsampling {len(rare_strategy)} ultra-rare class(es) "
                f"(<{target_min} samples) before SMOTE"
            )
            ros = RandomOverSampler(sampling_strategy=rare_strategy, random_state=random_state)
            X_work, y_work = ros.fit_resample(X_work, y_work)
            k_neighbors = 5
        else:
            k_neighbors = min(5, min_count - 1)

        smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
        X_res, y_res = smote.fit_resample(X_work, y_work)
    else:
        raise ValueError(
            f"Unsupported resampling method: {method!r} "
            f"(expected 'smote', 'random_oversample', or 'none')"
        )

    if not isinstance(X_res, pd.DataFrame):
        X_res = pd.DataFrame(X_res, columns=X_train_t.columns)
    if not isinstance(y_res, pd.Series):
        y_res = pd.Series(y_res, name=y_train.name)
    else:
        y_res.name = y_train.name

    print(
        f"[resample_train] ({method_norm}) {len(X_train_t)} -> {len(X_res)} rows "
        f"across {y_res.nunique()} classes"
    )
    return X_res, y_res
