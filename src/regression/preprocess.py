"""
preprocess.py - Member 4 (Regression - Preprocessing)

Prepare the Student Performance data for the regression model.
"""

import pandas as pd

import config
from src.common.preprocessing import (
    remove_duplicates,
    handle_missing,
    handle_outliers,
    scale_features,
)


def encode_student_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode text columns in the student data (Yes -> 1, No -> 0)"""
    df = df.copy()
    df["Extracurricular Activities"] = df["Extracurricular Activities"].map({"Yes": 1, "No": 0})
    return df


def check_feature_correlation(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Correlation of every feature with the target"""
    corr = X.corrwith(y)
    table = pd.DataFrame({"feature": corr.index, "correlation": corr.values})
    table["abs_correlation"] = table["correlation"].abs()
    table = table.sort_values("abs_correlation", ascending=False).reset_index(drop=True)
    return table


def preprocess_student(df: pd.DataFrame) -> tuple:
    """Full cleaning + encoding + scaling. Returns (X, y) and saves student_clean.csv"""
    target = config.STUDENT_TARGET

    # 1. cleaning
    df = remove_duplicates(df)
    df = handle_missing(df)

    # 2. encoding
    df = encode_student_features(df)

    # 3. split features and target
    X = df.drop(columns=[target])
    y = df[target]

    # 4. outliers and scaling for numeric columns
    numeric_cols = [
        "Hours Studied",
        "Previous Scores",
        "Sleep Hours",
        "Sample Question Papers Practiced",
    ]
    X = handle_outliers(X, numeric_cols)
    X = scale_features(X, numeric_cols, method="standard")

    # 5. feature selection: drop features with very weak correlation
    corr_table = check_feature_correlation(X, y)
    print(corr_table)
    weak = corr_table[corr_table["abs_correlation"] < 0.01]["feature"].tolist()
    if weak:
        print("Dropped weak features:", weak)
        X = X.drop(columns=weak)

    # 6. save
    clean_df = X.copy()
    clean_df[target] = y
    clean_df.to_csv(config.CLEAN_STUDENT, index=False)
    print("Saved:", config.CLEAN_STUDENT, clean_df.shape)

    return X, y
