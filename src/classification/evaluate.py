"""
evaluate.py - Member 3 (Classification - Evaluate)

Metrics and plots for NSL-KDD. NSL-KDD here has many attack types (multi-class),
so precision / recall / F1 are weighted averages and ROC-AUC is one-vs-rest.
Always call these on the untouched, never-resampled X_test.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize


def _finish(fig, save_path=None) -> None:
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluate] saved {save_path}")
    else:
        plt.show()
    plt.close(fig)


def _proba_and_classes(y_proba, classes=None):
    """Return (proba ndarray, classes list). A DataFrame carries its own class names."""
    if isinstance(y_proba, pd.DataFrame):
        return y_proba.to_numpy(), list(y_proba.columns)
    if classes is None:
        raise ValueError("Pass classes=model.classes_ when y_proba is a plain array")
    return np.asarray(y_proba), list(classes)


def _present(y_true, proba, classes):
    """Keep only classes that appear in y_true (ROC-AUC is undefined for the others)."""
    y_true = np.asarray(y_true)
    keep = [i for i, c in enumerate(classes)
            if (y_true == c).any() and (y_true != c).any()]
    return y_true, proba[:, keep], [classes[i] for i in keep]


def evaluate_classification(y_true, y_pred, y_proba=None, classes=None) -> dict:
    """Returns dict: accuracy, precision, recall, f1, roc_auc (F).
    Call on the untouched, never-resampled X_test.
    y_proba: DataFrame (columns = class names) or array with classes=model.classes_."""

    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "roc_auc": None,
    }
    if y_proba is not None:
        proba, cls = _proba_and_classes(y_proba, classes)
        yt, proba, cls = _present(y_true, proba, cls)
        if len(cls) >= 2:
            # keep only the present classes and re-normalise so each row sums to 1
            proba = proba / np.clip(proba.sum(axis=1, keepdims=True), 1e-12, None)
            mask = np.isin(yt, cls)
            if len(cls) == 2:
                result["roc_auc"] = roc_auc_score(yt[mask] == cls[1], proba[mask, 1])
            else:
                result["roc_auc"] = roc_auc_score(
                    yt[mask], proba[mask], multi_class="ovr", average="weighted", labels=cls)
    print("[evaluate_classification] " +
          ", ".join(f"{k}={v:.4f}" for k, v in result.items() if v is not None))
    return result


def plot_confusion_matrix(y_true, y_pred, save_path: str = None) -> None:
    """Confusion matrix plot (E/G)"""
    labels = sorted(set(np.asarray(y_true)) | set(np.asarray(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    # row-normalised version shows rare classes fairly; counts are printed when small
    cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    size = max(7, 0.45 * len(labels) + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(cm_norm, annot=(cm if len(labels) <= 12 else False), fmt="d" if len(labels) <= 12 else "",
                cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax,
                cbar_kws={"label": "share of true class"}, vmin=0, vmax=1)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title("Confusion Matrix (row-normalised)")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    _finish(fig, save_path)


def plot_roc_curve(y_true, y_proba, save_path: str = None, classes=None) -> None:
    """ROC curve plot (G)"""
    proba, cls = _proba_and_classes(y_proba, classes)
    yt, proba, cls = _present(y_true, proba, cls)
    fig, ax = plt.subplots(figsize=(7, 6))
    if len(cls) == 2:
        mask = np.isin(yt, cls)
        fpr, tpr, _ = roc_curve(yt[mask] == cls[1], proba[mask, 1])
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(yt[mask] == cls[1], proba[mask, 1]):.3f}")
    else:
        mask = np.isin(yt, cls)
        yt, proba = yt[mask], proba[mask]
        Y = label_binarize(yt, classes=cls)
        support = Y.sum(axis=0)
        shown = np.argsort(-support)[:6]  # label only the 6 biggest classes
        for i in shown:
            fpr, tpr, _ = roc_curve(Y[:, i], proba[:, i])
            auc = roc_auc_score(Y[:, i], proba[:, i])
            ax.plot(fpr, tpr, label=f"{cls[i]} (AUC {auc:.3f})")
        fpr, tpr, _ = roc_curve(Y.ravel(), proba.ravel())
        ax.plot(fpr, tpr, "k-", lw=2.5,
                label=f"micro-average (AUC {roc_auc_score(Y.ravel(), proba.ravel()):.3f})")
    ax.plot([0, 1], [0, 1], "r--", label="random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (one-vs-rest)")
    ax.legend(loc="lower right", fontsize=8)
    _finish(fig, save_path)
