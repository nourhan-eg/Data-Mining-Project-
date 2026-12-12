"""
evaluate.py - Member 5 (Regression - Evaluate)

Evaluation metrics (MSE, RMSE, R2) and residual diagnostic plot.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def evaluate_regression(y_true, y_pred) -> dict:
    """Return dict with mse, rmse, r2 (F)."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    result = {"mse": mse, "rmse": rmse, "r2": r2}
    print(f"[evaluate_regression] mse={mse:.4f}, rmse={rmse:.4f}, r2={r2:.4f}")
    return result


def plot_residuals(y_true, y_pred, save_path: str = None) -> None:
    """Plot residuals vs predicted values and residual distribution (G)."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    residuals = y_true_arr - y_pred_arr

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].scatter(y_pred_arr, residuals, alpha=0.4, s=18, color="#2c7fb0")
    axes[0].axhline(0, color="r", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("predicted")
    axes[0].set_ylabel("residual (actual - predicted)")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=30, color="#7fcdbb", edgecolor="#1e293b", alpha=0.85)
    axes[1].axvline(0, color="r", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("residual (actual - predicted)")
    axes[1].set_ylabel("count")
    axes[1].set_title("Residual Distribution")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluate] saved {save_path}")
    else:
        plt.show()
    plt.close(fig)
