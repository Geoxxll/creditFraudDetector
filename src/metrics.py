from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, roc_curve, confusion_matrix
)

def sigmoid_numpy(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))

def eval_binary_classification(y_true: np.ndarray, logits: np.ndarray, threshold: float = 0.5):
    """
    输入真实标签(0/1)与 logits，返回多种指标。
    """
    probs = sigmoid_numpy(logits)
    preds = (probs >= threshold).astype(int)

    acc = accuracy_score(y_true, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, preds, average="binary", zero_division=0
    )
    try:
        auc = roc_auc_score(y_true, probs)
    except ValueError:
        auc = float("nan")

    cm = confusion_matrix(y_true, preds)
    return {
        "acc": acc, "precision": precision, "recall": recall, "f1": f1, "auc": auc, "cm": cm,
        "probs": probs, "preds": preds
    }

from pathlib import Path
import matplotlib.pyplot as plt

def plot_loss(history, test_history, out_path="../results/loss_curve.png"):
    Path("../results").mkdir(exist_ok=True)

    plt.figure()
    plt.plot(history, label="Train loss")
    plt.plot(test_history, label="Test loss")

    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.title("Training vs Test Loss Curve")
    plt.legend() 

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def plot_roc(y_true: np.ndarray, probs: np.ndarray, out_path="results/roc_curve.png"):
    Path("results").mkdir(exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, probs)
    plt.figure()
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0,1], [0,1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()