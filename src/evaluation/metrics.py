import numpy as np


def compute_classification_metrics(y_true, y_pred, activity_names):
    """Compute overall accuracy, macro F1, and per-class F1."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    K = len(activity_names)

    acc = float(np.mean(y_true == y_pred))

    # Confusion matrix: rows = true, cols = predicted
    cm = np.bincount(y_true * K + y_pred, minlength=K * K).reshape(K, K)

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1_per_class = np.where(denom > 0, 2.0 * tp / denom, 0.0)

    per_class_f1 = {activity_names[i]: float(f1_per_class[i]) for i in range(K)}
    macro_f1 = float(np.mean(f1_per_class))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }
