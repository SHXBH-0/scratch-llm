"""
Calculator Tool for Machine Learning Metrics.
Computes classification and regression evaluation metrics from confusion matrix components or value arrays.
"""

import math
from typing import Dict, Any, List, Optional
from src.safety.validation import validate_confusion_matrix_values

def calculate_metric(
    metric_type: str,
    tp: Optional[float] = None,
    fp: Optional[float] = None,
    fn: Optional[float] = None,
    tn: Optional[float] = None,
    y_true: Optional[List[float]] = None,
    y_pred: Optional[List[float]] = None
) -> Dict[str, Any]:
    """
    Calculate machine learning evaluation metric.
    Supported: precision, recall, f1_score, accuracy, specificity, mse, rmse, mae, r2, all_classification.
    """
    m_type = metric_type.lower().strip()

    # Classification Metrics
    if m_type in ["precision", "recall", "f1_score", "accuracy", "specificity", "all_classification"]:
        if None in (tp, fp, fn, tn):
            return {"error": "Missing confusion matrix parameters. Requires tp, fp, fn, tn."}

        is_valid, err = validate_confusion_matrix_values(tp, fp, fn, tn)
        if not is_valid:
            return {"error": err}

        total = tp + tn + fp + fn
        if total == 0:
            return {"error": "Total number of samples cannot be 0."}

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / total
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        res = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "total_samples": total,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "specificity": round(specificity, 4)
        }

        if m_type == "all_classification":
            return res
        return {
            "metric": m_type,
            "value": res[m_type],
            "formula_breakdown": res
        }

    # Regression Metrics
    elif m_type in ["mse", "rmse", "mae", "r2"]:
        if not y_true or not y_pred or len(y_true) != len(y_pred):
            return {"error": "y_true and y_pred must be non-empty lists of identical length."}

        n = len(y_true)
        errors = [yt - yp for yt, yp in zip(y_true, y_pred)]
        abs_errors = [abs(e) for e in errors]
        sq_errors = [e ** 2 for e in errors]

        mae = sum(abs_errors) / n
        mse = sum(sq_errors) / n
        rmse = math.sqrt(mse)

        # R2 score
        mean_y = sum(y_true) / n
        ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
        ss_res = sum(sq_errors)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        metrics = {
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "num_samples": n
        }
        return {
            "metric": m_type,
            "value": metrics[m_type],
            "all_regression_metrics": metrics
        }

    else:
        return {"error": f"Unsupported metric type '{metric_type}'. Supported: precision, recall, f1_score, accuracy, specificity, mse, rmse, mae, r2."}
