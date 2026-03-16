from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .utils import ensure_dir, save_json, softmax_np


def compute_summary_metrics(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray | None = None) -> Dict[str, float]:
    accuracy = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
    }

    if probabilities is not None and probabilities.shape[1] == 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities[:, 1]))
        except ValueError:
            pass

    return metrics


def build_compute_metrics():
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        probabilities = softmax_np(logits)
        return compute_summary_metrics(labels, predictions, probabilities=probabilities)

    return compute_metrics


def _target_names(classes: Sequence[str]) -> List[str]:
    return [str(c) for c in classes]


def save_confusion_matrix(cm: np.ndarray, classes: Sequence[str], output_csv: Path, output_png: Path) -> None:
    ensure_dir(output_csv.parent)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(output_csv, encoding="utf-8")

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)


def build_prediction_table(
    source_df: pd.DataFrame,
    logits: np.ndarray,
    y_true: np.ndarray | None,
    classes: Sequence[str],
    text_column: str,
) -> pd.DataFrame:
    probabilities = softmax_np(logits)
    y_pred = np.argmax(probabilities, axis=-1)

    pred_labels = [classes[idx] for idx in y_pred]
    confidence = probabilities.max(axis=-1)

    pred_df = source_df.copy()
    pred_df["predicted_label"] = pred_labels
    pred_df["predicted_id"] = y_pred
    pred_df["confidence"] = confidence

    if y_true is not None:
        pred_df["true_id"] = y_true
        pred_df["true_label"] = [classes[idx] for idx in y_true]

    for idx, label in enumerate(classes):
        pred_df[f"prob_{label}"] = probabilities[:, idx]

    ordered_cols = []
    if text_column in pred_df.columns:
        ordered_cols.append(text_column)
    if "processed_text" in pred_df.columns and "processed_text" not in ordered_cols:
        ordered_cols.append("processed_text")
    if y_true is not None:
        ordered_cols.extend(["true_label", "predicted_label", "confidence"])
    else:
        ordered_cols.extend(["predicted_label", "confidence"])

    remaining_cols = [c for c in pred_df.columns if c not in ordered_cols]
    return pred_df[ordered_cols + remaining_cols]


def save_evaluation_artifacts(
    output_dir: str | Path,
    split_name: str,
    source_df: pd.DataFrame,
    logits: np.ndarray,
    label_ids: np.ndarray,
    classes: Sequence[str],
    text_column: str,
) -> Dict[str, float]:
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    probabilities = softmax_np(logits)
    y_pred = np.argmax(probabilities, axis=-1)
    y_true = np.array(label_ids)

    metrics = compute_summary_metrics(y_true, y_pred, probabilities=probabilities)
    save_json(metrics, output_dir / f"{split_name}_metrics.json")

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=_target_names(classes),
        output_dict=True,
        zero_division=0,
    )
    save_json(report_dict, output_dir / f"{split_name}_classification_report.json")

    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(output_dir / f"{split_name}_classification_report.csv", encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    save_confusion_matrix(
        cm,
        classes=_target_names(classes),
        output_csv=output_dir / f"{split_name}_confusion_matrix.csv",
        output_png=output_dir / f"{split_name}_confusion_matrix.png",
    )

    pred_df = build_prediction_table(
        source_df=source_df,
        logits=logits,
        y_true=y_true,
        classes=_target_names(classes),
        text_column=text_column,
    )
    pred_df.to_csv(output_dir / f"{split_name}_predictions.csv", index=False, encoding="utf-8")

    return metrics


def save_prediction_artifacts(
    output_path: str | Path,
    source_df: pd.DataFrame,
    logits: np.ndarray,
    classes: Sequence[str],
    text_column: str,
) -> pd.DataFrame:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    pred_df = build_prediction_table(
        source_df=source_df,
        logits=logits,
        y_true=None,
        classes=_target_names(classes),
        text_column=text_column,
    )
    if output_path.suffix.lower() == ".json":
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(pred_df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)
    else:
        pred_df.to_csv(output_path, index=False, encoding="utf-8")
    return pred_df
