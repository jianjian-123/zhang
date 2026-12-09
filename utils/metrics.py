"""Traceable classification, calibration, intervention, and grouping metrics for our method."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


def report_test_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Return paper table metrics from the fused predictions and confusion matrix."""
    final = metrics["final"]
    confusion = np.asarray(final["confusion_matrix"], dtype=np.float64)
    samples = confusion.sum()
    observed = float(confusion.trace() / samples)
    expected = float(confusion.sum(axis=0) @ confusion.sum(axis=1) / samples**2)
    return {
        **{f"{name}_f1_pct": 100 * score for name, score in final["per_class_f1"].items()},
        "macro_f1_pct": 100 * final["macro_f1"],
        "balanced_accuracy_pct": 100 * final["balanced_accuracy"],
        "overall_accuracy_pct": 100 * observed,
        "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else float("nan"),
    }


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Print classification metrics for the paper table.")
    parser.add_argument("metrics", type=Path, help="metrics JSON path, relative to the project root")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / args.metrics
    for name, value in report_test_metrics(json.loads(path.read_text(encoding="utf-8"))).items():
        precision = 4 if name == "cohen_kappa" else 2
        print(f"{name},{value:.{precision}f}")


def expected_calibration_error(
    logits: torch.Tensor, labels: torch.Tensor, bins: int = 15
) -> float:
    if bins <= 1:
        raise ValueError("ECE requires at least two bins")
    probability = logits.softmax(dim=1)
    confidence, prediction = probability.max(dim=1)
    correct = prediction.eq(labels).float()
    edges = torch.linspace(0, 1, bins + 1, device=logits.device)
    ece = logits.new_zeros(())
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (confidence > lower) & (confidence <= upper)
        if index == 0:
            mask = (confidence >= lower) & (confidence <= upper)
        if mask.any():
            ece = ece + mask.float().mean() * (
                correct[mask].mean() - confidence[mask].mean()
            ).abs()
    return float(ece)


def multiclass_brier_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probability = logits.softmax(dim=1)
    target = torch.nn.functional.one_hot(labels, logits.shape[1]).to(probability.dtype)
    return (probability - target).square().sum(dim=1).mean()


def brier_score(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float(multiclass_brier_loss(logits, labels))


def macro_f1_score(labels: torch.Tensor, predictions: torch.Tensor) -> float:
    return float(f1_score(labels.numpy(), predictions.numpy(), average="macro", zero_division=0))


def classification_metrics(
    logits: torch.Tensor, labels: torch.Tensor, class_names: list[str]
) -> dict[str, Any]:
    prediction = logits.argmax(dim=1)
    y_true = labels.numpy()
    y_pred = prediction.numpy()
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    per_class_accuracy = {}
    per_class_f1 = {}
    class_f1 = f1_score(
        y_true, y_pred, labels=np.arange(len(class_names)), average=None, zero_division=0
    )
    for index, name in enumerate(class_names):
        denominator = matrix[index].sum()
        per_class_accuracy[name] = float(matrix[index, index] / denominator) if denominator else 0.0
        per_class_f1[name] = float(class_f1[index])
    return {
        "accuracy": float((prediction == labels).float().mean()),
        "macro_f1": macro_f1_score(labels, prediction),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class_accuracy": per_class_accuracy,
        "per_class_f1": per_class_f1,
        "confusion_matrix": matrix.tolist(),
    }


def candidate_recall(
    visual_logits: torch.Tensor, labels: torch.Tensor, maximum_k: int = 3
) -> dict[str, float]:
    order = visual_logits.argsort(dim=1, descending=True)
    return {
        f"candidate_recall_at_{k}": float((order[:, :k] == labels[:, None]).any(dim=1).float().mean())
        for k in range(1, min(maximum_k, visual_logits.shape[1]) + 1)
    }


def knowledge_ranking(class_logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    order = class_logits.argsort(dim=1, descending=True)
    rank = (order == labels[:, None]).nonzero(as_tuple=False)[:, 1] + 1
    return {
        "knowledge_top1": float((rank <= 1).float().mean()),
        "knowledge_top3": float((rank <= min(3, class_logits.shape[1])).float().mean()),
        "knowledge_mean_rank": float(rank.float().mean()),
    }


def correction_metrics(
    visual_logits: torch.Tensor, final_logits: torch.Tensor, labels: torch.Tensor
) -> dict[str, int]:
    visual_correct = visual_logits.argmax(dim=1).eq(labels)
    final_correct = final_logits.argmax(dim=1).eq(labels)
    corrected = (~visual_correct) & final_correct
    harmed = visual_correct & (~final_correct)
    return {
        "visual_correct": int(visual_correct.sum()),
        "final_correct": int(final_correct.sum()),
        "corrected": int(corrected.sum()),
        "harmed": int(harmed.sum()),
        "net_correction": int(corrected.sum() - harmed.sum()),
    }


def gate_statistics(gate: torch.Tensor) -> dict[str, float]:
    gate = gate.flatten().float()
    quantiles = torch.quantile(gate, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    return {
        "mean": float(gate.mean()),
        "std": float(gate.std(unbiased=False)),
        "min": float(quantiles[0]),
        "q25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "q75": float(quantiles[3]),
        "max": float(quantiles[4]),
    }


def grouped_performance(
    labels: torch.Tensor,
    predictions: torch.Tensor,
    acquisition_ids: list[str],
    attitudes: list[float],
    incidences: list[float],
    polarizations: list[str],
) -> dict[str, Any]:
    correct = predictions.eq(labels).numpy()
    labels_np = labels.numpy()
    predictions_np = predictions.numpy()

    def summarize(groups: dict[str, list[int]]) -> dict[str, Any]:
        result = {}
        for name, indices in sorted(groups.items()):
            if not indices:
                continue
            result[name] = {
                "samples": len(indices),
                "accuracy": float(correct[indices].mean()),
                "macro_f1": float(
                    f1_score(
                        labels_np[indices], predictions_np[indices], average="macro", zero_division=0
                    )
                ),
            }
        return result

    acquisition_groups: dict[str, list[int]] = defaultdict(list)
    attitude_groups: dict[str, list[int]] = defaultdict(list)
    incidence_groups: dict[str, list[int]] = defaultdict(list)
    polarization_groups: dict[str, list[int]] = defaultdict(list)
    for index, (acquisition, attitude, incidence, polarization) in enumerate(
        zip(acquisition_ids, attitudes, incidences, polarizations)
    ):
        acquisition_groups[acquisition].append(index)
        attitude_low = int(float(attitude) // 90) * 90
        attitude_groups[f"[{attitude_low},{attitude_low + 90})"].append(index)
        incidence_low = int(float(incidence) // 10) * 10
        incidence_groups[f"[{incidence_low},{incidence_low + 10})"].append(index)
        polarization_groups[str(polarization)].append(index)
    acquisition = summarize(acquisition_groups)
    worst = min(acquisition.items(), key=lambda item: item[1]["accuracy"]) if acquisition else None
    return {
        "by_attitude_angle_deg": summarize(attitude_groups),
        "by_incidence_angle_deg": summarize(incidence_groups),
        "by_polarization": summarize(polarization_groups),
        "by_acquisition_id": acquisition,
        "worst_acquisition": {"acquisition_id": worst[0], **worst[1]} if worst else None,
    }

if __name__ == "__main__":
    main()
