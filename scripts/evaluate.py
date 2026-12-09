#!/usr/bin/env python3
"""Evaluate a frozen checkpoint for our method under traceable knowledge interventions."""

from __future__ import annotations

import argparse
import numpy as np
import csv
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.common import (
    COMPATIBLE_METHOD_NAMES,
    METHOD_NAME,
    build_loader, build_model, load_config, move_batch, move_support_priors,
    normalize_legacy_config,
    project_path, project_relative_path, set_seed,
)
from utils.metrics import (
    brier_score,
    candidate_recall,
    classification_metrics,
    correction_metrics,
    expected_calibration_error,
    gate_statistics,
    grouped_performance,
    knowledge_ranking,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Relative paths are interpreted from the project root."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--knowledge-mode",
        choices=("correct", "shuffled", "partial", "partial_missing", "missing", "oracle"),
        default="correct",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--metadata-mode", choices=("correct", "shuffled"), default="correct"
    )
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--evaluation-tag", type=str, default="")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def _attribute_metrics(stored: dict[str, Any], knowledge) -> dict[str, Any]:
    labels = stored["labels"]
    target_mean = knowledge.continuous_mean[labels]
    target_variance = knowledge.continuous_variance[labels]
    valid = knowledge.continuous_valid[labels]
    predicted_mean = stored["continuous_mean"]
    predicted_variance = stored["continuous_logvar"].exp()
    total_variance = predicted_variance + target_variance + 1e-6
    continuous = {}
    for index, name in enumerate(knowledge.continuous_names):
        mask = valid[:, index]
        difference = predicted_mean[mask, index] - target_mean[mask, index]
        nll = 0.5 * (
            difference.square() / total_variance[mask, index]
            + total_variance[mask, index].log()
        )
        continuous[name] = {
            "mae": float(difference.abs().mean()),
            "probabilistic_nll": float(nll.mean()),
            "predicted_variance_mean": float(predicted_variance[mask, index].mean()),
        }
    categorical = {}
    for name in knowledge.categorical_names:
        active = bool(knowledge.reasoning_active[knowledge.attribute_to_index[name]])
        if not active:
            categorical[name] = {"reasoning_active": False, "macro_f1": None}
            continue
        target = knowledge.categorical_prototypes[name][labels]
        prediction = stored["categorical_logits"][name].argmax(dim=1)
        mask = knowledge.categorical_valid[name][labels]
        categorical[name] = {
            "reasoning_active": True,
            "accuracy": float(prediction[mask].eq(target[mask]).float().mean()),
            "macro_f1": float(
                f1_score(
                    target[mask].numpy(), prediction[mask].numpy(), average="macro", zero_division=0
                )
            ),
        }
    return {"continuous": continuous, "categorical": categorical}


def _conditional_gate(stored: dict[str, Any]) -> dict[str, Any]:
    labels = stored["labels"]
    visual = stored["visual_logits"].argmax(dim=1)
    final = stored["final_logits"].argmax(dim=1)
    masks = {
        "all": torch.ones_like(labels, dtype=torch.bool),
        "visual_correct": visual.eq(labels),
        "visual_incorrect": ~visual.eq(labels),
        "corrected": visual.ne(labels) & final.eq(labels),
        "harmed": visual.eq(labels) & final.ne(labels),
    }
    result = {}
    for name, mask in masks.items():
        result[name] = (
            {"samples": int(mask.sum()), **gate_statistics(stored["gate"][mask])}
            if mask.any()
            else {"samples": 0}
        )
    return result


def evaluate(args, config, model, knowledge, loader, output_dir, *, on_attribute_predictions=None):
    model.eval()
    intervention = config["intervention"]
    stored: dict[str, Any] = {
        "labels": [], "visual_logits": [], "final_logits": [], "class_knowledge_logits": [],
        "continuous_mean": [], "continuous_logvar": [], "gate": [], "candidate_indices": [],
        "categorical_logits": {name: [] for name in knowledge.categorical_names},
        "sample_ids": [], "acquisition_ids": [], "attitudes": [], "incidences": [],
        "polarizations": [], "per_attribute_evidence": [],
        "aisr": [], "blr": [], "prior_valid": [],
    }
    started = time.perf_counter()
    attention_config = config.get("support_attention", {})
    device = next(model.parameters()).device
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            amplitude, labels = move_batch(batch, device)
            override = knowledge.intervention(
                args.knowledge_mode,
                seed=args.seed,
                partial_attributes=intervention["partial_attributes"],
                masking_probability=float(intervention["attribute_masking_probability"]),
                device=labels.device,
            )
            if args.knowledge_mode == "oracle":
                override["oracle_labels"] = labels
            params = batch["params"]
            if args.metadata_mode == "shuffled":
                generator = torch.Generator(device="cpu")
                generator.manual_seed(args.seed + batch_index)
                permutation = torch.randperm(labels.shape[0], generator=generator)
                params = {
                    **params,
                    "attitude_angle_deg": torch.as_tensor(params["attitude_angle_deg"])[permutation],
                    "incidence_angle_deg": torch.as_tensor(params["incidence_angle_deg"])[permutation],
                    "polarization": [params["polarization"][int(index)] for index in permutation],
                }
            output = model(
                amplitude=amplitude,
                params=params,
                knowledge_override=override,
                **move_support_priors(batch, device),
            )
            for key in (
                "visual_logits", "final_logits", "class_knowledge_logits", "continuous_mean",
                "continuous_logvar", "gate", "candidate_indices",
                "per_attribute_evidence",
            ):
                stored[key].append(output[key].detach().float().cpu())
            stored["labels"].append(labels.cpu())
            for name in knowledge.categorical_names:
                stored["categorical_logits"][name].append(
                    output["categorical_logits"][name].detach().float().cpu()
                )
            if "aisr" in output:
                stored["aisr"].append(output["aisr"].detach().float().cpu())
                stored["blr"].append(output["blr"].detach().float().cpu())
                stored["prior_valid"].append(batch["prior_valid"].detach().bool().cpu())
            stored["sample_ids"].extend(batch["sample_id"])
            stored["acquisition_ids"].extend(batch["acquisition_id"])
            stored["attitudes"].extend(torch.as_tensor(batch["params"]["attitude_angle_deg"]).tolist())
            stored["incidences"].extend(torch.as_tensor(batch["params"]["incidence_angle_deg"]).tolist())
            stored["polarizations"].extend(list(batch["params"]["polarization"]))
    for key in (
        "labels", "visual_logits", "final_logits", "class_knowledge_logits", "continuous_mean",
        "continuous_logvar", "gate", "candidate_indices",
        "per_attribute_evidence",
    ):
        stored[key] = torch.cat(stored[key])
    for name in knowledge.categorical_names:
        stored["categorical_logits"][name] = torch.cat(stored["categorical_logits"][name])
    if on_attribute_predictions is not None:
        on_attribute_predictions(stored, knowledge)

    attention_metrics = None
    if stored["aisr"]:
        aisr = torch.cat(stored["aisr"])
        blr = torch.cat(stored["blr"])
        prior_valid = torch.cat(stored["prior_valid"])
        uses_prior = attention_config.get("variant") in {"R2", "R3", "R4", "R5"}
        attention_metrics = {
            "prediction_forward_uses_prior": uses_prior,
            "offline_prior_analysis_only": not uses_prior,
            "valid_samples": int(prior_valid.sum()),
            "per_attribute": {
                name: {
                    "aisr": float(aisr[prior_valid, index].mean()),
                    "blr": float(blr[prior_valid, index].mean()),
                    "sum": float((aisr[prior_valid, index] + blr[prior_valid, index]).mean()),
                }
                for index, name in enumerate(knowledge.attribute_names)
            },
        }

    labels = stored["labels"].long()
    np.savez_compressed(output_dir / "logits.npz", labels=stored["labels"].numpy(),
                        visual_logits=stored["visual_logits"].numpy(), final_logits=stored["final_logits"].numpy(),
                        sample_ids=np.asarray(stored["sample_ids"]), acquisition_ids=np.asarray(stored["acquisition_ids"]))
    visual = classification_metrics(stored["visual_logits"], labels, knowledge.class_names)
    final = classification_metrics(stored["final_logits"], labels, knowledge.class_names)
    metrics = {
        "method": METHOD_NAME,
        "split": args.split,
        "knowledge_mode": args.knowledge_mode,
        "prototype_path": config["knowledge"]["path"],
        "metadata_mode": args.metadata_mode,
        "oracle_non_deployable": args.knowledge_mode == "oracle",
        "samples": len(labels),
        "seconds": time.perf_counter() - started,
        "selection_prohibited": args.split == "test",
        "visual": visual,
        "final": final,
        **candidate_recall(stored["visual_logits"], labels, 3),
        **knowledge_ranking(stored["class_knowledge_logits"], labels),
        "corrections": correction_metrics(stored["visual_logits"], stored["final_logits"], labels),
        "gate": _conditional_gate(stored),
        "calibration": {
            "visual_ece": expected_calibration_error(
                stored["visual_logits"], labels, int(config["evaluation"]["ece_bins"])
            ),
            "final_ece": expected_calibration_error(
                stored["final_logits"], labels, int(config["evaluation"]["ece_bins"])
            ),
            "visual_brier": brier_score(stored["visual_logits"], labels),
            "final_brier": brier_score(stored["final_logits"], labels),
        },
        "attributes": _attribute_metrics(stored, knowledge),
        "support_attention": attention_metrics,
        "observation_groups": grouped_performance(
            labels,
            stored["final_logits"].argmax(dim=1),
            stored["acquisition_ids"],
            stored["attitudes"],
            stored["incidences"],
            stored["polarizations"],
        ),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    visual_probability = stored["visual_logits"].softmax(dim=1)
    final_probability = stored["final_logits"].softmax(dim=1)
    visual_prediction = stored["visual_logits"].argmax(dim=1)
    final_prediction = stored["final_logits"].argmax(dim=1)
    knowledge_prediction = stored["class_knowledge_logits"].argmax(dim=1)
    rows = []
    for index, sample_id in enumerate(stored["sample_ids"]):
        label = int(labels[index])
        pred_visual = int(visual_prediction[index])
        pred_final = int(final_prediction[index])
        rows.append(
            {
                "sample_id": sample_id,
                "acquisition_id": stored["acquisition_ids"][index],
                "gt": knowledge.class_names[label],
                "pred_visual": knowledge.class_names[pred_visual],
                "pred_final": knowledge.class_names[pred_final],
                "visual_confidence": float(visual_probability[index, pred_visual]),
                "final_confidence": float(final_probability[index, pred_final]),
                "candidate_classes": "|".join(
                    knowledge.class_names[int(value)] for value in stored["candidate_indices"][index]
                ),
                "knowledge_top1": knowledge.class_names[int(knowledge_prediction[index])],
                "gate": float(stored["gate"][index]),
                "corrected": pred_visual != label and pred_final == label,
                "harmed": pred_visual == label and pred_final != label,
                "attitude_angle_deg": stored["attitudes"][index],
                "incidence_angle_deg": stored["incidences"][index],
                "polarization": stored["polarizations"][index],
            }
        )
    with (output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    debug_limit = int(config["evaluation"]["debug_samples"])
    interesting = [index for index, row in enumerate(rows) if row["corrected"] or row["harmed"]]
    if len(interesting) < debug_limit:
        interesting.extend(index for index in range(len(rows)) if index not in set(interesting))
    debug = []
    for index in interesting[:debug_limit]:
        label = int(labels[index])
        prediction = int(final_prediction[index])
        debug.append(
            {
                **rows[index],
                "gt_attribute_evidence": {
                    name: float(stored["per_attribute_evidence"][index, label, attr_index])
                    for attr_index, name in enumerate(knowledge.attribute_names)
                },
                "predicted_attribute_evidence": {
                    name: float(stored["per_attribute_evidence"][index, prediction, attr_index])
                    for attr_index, name in enumerate(knowledge.attribute_names)
                },
            }
        )
    (output_dir / "debug_evidence.json").write_text(json.dumps(debug, indent=2), encoding="utf-8")
    return metrics


def load_evaluation_model(config, checkpoint, device):
    if checkpoint.get("method") not in COMPATIBLE_METHOD_NAMES or checkpoint.get("version") != 1:
        raise ValueError(f"Expected a version-1 checkpoint for {METHOD_NAME}")
    trained_config = normalize_legacy_config(deepcopy(checkpoint["config"]["config"]))
    config["knowledge"]["path"] = trained_config["knowledge"]["path"]
    matching = trained_config["model"].get("continuous_matching", "diagonal")
    if config["model"].get("continuous_matching", matching) != matching:
        raise ValueError("Evaluation config differs from checkpoint for model.continuous_matching")
    config["model"]["continuous_matching"] = matching
    if matching == "multivariate":
        for key in ("covariance_path", "covariance_reference_prototype_path"):
            config["knowledge"].pop(key, None)
            if key in trained_config["knowledge"]:
                config["knowledge"][key] = trained_config["knowledge"][key]
    for section, keys in {
        "dataset": ("validation_folds", "validation_fold", "split_seed"),
        "model": (
            "reasoning_enabled",
            "observation_conditioning_enabled",
            "fixed_gate",
            "candidate_topk",
        ),
        "observation": ("polarization_order",),
        "support_attention": ("enabled", "variant", "epsilon", "beta_mode", "beta", "alpha", "lambda_out"),
    }.items():
        if section not in config and section not in trained_config:
            continue
        if section not in config or section not in trained_config:
            raise ValueError(f"Evaluation config differs from checkpoint for section {section}")
        for key in keys:
            if config[section][key] != trained_config[section][key]:
                raise ValueError(f"Evaluation config differs from checkpoint for {section}.{key}")
    model, knowledge, _ = build_model(config, device)
    if checkpoint["class_names"] != knowledge.class_names:
        raise ValueError("Checkpoint classifier order mismatch")
    if checkpoint["attribute_names"] != knowledge.attribute_names:
        raise ValueError("Checkpoint attribute order mismatch")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, knowledge


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    config = load_config(project_path(args.config))
    set_seed(args.seed)
    checkpoint_path = project_path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model, knowledge = load_evaluation_model(config, checkpoint, device)
    del checkpoint
    run_dir = checkpoint_path.parent.resolve()
    evaluation_name = (
        args.knowledge_mode
        if args.metadata_mode == "correct"
        else f"{args.knowledge_mode}__metadata-shuffled"
    )
    if args.evaluation_tag:
        if not args.evaluation_tag.replace("-", "").replace("_", "").isalnum():
            raise ValueError("evaluation-tag must contain only letters, digits, '-' or '_'")
        evaluation_name += f"__{args.evaluation_tag}"
    output_dir = (project_path(args.output_dir) if args.output_dir else
                  run_dir / "evaluations" / args.split / evaluation_name)
    output_dir.mkdir(parents=True, exist_ok=False)
    loader = build_loader(config, args.split, args.batch_size, args.num_workers)
    metrics = evaluate(args, config, model, knowledge, loader, output_dir)
    print(
        json.dumps(
            {
                "split": args.split,
                "knowledge_mode": args.knowledge_mode,
                "visual_macro_f1": metrics["visual"]["macro_f1"],
                "final_macro_f1": metrics["final"]["macro_f1"],
                "corrected": metrics["corrections"]["corrected"],
                "harmed": metrics["corrections"]["harmed"],
                "output_dir": project_relative_path(output_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
