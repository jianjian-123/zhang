#!/usr/bin/env python3
"""Train our method with grouped validation and deterministic knowledge interventions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from losses.probabilistic_attribute_loss import ProbabilisticAttributeLoss
from datasets.dataset import build_fair_csar_dataloader
from losses.our_method_loss import OurMethodLoss
from scripts.common import (
    METHOD_NAME,
    build_loader,
    build_model,
    build_train_val_datasets,
    ensure_output_dir,
    load_config,
    move_batch,
    move_support_priors,
    project_path,
    project_relative_path,
    set_seed,
    training_incidence_stats,
)
from utils.metrics import classification_metrics, expected_calibration_error, macro_f1_score
from utils.preserve_rng import preserve_rng_state
from utils.probabilistic_aircraft_knowledge import ProbabilisticAircraftKnowledgeBase
from utils.training_report import write_training_curves


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Relative paths are interpreted from the project root."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cuda-index", type=int)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--final-evaluation", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--epochs-frozen", type=int)
    parser.add_argument("--epochs-joint", type=int)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.add_argument("--max-test-batches", type=int)
    return parser.parse_args()


def set_visual_stage(model, joint: bool, last_blocks: int) -> str:
    for parameter in model.visual_model.parameters():
        parameter.requires_grad = False
    if not joint:
        return "visual_frozen"
    for parameter in model.visual_model.classifier.parameters():
        parameter.requires_grad = True
    amplitude = model.visual_model.amplitude_encoder
    if amplitude is not None and last_blocks > 0:
        blocks = amplitude.vit.encoder.layers
        for block in list(blocks)[-last_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in amplitude.vit.encoder.ln.parameters():
            parameter.requires_grad = True
    model.visual_model.feature_norm.requires_grad_(True)
    return f"joint_last_{last_blocks}_vit_blocks"


def build_optimizer(model, config: dict[str, Any]):
    visual_ids = {id(parameter) for parameter in model.visual_model.parameters()}
    visual = [parameter for parameter in model.parameters() if id(parameter) in visual_ids]
    new = [parameter for parameter in model.parameters() if id(parameter) not in visual_ids]
    groups = [
        {"params": visual, "lr": float(config["training"]["lr_visual"])},
        {"params": new, "lr": float(config["training"]["lr_new_modules"])},
    ]
    qlr = config["training"].get("lr_attention_queries")
    if qlr is not None:
        query = model.support_attention.attribute_queries
        for group in groups:
            group["params"] = [p for p in group["params"] if p is not query]
        groups.append({"params":[query], "lr":float(qlr)})
    head_params = list(model.visual_model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    for group in groups:group["params"]=[p for p in group["params"] if id(p) not in head_ids]
    groups.append({"params":head_params,"lr":float(config["training"]["lr_visual_classifier"])})
    return torch.optim.AdamW(
        groups,
        weight_decay=float(config["training"]["weight_decay"]),
    )


def build_scheduler(optimizer, training: dict[str, Any], epochs: int):
    schedule = training.get("learning_rate_schedule", {"type": "cosine"})
    schedule_type = str(schedule.get("type", "cosine"))
    if schedule_type == "warmup_cosine":
        warm = int(schedule.get("warmup_epochs", 3))
        if not 0 < warm < epochs:
            raise ValueError("warmup_epochs must lie between zero and total epochs")
        def factor(epoch):
            return ((epoch + 1) / warm if epoch < warm else
                    0.5 * (1 + math.cos(math.pi * (min(epoch, epochs) - warm) / (epochs - warm))))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    if schedule_type == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    if schedule_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs)
        )
    if schedule_type == "multistep":
        milestones = [int(value) for value in schedule["milestones"]]
        if milestones != sorted(set(milestones)):
            raise ValueError("learning-rate milestones must be sorted and unique")
        if not milestones or milestones[0] <= 0 or milestones[-1] >= epochs:
            raise ValueError("learning-rate milestones must fall within the run")
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=float(schedule["gamma"]),
        )
    raise ValueError(f"Unsupported learning-rate schedule: {schedule_type}")


def model_l2_sum_squares(model, weights_only: bool = True) -> torch.Tensor:
    parameters = [
        parameter.float()
        for parameter in model.parameters()
        if parameter.requires_grad and (not weights_only or parameter.ndim > 1)
    ]
    if not parameters:
        raise RuntimeError("L2 regularization found no trainable model parameters")
    return torch.stack([parameter.square().sum() for parameter in parameters]).sum()


def criterion_from_config(config, knowledge, train_dataset=None):
    loss = config["loss"]
    class_weights = None
    if bool(loss.get("class_balanced_attribute", False)):
        if train_dataset is None:
            raise ValueError("class-balanced auxiliary loss requires the training dataset")
        train_labels = torch.as_tensor(
            [record.label for record in train_dataset.records], dtype=torch.long
        )
        counts = torch.bincount(train_labels, minlength=knowledge.num_classes)
        if counts.shape != (knowledge.num_classes,) or torch.any(counts == 0):
            raise ValueError("class-balanced auxiliary loss requires every class in training")
        class_weights = counts.sum() / (knowledge.num_classes * counts.to(torch.float32))
    continuous_weight = float(loss.get("continuous_nll_weight", 1.0))
    categorical_weight = float(loss["categorical_weight"])
    if "lambda_attribute_continuous" in loss or "lambda_attribute_categorical" in loss:
        outer_weight = float(loss["lambda_attribute"])
        if outer_weight <= 0:
            raise ValueError("Explicit attribute contributions require a positive fixed outer weight")
        continuous_weight = float(loss.get("lambda_attribute_continuous", outer_weight * continuous_weight)) / outer_weight
        categorical_weight = float(loss.get("lambda_attribute_categorical", outer_weight * categorical_weight)) / outer_weight
    target_knowledge = knowledge
    if supervision_path := loss.get("attribute_supervision_path"):
        target_knowledge = ProbabilisticAircraftKnowledgeBase(
            project_path(supervision_path), expected_class_names=knowledge.class_names
        )
        if (
            target_knowledge.attribute_names != knowledge.attribute_names
            or target_knowledge.categorical_categories != knowledge.categorical_categories
        ):
            raise ValueError("Attribute supervision must preserve the model's attribute and category order")
    attribute = ProbabilisticAttributeLoss(
        target_knowledge,
        variance_floor=float(config["knowledge"]["likelihood_variance_floor"]),
        variance_regularizer=float(loss["attribute_variance_regularizer"]),
        categorical_weight=categorical_weight,
        continuous_weight=continuous_weight,
        class_weights=class_weights,
    )
    return OurMethodLoss(
        attribute,
        lambda_visual=float(loss["lambda_visual"]),
        lambda_attribute=float(loss["lambda_attribute"]),
        lambda_rank=float(loss["lambda_rank"]),
        lambda_intervention=float(loss["lambda_intervention"]),
        lambda_gate_corrupt=float(loss["lambda_gate_corrupt"]),
        lambda_calibration=float(loss["lambda_calibration"]),
        rank_margin=float(loss["rank_margin"]),
        intervention_margin=float(loss["intervention_margin"]),
    )


def run_epoch(
    model,
    loader,
    criterion,
    knowledge,
    config,
    device,
    optimizer,
    epoch,
    max_batches,
    *,
    macro_f1_only=False,
):
    training = optimizer is not None
    if training and criterion is None:
        raise ValueError("An optimizer requires a training criterion")
    model.train(training)
    totals: dict[str, float] = {}
    sample_count = 0
    branches = ("final_logits",) if macro_f1_only else ("final_logits", "visual_logits", "class_knowledge_logits")
    stored_logits = {branch: [] for branch in branches}
    stored_labels = []
    injection_count = 0
    started = time.perf_counter()
    use_bf16 = (
        config["training"]["mixed_precision"] == "bf16" and device.type == "cuda"
    )
    intervention = config["intervention"]
    modes = intervention["training_modes"]
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        amplitude, labels = move_batch(batch, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        correct_override = knowledge.intervention("correct", device=device)
        corrupt_override = None
        if training and intervention["enabled"]:
            mode = modes[(epoch * len(loader) + batch_index) % len(modes)]
            corrupt_override = knowledge.intervention(
                mode,
                seed=int(intervention.get("seed", config["training"]["seed"])) + epoch * 100000 + batch_index,
                partial_attributes=intervention["partial_attributes"],
                masking_probability=float(intervention["attribute_masking_probability"]),
                device=device,
            )
        losses = {}
        with torch.set_grad_enabled(training), torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            support_kwargs = move_support_priors(batch, device)
            output = model(
                amplitude=amplitude,
                params=batch["params"],
                candidate_labels=labels if training else None,
                knowledge_override=correct_override,
                **support_kwargs,
            )
            corrupt_output = None
            if corrupt_override is not None:
                corrupt_output = model(
                    amplitude=amplitude,
                    params=batch["params"],
                    candidate_labels=labels,
                    knowledge_override=corrupt_override,
                    **support_kwargs,
                )
            if criterion is not None:
                losses = criterion(
                    output,
                    labels,
                    corrupt_output,
                    balance_attribute=training,
                )
                lambda_out = float(config.get("support_attention", {}).get("lambda_out", 0.0))
                outside = output.get("outside_support_loss", losses["loss"] * 0.0)
                losses["loss_outside_support"] = outside
                losses["loss"] = losses["loss"] + lambda_out * outside
                l2_config = config.get("loss", {}).get("l2_regularization", {})
                if training and bool(l2_config.get("enabled", False)):
                    l2_sum_squares = model_l2_sum_squares(
                        model, weights_only=bool(l2_config.get("weights_only", True))
                    )
                    l2_penalty = 0.5 * float(l2_config["lambda"]) * l2_sum_squares
                    losses["loss_l2_sum_squares"] = l2_sum_squares
                    losses["loss_l2_regularization"] = l2_penalty
                    losses["loss"] = losses["loss"] + l2_penalty
                loss_cfg = config["loss"]
                attribute_weight = float(loss_cfg["lambda_attribute"])
                weights = {
                    "final": 1.0,
                    "visual": loss_cfg["lambda_visual"],
                    "attribute_continuous_nll": loss_cfg.get(
                        "lambda_attribute_continuous", attribute_weight * loss_cfg.get("continuous_nll_weight", 1.0)
                    ),
                    "attribute_categorical": loss_cfg.get(
                        "lambda_attribute_categorical", attribute_weight * loss_cfg["categorical_weight"]
                    ),
                    "variance_regularizer": attribute_weight * loss_cfg["attribute_variance_regularizer"],
                    "rank": loss_cfg["lambda_rank"],
                    "intervention": loss_cfg["lambda_intervention"],
                    "gate_corrupt": loss_cfg["lambda_gate_corrupt"],
                    "calibration_brier": loss_cfg["lambda_calibration"],
                    "outside_support": lambda_out,
                }
                losses.update({f"weighted_{name}": losses[f"loss_{name}"].detach() * weight
                               for name, weight in weights.items()})
        if training:
            losses["loss"].backward()
            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            if not gradients or not all(torch.isfinite(value).all() for value in gradients):
                raise FloatingPointError("Missing or non-finite gradients for our method")
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["training"]["gradient_clip_norm"])
            )
            optimizer.step()
        batch_size = labels.shape[0]
        sample_count += batch_size
        if not macro_f1_only:
            if "attribute_attention" in output:
                attention = output["attribute_attention"].detach().float().flatten(2).clamp_min(1e-12)
                spatial_cells = attention.shape[-1]
                losses["attention_entropy_normalized"] = -(attention * attention.log()).sum(-1).mean() / math.log(spatial_cells)
                losses["attention_peak_uniform_ratio"] = (attention.max(-1).values * spatial_cells).mean()
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
            injection_count += int(output["candidate_injection_needed"].sum())
        for branch in stored_logits:
            stored_logits[branch].append(output[branch].detach().float().cpu())
        stored_labels.append(labels.detach().cpu())
    if sample_count == 0:
        raise RuntimeError("No samples were processed")
    labels = torch.cat(stored_labels)
    final_logits = torch.cat(stored_logits["final_logits"])
    if macro_f1_only:
        return {"macro_f1": macro_f1_score(labels, final_logits.argmax(dim=1))}
    metrics = {name: value / sample_count for name, value in totals.items()}
    metrics.update(classification_metrics(final_logits, labels, knowledge.class_names))
    metrics["final_ece"] = expected_calibration_error(
        final_logits, labels, int(config["evaluation"]["ece_bins"])
    )
    probabilities = final_logits.softmax(dim=1)
    confidence, prediction = probabilities.max(dim=1)
    incorrect = prediction.ne(labels)
    metrics["final_mean_confidence"] = float(confidence.mean())
    metrics["final_mean_confidence_incorrect"] = (
        float(confidence[incorrect].mean()) if incorrect.any() else 0.0
    )
    for label, branch in (("visual", "visual_logits"), ("knowledge", "class_knowledge_logits")):
        metrics[f"{label}_macro_f1"] = classification_metrics(
            torch.cat(stored_logits[branch]), labels, knowledge.class_names
        )["macro_f1"]
    metrics["samples"] = sample_count
    metrics["seconds"] = time.perf_counter() - started
    metrics["candidate_gt_injection_fraction"] = injection_count / sample_count
    return metrics


def evaluate_selected_checkpoint(output, history, model, knowledge, config, device,
                                 val_loader, test_loader, batch_size, num_workers):
    best_record = max(history, key=lambda row: row["val"]["macro_f1"])
    checkpoint_path = output / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (checkpoint["epoch"] + 1 != best_record["epoch"]
            or checkpoint["best_grouped_val_macro_f1"] != best_record["val"]["macro_f1"]):
        raise RuntimeError("Saved checkpoint does not match the validation selection")
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    fp32_config = {
        **config, "training": {**config["training"], "mixed_precision": "fp32"}
    }
    if test_loader is None:
        test_loader = build_loader(config, "test", batch_size, num_workers)
    with torch.inference_mode():
        metrics = {
            split: run_epoch(model, loader, None, knowledge, fp32_config, device,
                             None, best_record["epoch"] - 1, None)
            for split, loader in (("val", val_loader), ("test", test_loader))
        }
    with checkpoint_path.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    summary = {
        "checkpoint": project_relative_path(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "selection_metric": "grouped validation fused macro-F1",
        "best_epoch": best_record["epoch"],
        "val_macro_f1_at_selection": best_record["val"]["macro_f1"],
        "evaluation_precision": "fp32",
        "test_macro_f1": metrics["test"]["macro_f1"],
        "metrics": metrics,
    }
    if "test" in best_record:
        peak = max(history, key=lambda row: row["test"]["macro_f1"])
        summary["per_epoch_test_observations"] = {
            "macro_f1_at_selection": best_record["test"]["macro_f1"],
            "maximum_macro_f1": peak["test"]["macro_f1"],
            "maximum_epoch": peak["epoch"],
        }
    temporary = output / "final_evaluation.tmp.json"
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(output / "final_evaluation.json")



def main() -> None:
    args = parse_args()
    if args.device != "cuda" and args.cuda_index is not None:
        raise ValueError("--cuda-index requires --device cuda")
    if args.final_evaluation and any(limit is not None for limit in (
        args.max_train_batches, args.max_val_batches, args.max_test_batches
    )):
        raise ValueError("--final-evaluation requires full train, validation, and test splits")
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    config = load_config(project_path(args.config))
    training = config["training"]
    seed = int(args.seed if args.seed is not None else training["seed"])
    batch_size = int(args.batch_size or training["batch_size"])
    num_workers = int(args.num_workers if args.num_workers is not None else training["num_workers"])
    epochs_frozen = int(
        args.epochs_frozen if args.epochs_frozen is not None else training["epochs_frozen_visual"]
    )
    epochs_joint = int(args.epochs_joint if args.epochs_joint is not None else training["epochs_joint"])
    save_last_checkpoint = bool(training.get("save_last_checkpoint", True))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device, args.cuda_index) if args.cuda_index is not None else torch.device(args.device)
    set_seed(seed)
    from_scratch = bool(training.get("from_scratch", False))
    initialization = training.get("initialization", "random" if from_scratch else "imagenet")
    if initialization not in ("random", "imagenet"):
        raise ValueError(f"Unknown initialization: {initialization}")
    full_network = bool(training.get("train_full_network", False))
    if from_scratch and (not full_network or epochs_frozen != 0):
        raise ValueError("From-scratch training requires the full network and zero frozen epochs")
    if initialization == "imagenet":
        hub = project_path("datasets/data/torch/hub")
        weights = hub / "checkpoints/vit_b_16-c867db91.pth"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing local ImageNet initialization weights: {project_relative_path(weights)}")
        torch.hub.set_dir(str(hub))
    output = ensure_output_dir(
        project_path(config["evaluation"]["output_root"]) / args.run_name
    )
    model, knowledge, lineage = build_model(
        config, device, amplitude_pretrained=initialization == "imagenet"
    )
    if warmstart_path := training.get("warmstart_checkpoint"):
        warm = torch.load(project_path(warmstart_path), map_location="cpu", weights_only=False)
        model.load_state_dict(warm["model"], strict=True)
        lineage = {
            "source": project_relative_path(warmstart_path),
            "source_epoch": warm["epoch"] + 1,
            "initialization": "validation_selected_A_finetune",
        }
        del warm
    train_dataset, val_dataset = build_train_val_datasets(config)
    train_loader = build_fair_csar_dataloader(
        train_dataset, batch_size, num_workers,
        class_balanced=bool(config["dataset"].get("class_balanced_sampler", False)),
        sampler_seed=seed,
    )
    val_loader = build_fair_csar_dataloader(val_dataset, batch_size, num_workers)
    test_loader = None
    with preserve_rng_state():
        train_eval_loader = build_fair_csar_dataloader(
            train_loader.dataset, batch_size, num_workers, shuffle_train=False
        )
    if bool(training.get("observe_test_each_epoch", False)):
        # Observational only; do not consume RNG streams used by training.
        with preserve_rng_state():
            test_loader = build_loader(config, "test", batch_size, num_workers)
    criterion = criterion_from_config(config, knowledge, train_loader.dataset).to(device)
    optimizer = build_optimizer(model, config)
    epochs = epochs_frozen + epochs_joint
    scheduler = build_scheduler(optimizer, training, epochs)
    _, _, train_stats = training_incidence_stats(config)
    effective = {
        "config": config,
        "effective": {
            "seed": seed,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "epochs_frozen_visual": epochs_frozen,
            "epochs_joint": epochs_joint,
            "device": str(device),
            "selection_split": "grouped_validation_only",
            "selection_metric": "macro_f1",
        },
        "checkpoint_lineage": lineage,
        "grouped_training_statistics": train_stats,
    }
    (output / "config.yaml").write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
    history = []
    best = -1.0
    best_epoch = 0
    for epoch in range(epochs):
        if full_network:
            model.requires_grad_(True)
            stage = "full_network"
        else:
            stage = set_visual_stage(
                model,
                joint=epoch >= epochs_frozen,
                last_blocks=int(training["unfreeze_last_vit_blocks"]),
            )
        learning_rates_used = [group["lr"] for group in optimizer.param_groups]
        train_metrics = run_epoch(
            model, train_loader, criterion, knowledge, config, device, optimizer,
            epoch, args.max_train_batches,
        )
        with preserve_rng_state(), torch.inference_mode():
            train_eval_metrics = run_epoch(
                model, train_eval_loader, criterion, knowledge, config, device, None,
                epoch, args.max_train_batches,
            )
        with torch.inference_mode():
            val_macro_f1 = run_epoch(
                model, val_loader, None, knowledge, config, device, None,
                epoch, args.max_val_batches,
                macro_f1_only=True,
            )["macro_f1"]
        test_macro_f1 = None
        if test_loader is not None:
            with preserve_rng_state(), torch.inference_mode():
                test_macro_f1 = run_epoch(
                    model, test_loader, None, knowledge, config, device, None,
                    epoch, args.max_test_batches,
                    macro_f1_only=True,
                )["macro_f1"]
        scheduler.step()
        record = {
            "epoch": epoch + 1,
            "visual_stage": stage,
            "learning_rates_used": learning_rates_used,
            "learning_rates": [group["lr"] for group in optimizer.param_groups],
            "train": train_eval_metrics,
            "train_sampled": train_metrics,
            "val": {"macro_f1": val_macro_f1},
        }
        if test_macro_f1 is not None:
            record["test"] = {"macro_f1": test_macro_f1}
        history.append(record)
        (output / "history.tmp.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (output / "history.tmp.json").replace(output / "history.json")
        rows = []
        for epoch_record in history:
            row = {"epoch": epoch_record["epoch"]}
            for split in ("train", "train_sampled", "val", "test"):
                row.update({
                    f"{split}_{key}": value
                    for key, value in epoch_record.get(split, {}).items()
                    if isinstance(value, (float, int))
                })
            row.update({
                f"lr_{index}": value
                for index, value in enumerate(epoch_record["learning_rates_used"])
            })
            rows.append(row)
        with (output / "metrics.tmp.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output / "metrics.tmp.csv").replace(output / "metrics.csv")
        checkpoint = {
            "method": METHOD_NAME,
            "version": 1,
            "epoch": epoch,
            "model": model.state_dict(),
            "criterion": criterion.state_dict(),
            "optimizer_omitted_for_storage": True,
            "scheduler": scheduler.state_dict(),
            "class_names": knowledge.class_names,
            "attribute_names": knowledge.attribute_names,
            "config": effective,
            "checkpoint_lineage": lineage,
            "best_grouped_val_macro_f1": max(best, val_macro_f1),
        }
        if save_last_checkpoint:
            torch.save(checkpoint, output / "last.pt")
        if val_macro_f1 > best:
            best = val_macro_f1
            best_epoch = epoch + 1
            torch.save(checkpoint, output / "best.tmp.pt")
            (output / "best.tmp.pt").replace(output / "best.pt")
            (output / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        write_training_curves(output, history, best_epoch)
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "stage": stage,
                    "train_loss": train_metrics["loss"],
                    "val_macro_f1": val_macro_f1,
                    "best_macro_f1": best,
                }
            ),
            flush=True,
        )
        patience = int(training.get("early_stopping_patience", 15))
        if epoch+1 >= int(training.get("min_epochs", 15)) and epoch+1-best_epoch >= patience:
            (output/"early_stopping.json").write_text(json.dumps({"completed_epochs":epoch+1,"best_epoch":best_epoch,"criterion":"validation macro-F1 only","patience":patience}))
            break
    if args.final_evaluation:
        evaluate_selected_checkpoint(
            output, history, model, knowledge, config, device,
            val_loader, test_loader, batch_size, num_workers,
        )


if __name__ == "__main__":
    main()
