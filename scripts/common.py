"""Shared strict construction utilities for training and evaluating our method."""

from __future__ import annotations

import json
from os.path import relpath
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from datasets.dataset import (
    FairCSARAircraftDataset,
    FairCSARRecord,
    build_fair_csar_dataloader,
    build_records,
    grouped_train_val_records,
    load_class_names,
)
from models.backbone import PureViTVisual
from models.our_method_net import OurMethodNet
from utils.probabilistic_aircraft_knowledge import ProbabilisticAircraftKnowledgeBase

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHOD_NAME = "our method"
COMPATIBLE_METHOD_NAMES = (METHOD_NAME, "rekar")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_relative_path(value: str | Path) -> str:
    return relpath(project_path(value), PROJECT_ROOT)


def normalize_legacy_config(config: dict[str, Any]) -> dict[str, Any]:
    """Translate archived settings to the current fusion and knowledge inputs."""
    for section in ("attribute_geometric_prior_attention", "geometric_regularization"):
        if config.get(section, {}).get("enabled", False):
            raise ValueError(f"This package does not include inputs for {section}")
    model = config["model"]
    legacy_mode = model.pop("reasoning_mode", None)
    if legacy_mode not in (None, "global", "visual_only"):
        raise ValueError(f"Archived reasoning mode {legacy_mode!r} is no longer supported")
    if legacy_mode == "visual_only":
        model["reasoning_enabled"] = False
    knowledge = config["knowledge"]
    legacy_path = knowledge.pop("probabilistic_path", None)
    if legacy_path is not None:
        knowledge["path"] = legacy_path
    if (
        knowledge.get("covariance_path") == "knowledge/aircraft_empirical_covariances.yaml"
        and knowledge.get("covariance_reference_prototype_path")
        == "knowledge/aircraft_probabilistic_prototypes_experical.yaml"
    ):
        knowledge["covariance_path"] = "knowledge/aircraft_empirical_correlations.yaml"
        knowledge.pop("covariance_reference_prototype_path")
    config["dataset"].pop("deterministic_knowledge_path", None)
    knowledge.pop("pairwise_path", None)
    knowledge.pop("confidence_mapping", None)
    config["evaluation"].pop("save_pairwise_evidence", None)
    return config


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "config" in config and "effective" in config and "method" not in config:
        config = config["config"]
    if "_base_" in config:
        base_path = Path(config.pop("_base_"))
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        base = load_config(base_path)
        def merge(target: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
            for key, value in update.items():
                if isinstance(value, dict) and isinstance(target.get(key), dict):
                    merge(target[key], value)
                else:
                    target[key] = value
            return target
        config = merge(base, config)
    if config.get("method") not in COMPATIBLE_METHOD_NAMES or config.get("version") != 1:
        raise ValueError(f"Expected a version-1 configuration for {METHOD_NAME}")
    config["method"] = METHOD_NAME
    observation = config["observation"]
    if not all(
        observation[key]
        for key in ("use_attitude_angle_deg", "use_incidence_angle_deg")
    ):
        raise ValueError("Attitude and incidence observation variables must remain enabled")
    if any(
        observation[key]
        for key in ("use_platform_velocity_mps", "use_prf_hz", "use_look_direction")
    ):
        raise ValueError("Acquisition-shortcut variables must be disabled for our method")
    if observation["attitude_encoding"] != ["sin", "cos"]:
        raise ValueError("attitude_angle_deg must use periodic sin/cos encoding")
    config = normalize_legacy_config(config)
    for section, keys in {
        "dataset": ("root", "train_stats_path", "support_prior_manifest"),
        "knowledge": ("path", "covariance_path", "covariance_reference_prototype_path"),
        "training": ("warmstart_checkpoint",),
        "loss": ("attribute_supervision_path",),
        "evaluation": ("output_root",),
    }.items():
        options = config.get(section, {})
        for key in keys:
            if options.get(key) and Path(options[key]).is_absolute():
                options[key] = project_relative_path(options[key])
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_knowledge(config: dict[str, Any]) -> ProbabilisticAircraftKnowledgeBase:
    knowledge = config["knowledge"]
    covariance = knowledge.get("covariance_path")
    reference = knowledge.get("covariance_reference_prototype_path")
    missing = [path for path in (covariance, reference) if path and not project_path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing local knowledge files: {', '.join(missing)}")
    probability = ProbabilisticAircraftKnowledgeBase(
        project_path(knowledge["path"]),
        covariance_path=project_path(covariance) if covariance else None,
        covariance_reference_prototype_path=project_path(reference) if reference else None,
    )
    configured_active = config["knowledge"]["reasoning_attribute_names"]
    actual_active = [
        name
        for name, active in zip(probability.attribute_names, probability.reasoning_active)
        if bool(active)
    ]
    if configured_active != actual_active:
        raise ValueError(
            f"Configured reasoning attributes {configured_active} do not match generated artifact {actual_active}"
        )
    return probability


def training_incidence_stats(config: dict[str, Any]) -> tuple[float, float, dict[str, Any]]:
    stats = json.loads(project_path(config["dataset"]["train_stats_path"]).read_text(encoding="utf-8"))
    data = config["dataset"]
    for key in ("validation_folds", "validation_fold", "split_seed"):
        if stats[key] != data[key]:
            raise ValueError(f"Training-stat split mismatch for {key}")
    if stats["source_split"] != "grouped_train_only":
        raise ValueError("Incidence statistics must be grouped-training-only")
    incidence = stats["parameters"]["incidence_angle_deg"]
    return float(incidence["mean"]), float(incidence["std"]), stats


def build_model(
    config: dict[str, Any],
    device: torch.device,
    *,
    amplitude_pretrained: bool = False,
) -> tuple[OurMethodNet, ProbabilisticAircraftKnowledgeBase, dict[str, Any] | None]:
    probability = build_knowledge(config)
    model_config = config["model"]
    attention_config = config.get("support_attention")
    if bool(model_config["condition_prototype_mean"]):
        raise NotImplementedError(
            "Bounded prototype-mean residual is disabled in version 1 of our method"
        )
    if model_config["visual_variant"] != "pure_vit":
        raise ValueError("This package supports the PureViT visual backbone")
    visual = PureViTVisual(probability.num_classes, amplitude_pretrained)
    incidence_mean, incidence_std, _ = training_incidence_stats(config)
    model = OurMethodNet(
        visual,
        probability,
        feature_dim=int(model_config["feature_dim"]),
        attribute_hidden_dim=int(model_config["attribute_hidden_dim"]),
        observation_dim=int(model_config["observation_dim"]),
        incidence_mean=incidence_mean,
        incidence_std=incidence_std,
        polarization_order=config["observation"]["polarization_order"],
        polarization_embedding_dim=int(model_config["polarization_embedding_dim"]),
        use_polarization=bool(config["observation"].get("use_polarization", True)),
        divide_prototype_variance_by_visibility=bool(model_config.get("divide_prototype_variance_by_visibility", True)),
        continuous_matching=model_config.get("continuous_matching", "diagonal"),
        attribute_logvar_min=float(model_config["attribute_logvar_min"]),
        attribute_logvar_max=float(model_config["attribute_logvar_max"]),
        attribute_variance_floor=float(model_config["attribute_variance_floor"]),
        visibility_floor=float(model_config["visibility_floor"]),
        candidate_topk=int(model_config["candidate_topk"]),
        gate_hidden_dim=int(model_config["gate_hidden_dim"]),
        reasoning_enabled=bool(model_config["reasoning_enabled"]),
        observation_conditioning_enabled=bool(model_config["observation_conditioning_enabled"]),
        fixed_gate=model_config["fixed_gate"],
        use_scale=bool(config["observation"].get("use_scale", False)),
        scale_log_mean=tuple(float(v) for v in config["observation"].get("scale_log_mean", [0.0, 0.0])),
        scale_log_std=tuple(float(v) for v in config["observation"].get("scale_log_std", [1.0, 1.0])),
        support_attention_config=attention_config,
    ).to(device)
    prior_method = config.get("svg_experiment", {})
    if model.support_attention is not None:
        model.support_attention.score_scale = float(prior_method.get("score_scale", 1.0))
    model.attribute_head.shared[2].p = float(prior_method.get("attribute_dropout", 0.0))
    if prior_method.get("zero_visual_head", False):
        with torch.no_grad():
            model.visual_model.classifier.weight.zero_()
            model.visual_model.classifier.bias.zero_()
    lineage = None
    if amplitude_pretrained:
        lineage = {"source": "torchvision ViT_B_16_Weights.IMAGENET1K_V1",
                   "initialization": "imagenet_amplitude_only"}
    return model, probability, lineage


def build_dataset(
    config: dict[str, Any], split: str, *, records: list[FairCSARRecord] | None = None
) -> FairCSARAircraftDataset:
    data = config["dataset"]
    attention = config.get("support_attention", {})
    return FairCSARAircraftDataset(
        dataset_root=project_path(data["root"]),
        split=split,
        knowledge_path=project_path(config["knowledge"]["path"]),
        amplitude_stats_path=project_path(data["train_stats_path"]),
        amplitude_mode=data["amplitude_mode"],
        image_size=int(data["image_size"]),
        geometry_mode=str(data.get("geometry_mode", "legacy")),
        slant_range_pixel_spacing_m=float(data.get("slant_range_pixel_spacing_m", 0.56)),
        azimuth_pixel_spacing_m=float(data.get("azimuth_pixel_spacing_m", 0.56)),
        validation_folds=int(data["validation_folds"]),
        validation_fold=int(data["validation_fold"]),
        split_seed=int(data["split_seed"]),
        support_prior_manifest=(
            project_path(data["support_prior_manifest"])
            if attention.get("enabled", False)
            else None
        ),
        support_prior_mode=data.get("support_prior_mode", "svg"),
        include_binary_support=attention.get("variant") == "R2",
        records=records,
    )


def build_train_val_datasets(config: dict[str, Any]) -> tuple[FairCSARAircraftDataset, FairCSARAircraftDataset]:
    data = config["dataset"]
    class_names = load_class_names(project_path(config["knowledge"]["path"]))
    records = build_records(project_path(data["root"]), "SL-TRAINVAL", class_names)
    train, val = grouped_train_val_records(
        records,
        validation_folds=int(data["validation_folds"]),
        validation_fold=int(data["validation_fold"]),
        seed=int(data["split_seed"]),
    )
    return build_dataset(config, "train", records=train), build_dataset(config, "val", records=val)


def build_loader(
    config: dict[str, Any],
    split: str,
    batch_size: int,
    num_workers: int,
    *,
    sampler_seed: int | None = None,
):
    class_balanced = bool(config["dataset"].get("class_balanced_sampler", False))
    return build_fair_csar_dataloader(
        build_dataset(config, split),
        batch_size,
        num_workers,
        class_balanced=class_balanced and split == "train",
        sampler_seed=(
            int(config["training"]["seed"])
            if sampler_seed is None
            else int(sampler_seed)
        ),
    )


def move_batch(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        batch["amplitude"].to(device, non_blocking=True),
        batch["label"].to(device, non_blocking=True),
    )


def move_support_priors(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: batch[name].to(device, non_blocking=True)
        for name in ("support_prior", "binary_support", "prior_valid") if name in batch
    }


def ensure_output_dir(path: Path) -> Path:
    resolved = path.resolve()
    roots = [(PROJECT_ROOT / name).resolve() for name in ("results", "outputs/rekar")]
    if not any(root in resolved.parents for root in roots):
        raise ValueError(
            f"Output directory {resolved} is outside the supported artifact roots"
        )
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved
