"""Strict tensor loader and immutable in-memory interventions for the knowledge base used by our method."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import yaml


class ProbabilisticAircraftKnowledgeBase:
    """Load generated probability prototypes without changing classifier order."""

    def __init__(
        self,
        path: str | Path,
        expected_class_names: list[str] | None = None,
        *,
        covariance_path: str | Path | None = None,
        covariance_reference_prototype_path: str | Path | None = None,
    ):
        source_bytes = Path(path).read_bytes()
        document = yaml.safe_load(source_bytes)
        if document["version"] != 1:
            raise ValueError(f"Unsupported probabilistic knowledge version: {document['version']}")
        class_names = document["class_names"]
        if not class_names or len(class_names) != len(set(class_names)):
            raise ValueError("Knowledge class names must be nonempty and unique")
        if expected_class_names is not None and class_names != expected_class_names:
            raise ValueError(
                f"Knowledge class order {class_names} does not match classifier "
                f"order {expected_class_names}"
            )
        self.document = document
        self.class_names = list(class_names)
        self.continuous_names = list(document["continuous_attribute_order"])
        self.categorical_names = list(document["categorical_attribute_order"])
        self.attribute_names = list(document["attribute_order"])
        if self.attribute_names != self.continuous_names + self.categorical_names:
            raise ValueError("Attribute order must be continuous followed by categorical")
        if len(self.attribute_names) != len(set(self.attribute_names)):
            raise ValueError("Duplicate attribute names are forbidden")
        self.attribute_to_index = {name: index for index, name in enumerate(self.attribute_names)}
        active = set(document["reasoning_active_attributes"])
        inactive = set(document["reasoning_inactive_attributes"])
        if active & inactive or active | inactive != set(self.attribute_names):
            raise ValueError("Active/inactive reasoning attributes must partition attribute_order")
        self.reasoning_active = torch.tensor(
            [name in active for name in self.attribute_names], dtype=torch.bool
        )

        continuous = {key: [] for key in ("mean", "lower", "upper", "variance", "valid", "reliability")}
        for class_name in self.class_names:
            for key in continuous:
                continuous[key].append([])
            for name in self.continuous_names:
                value = document["attributes"][name]["classes"][class_name]
                valid = bool(value["valid"])
                continuous["mean"][-1].append(float(value["mean"]) if valid else 0.0)
                for bound in ("lower", "upper"):
                    continuous[bound][-1].append(float(value.get(bound, value["mean"])) if valid else 0.0)
                continuous["variance"][-1].append(float(value["variance"]) if valid else 0.0)
                continuous["valid"][-1].append(valid)
                continuous["reliability"][-1].append(
                    float(value["source_reliability"]) if valid else 0.0
                )
        self.continuous_mean = torch.tensor(continuous["mean"], dtype=torch.float32)
        self.continuous_lower = torch.tensor(continuous["lower"], dtype=torch.float32)
        self.continuous_upper = torch.tensor(continuous["upper"], dtype=torch.float32)
        self.continuous_variance = torch.tensor(continuous["variance"], dtype=torch.float32)
        self.continuous_valid = torch.tensor(continuous["valid"], dtype=torch.bool)
        self.continuous_reliability = torch.tensor(continuous["reliability"], dtype=torch.float32)

        self.categorical_prototypes: dict[str, torch.Tensor] = {}
        self.categorical_valid: dict[str, torch.Tensor] = {}
        self.categorical_reliability: dict[str, torch.Tensor] = {}
        self.categorical_categories: dict[str, list[Any]] = {}
        for name in self.categorical_names:
            spec = document["attributes"][name]
            categories = list(spec["categories"])
            indices, valid, reliability = [], [], []
            for class_name in self.class_names:
                value = spec["classes"][class_name]
                is_valid = bool(value["valid"])
                indices.append(int(value["category_index"]) if is_valid else -1)
                valid.append(is_valid)
                reliability.append(float(value["source_reliability"]) if is_valid else 0.0)
            self.categorical_categories[name] = categories
            self.categorical_prototypes[name] = torch.tensor(indices, dtype=torch.long)
            self.categorical_valid[name] = torch.tensor(valid, dtype=torch.bool)
            self.categorical_reliability[name] = torch.tensor(reliability, dtype=torch.float32)
        self._validate_tensors()
        self.continuous_covariance = None
        if covariance_path is not None:
            reference_bytes = (
                Path(covariance_reference_prototype_path).read_bytes()
                if covariance_reference_prototype_path is not None else None
            )
            self._load_covariances(Path(covariance_path), source_bytes, reference_bytes)

    def _load_covariances(self, path: Path, source_bytes: bytes, reference_bytes: bytes | None) -> None:
        document = yaml.safe_load(path.read_bytes())
        artifact = document["artifact"]
        if document["version"] != 1 or artifact not in {
            "family_covariances", "rekar_family_empirical_covariances", "family_correlations",
        }:
            raise ValueError(f"Unsupported covariance or correlation artifact: {path}")
        if document["continuous_attribute_order"] != self.continuous_names or document["class_names"] != self.class_names:
            raise ValueError("Covariance attribute and class order must match the prototype file")
        attributes = document["matching_attributes"]
        if not attributes or attributes != [name for name in self.continuous_names if name in attributes]:
            raise ValueError("Invalid attribute order in the covariance matching subspace")

        active = torch.tensor([name in attributes for name in self.continuous_names])
        if artifact == "family_correlations":
            self._load_correlations(document, active)
            return

        if document["source_sha256"] != hashlib.sha256(reference_bytes or source_bytes).hexdigest():
            raise ValueError("Covariance artifact must match its empirical reference prototype file")
        statistic = document["matching_statistic"]
        means, covariances = [], []
        for family in self.class_names:
            stats = document["classes"][family][statistic]
            if stats["count"] <= 0:
                raise ValueError(f"No observations for {family} in the covariance matching subspace")
            means.append([float(value) if valid else 0.0 for value, valid in zip(stats["mean"], active, strict=True)])
            covariances.append([
                [float(value) if row_active and col_active else 0.0
                 for value, col_active in zip(row, active, strict=True)]
                for row, row_active in zip(stats["covariance"], active, strict=True)
            ])
        mean = torch.tensor(means, dtype=torch.float64)
        covariance = torch.tensor(covariances, dtype=torch.float64)
        if not torch.all((0 <= mean) & (mean <= 1)) or not torch.isfinite(covariance).all():
            raise ValueError("Empirical joint means must lie in [0,1] and covariances must be finite")
        if not torch.allclose(covariance, covariance.mT, rtol=0.0, atol=1e-12):
            raise ValueError("Empirical covariances must be symmetric")
        if (torch.linalg.eigvalsh(covariance) < -1e-10).any():
            raise ValueError("Empirical covariances must be positive semidefinite")
        if reference_bytes is not None:
            if not self.continuous_valid[:, active].all():
                raise ValueError("Replacement prototypes must be valid in the covariance matching subspace")
            mean = self.continuous_mean * active
            variance = self.continuous_variance.to(covariance.dtype) * active
            empirical_variance = covariance.diagonal(dim1=-2, dim2=-1)
            nonconstant = empirical_variance > torch.finfo(covariance.dtype).eps
            scale = torch.zeros_like(empirical_variance)
            scale[nonconstant] = (variance[nonconstant] / empirical_variance[nonconstant]).sqrt()
            covariance = covariance * scale.unsqueeze(-1) * scale.unsqueeze(-2)
            covariance.diagonal(dim1=-2, dim2=-1).copy_(variance)

            reference = yaml.safe_load(reference_bytes)
            specs = [
                [reference["attributes"][name]["classes"][family] for name in self.continuous_names]
                for family in self.class_names
            ]
            self.continuous_valid = torch.tensor([[spec["valid"] for spec in row] for row in specs], dtype=torch.bool)
            self.continuous_reliability = torch.tensor(
                [[spec["source_reliability"] if spec["valid"] else 0.0 for spec in row] for row in specs],
                dtype=torch.float32,
            )
            self._validate_tensors()
        self.continuous_joint_mean = mean.to(torch.float32)
        self.continuous_covariance = covariance.to(torch.float32)
        self.continuous_joint_valid = active.expand(self.num_classes, -1).clone()

    def _load_correlations(self, document: dict[str, Any], active: torch.Tensor) -> None:
        specs = [document["classes"][family] for family in self.class_names]
        correlation = torch.tensor([spec["correlation"] for spec in specs], dtype=torch.float64)
        if correlation.shape != (self.num_classes, self.num_continuous, self.num_continuous):
            raise ValueError("Unexpected family correlation matrix shape")
        diagonal = correlation.diagonal(dim1=-2, dim2=-1)
        if not torch.isfinite(correlation).all() or not torch.equal(diagonal, torch.ones_like(diagonal)):
            raise ValueError("Correlation matrices must be finite with unit diagonals")
        if not torch.allclose(correlation, correlation.mT, rtol=0.0, atol=1e-12):
            raise ValueError("Empirical correlations must be symmetric")
        if (torch.linalg.eigvalsh(correlation) < -1e-10).any():
            raise ValueError("Empirical correlations must be positive semidefinite")
        if not self.continuous_valid[:, active].all():
            raise ValueError("Prototypes must be valid in the correlation matching subspace")

        variance = self.continuous_variance.to(correlation.dtype) * active
        scale = variance.sqrt()
        covariance = correlation * scale.unsqueeze(-1) * scale.unsqueeze(-2)
        covariance.diagonal(dim1=-2, dim2=-1).copy_(variance)
        self.continuous_joint_mean = self.continuous_mean * active
        self.continuous_covariance = covariance.to(torch.float32)
        self.continuous_joint_valid = active.expand(self.num_classes, -1).clone()
        self.continuous_valid = torch.tensor([spec["valid"] for spec in specs], dtype=torch.bool)
        self.continuous_reliability = torch.tensor(
            [spec["source_reliability"] for spec in specs], dtype=torch.float32
        )
        self._validate_tensors()

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_continuous(self) -> int:
        return len(self.continuous_names)

    @property
    def num_attributes(self) -> int:
        return len(self.attribute_names)

    def categorical_size(self, name: str) -> int:
        return len(self.categorical_categories[name])

    def _validate_tensors(self) -> None:
        c, m = self.num_classes, self.num_continuous
        for tensor in (
            self.continuous_mean,
            self.continuous_variance,
            self.continuous_valid,
            self.continuous_reliability,
        ):
            if tensor.shape != (c, m):
                raise ValueError(f"Unexpected continuous tensor shape: {tensor.shape}")
        valid = self.continuous_valid
        if not torch.all((self.continuous_mean[valid] >= 0) & (self.continuous_mean[valid] <= 1)):
            raise ValueError("Continuous means must lie in [0,1]")
        if not torch.all(self.continuous_variance[valid] > 0):
            raise ValueError("Every valid interval needs positive variance")
        for name in self.categorical_names:
            indices = self.categorical_prototypes[name]
            mask = self.categorical_valid[name]
            if indices.shape != (c,) or mask.shape != (c,):
                raise ValueError(f"Unexpected categorical tensor shape for {name}")
            if mask.any() and not torch.all(
                (indices[mask] >= 0) & (indices[mask] < self.categorical_size(name))
            ):
                raise ValueError(f"Invalid category index for {name}")
        for index, name in enumerate(self.attribute_names):
            expected = self.document["attributes"][name].get("discriminative_anywhere")
            if expected is not None and bool(self.reasoning_active[index]) != bool(expected):
                raise ValueError(f"Reasoning activity mismatch for {name}")

    def base_tensors(self, device: torch.device | str | None = None) -> dict[str, Any]:
        """Return cloned tensors, preventing callers from mutating the base object."""

        device = torch.device(device or "cpu")
        tensors = {
            "continuous_mean": self.continuous_mean.to(device).clone(),
            "continuous_variance": self.continuous_variance.to(device).clone(),
            "continuous_valid": self.continuous_valid.to(device).clone(),
            "continuous_reliability": self.continuous_reliability.to(device).clone(),
            "categorical_prototypes": {
                name: value.to(device).clone() for name, value in self.categorical_prototypes.items()
            },
            "categorical_valid": {
                name: value.to(device).clone() for name, value in self.categorical_valid.items()
            },
            "categorical_reliability": {
                name: value.to(device).clone()
                for name, value in self.categorical_reliability.items()
            },
            "mode": "correct",
        }
        if self.continuous_covariance is not None:
            tensors.update(
                continuous_joint_mean=self.continuous_joint_mean.to(device).clone(),
                continuous_covariance=self.continuous_covariance.to(device).clone(),
                continuous_joint_valid=self.continuous_joint_valid.to(device).clone(),
            )
        return tensors

    def intervention(
        self,
        mode: str,
        *,
        seed: int = 17,
        partial_attributes: list[str] | None = None,
        masking_probability: float = 0.25,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        """Create a deterministic intervention view without touching stored tensors."""

        aliases = {"no_knowledge": "missing", "masked": "partial_missing"}
        mode = aliases.get(mode, mode)
        allowed = {"correct", "shuffled", "partial", "partial_missing", "missing", "oracle"}
        if mode not in allowed:
            raise ValueError(f"Unsupported knowledge intervention: {mode}")
        tensors = self.base_tensors(device)
        tensors["mode"] = mode
        if mode in {"correct", "oracle"}:
            return tensors
        if mode == "missing":
            tensors["continuous_valid"].zero_()
            tensors["continuous_reliability"].zero_()
            if "continuous_joint_valid" in tensors:
                tensors["continuous_joint_valid"].zero_()
            for name in self.categorical_names:
                tensors["categorical_valid"][name].zero_()
                tensors["categorical_reliability"][name].zero_()
            return tensors

        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        permutation = torch.randperm(self.num_classes, generator=generator)
        if torch.equal(permutation, torch.arange(self.num_classes)):
            permutation = permutation.roll(1)
        permutation = permutation.to(tensors["continuous_mean"].device)
        selected = set(partial_attributes or self.attribute_names[::2])
        unknown = selected - set(self.attribute_names)
        if unknown:
            raise ValueError(f"Unknown partial intervention attributes: {sorted(unknown)}")
        if mode == "shuffled":
            selected = set(self.attribute_names)
        if mode in {"shuffled", "partial"}:
            for name in self.continuous_names:
                if name in selected:
                    index = self.continuous_names.index(name)
                    for key in ("continuous_mean", "continuous_variance", "continuous_valid", "continuous_reliability"):
                        tensors[key][:, index] = tensors[key][permutation, index]
            if "continuous_covariance" in tensors:
                permuted = torch.tensor([name in selected for name in self.continuous_names], device=permutation.device)
                for key in ("continuous_joint_mean", "continuous_joint_valid"):
                    row = tensors[key]
                    tensors[key] = torch.where(permuted, row[permutation], row)
                covariance = tensors["continuous_covariance"]
                # Cross-block moments are undefined for attributes from different classes.
                tensors["continuous_covariance"] = (
                    covariance[permutation] * (permuted[:, None] & permuted[None, :])
                    + covariance * (~permuted[:, None] & ~permuted[None, :])
                )
            for name in self.categorical_names:
                if name in selected:
                    for key in ("categorical_prototypes", "categorical_valid", "categorical_reliability"):
                        tensors[key][name] = tensors[key][name][permutation]
            return tensors

        if not 0.0 <= masking_probability <= 1.0:
            raise ValueError("masking_probability must be in [0,1]")
        mask_cpu = torch.rand(self.num_attributes, generator=generator) < masking_probability
        active_cpu = self.reasoning_active.cpu()
        if masking_probability > 0 and not (mask_cpu & active_cpu).any():
            mask_cpu[int(active_cpu.nonzero(as_tuple=False)[0])] = True
        for index, name in enumerate(self.continuous_names):
            if bool(mask_cpu[self.attribute_to_index[name]]):
                tensors["continuous_valid"][:, index] = False
                tensors["continuous_reliability"][:, index] = 0.0
                if "continuous_joint_valid" in tensors:
                    tensors["continuous_joint_valid"][:, index] = False
        for name in self.categorical_names:
            if bool(mask_cpu[self.attribute_to_index[name]]):
                tensors["categorical_valid"][name].zero_()
                tensors["categorical_reliability"][name].zero_()
        return tensors
