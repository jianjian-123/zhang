"""Seven-class FAIR-CSAR amplitude dataset with scene-grouped validation."""

from __future__ import annotations

import json
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import torch
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from datasets.preprocessing import amplitude_to_model_input, support_prior_to_model_inputs


@dataclass(frozen=True)
class FairCSARRecord:
    sample_id: str
    label: int
    mat_path: Path
    metadata_path: Path
    acquisition_id: str


def acquisition_id(source_patch: str) -> str:
    parts = source_patch.split("_")
    assert parts[-1].isdigit() and parts[-2].isdigit()
    return "_".join(parts[:-2])


def load_class_names(knowledge_path: str | Path) -> list[str]:
    document = yaml.safe_load(Path(knowledge_path).read_text(encoding="utf-8"))
    class_names = document["class_names"]
    assert len(class_names) == len(set(class_names))
    return class_names


def build_records(
    dataset_root: str | Path,
    provided_split: str,
    class_names: list[str],
) -> list[FairCSARRecord]:
    dataset_root = Path(dataset_root)
    pics = dataset_root / provided_split / "Pics"
    records = []
    for label, class_name in enumerate(class_names):
        metadata_paths = sorted((pics / "Meta" / class_name).glob("*.json"))
        assert metadata_paths, f"No metadata found for {provided_split}/{class_name}"
        for metadata_path in metadata_paths:
            sample_id = metadata_path.stem
            mat_path = pics / "Mats" / class_name / f"{sample_id}.mat"
            assert mat_path.is_file()
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            assert metadata["target_id"] == sample_id
            assert metadata["class_name"] == class_name
            assert metadata["split"] == provided_split
            records.append(
                FairCSARRecord(
                    sample_id=sample_id,
                    label=label,
                    mat_path=mat_path,
                    metadata_path=metadata_path,
                    acquisition_id=acquisition_id(metadata["source_patch"]),
                )
            )
    return records


def grouped_train_val_records(
    records: list[FairCSARRecord],
    validation_folds: int,
    validation_fold: int,
    seed: int,
) -> tuple[list[FairCSARRecord], list[FairCSARRecord]]:
    assert validation_folds >= 2 and 0 <= validation_fold < validation_folds
    labels = np.asarray([record.label for record in records])
    groups = np.asarray([record.acquisition_id for record in records])
    splitter = StratifiedGroupKFold(n_splits=validation_folds, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(records)), labels, groups))
    train_indices, val_indices = folds[validation_fold]
    train_records = [records[index] for index in train_indices]
    val_records = [records[index] for index in val_indices]
    train_groups = {record.acquisition_id for record in train_records}
    val_groups = {record.acquisition_id for record in val_records}
    assert not train_groups & val_groups
    assert {record.label for record in train_records} == set(range(labels.max() + 1))
    assert {record.label for record in val_records} == set(range(labels.max() + 1))
    return train_records, val_records


class FairCSARAircraftDataset(Dataset):
    def __init__(
        self,
        dataset_root: str | Path,
        split: str,
        knowledge_path: str | Path,
        amplitude_stats_path: str | Path,
        amplitude_mode: str = "log_amplitude",
        image_size: int = 224,
        validation_folds: int = 5,
        validation_fold: int = 0,
        split_seed: int = 17,
        geometry_mode: str = "legacy",
        slant_range_pixel_spacing_m: float = 0.56,
        azimuth_pixel_spacing_m: float = 0.56,
        support_prior_manifest: str | Path | None = None,
        support_prior_mode: str = "svg",
        include_binary_support: bool = True,
        records: list[FairCSARRecord] | None = None,
    ):
        assert split in {"train", "val", "test"}
        assert amplitude_mode in {"amplitude", "log_amplitude"}
        assert image_size > 0
        self.class_names = load_class_names(knowledge_path)
        self.split = split
        self.amplitude_mode = amplitude_mode
        self.image_size = image_size
        self.geometry_mode = geometry_mode
        self.slant_range_pixel_spacing_m = float(slant_range_pixel_spacing_m)
        self.azimuth_pixel_spacing_m = float(azimuth_pixel_spacing_m)
        if support_prior_mode not in {"svg", "center_gaussian", "rectangle"}:
            raise ValueError(f"Unknown support prior mode: {support_prior_mode}")
        self.support_prior_mode = support_prior_mode
        self.include_binary_support = include_binary_support
        self.support_prior_rows: dict[str, tuple[str, str]] | None = None
        if support_prior_manifest is not None:
            manifest_path = Path(support_prior_manifest)
            self.support_prior_root = manifest_path.parent
            if not manifest_path.is_file():
                raise FileNotFoundError(f"support prior manifest missing: {manifest_path}")
            with manifest_path.open(encoding="utf-8", newline="") as handle:
                self.support_prior_rows = {
                    row["sample_id"]: (row["output_path"], row["summary_path"])
                    for row in csv.DictReader(handle) if row["split"] == split
                }
        if records is not None:
            self.records = records
        elif split == "test":
            self.records = build_records(dataset_root, "SL-TEST", self.class_names)
        else:
            trainval_records = build_records(dataset_root, "SL-TRAINVAL", self.class_names)
            train_records, val_records = grouped_train_val_records(
                trainval_records,
                validation_folds=validation_folds,
                validation_fold=validation_fold,
                seed=split_seed,
            )
            self.records = train_records if split == "train" else val_records

        stats = json.loads(Path(amplitude_stats_path).read_text(encoding="utf-8"))
        assert stats["source_split"] == "grouped_train_only"
        assert stats["validation_folds"] == validation_folds
        assert stats["validation_fold"] == validation_fold
        assert stats["split_seed"] == split_seed
        mode_stats = stats["amplitude"][amplitude_mode]
        self.amplitude_low = float(mode_stats["lower_value"])
        self.amplitude_high = float(mode_stats["upper_value"])
        assert self.amplitude_high > self.amplitude_low

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        variables = scipy.io.loadmat(record.mat_path)
        matrix = variables["data"]
        metadata = json.loads(record.metadata_path.read_text(encoding="utf-8"))
        angle = metadata["xml_metadata"]["object"]["angle"]
        incidence_angle_deg = float(angle["incidenceAngle"])
        amplitude, pixel_spacing = amplitude_to_model_input(
            matrix,
            amplitude_mode=self.amplitude_mode,
            amplitude_low=self.amplitude_low,
            amplitude_high=self.amplitude_high,
            image_size=self.image_size,
            geometry_mode=self.geometry_mode,
            incidence_angle_deg=incidence_angle_deg,
            slant_range_pixel_spacing_m=self.slant_range_pixel_spacing_m,
            azimuth_pixel_spacing_m=self.azimuth_pixel_spacing_m,
        )

        process = metadata["xml_metadata"]["patch"]["processInfo"]["processParameter"]
        params = {
            "incidence_angle_deg": incidence_angle_deg,
            "attitude_angle_deg": float(angle["attitudeAngle"]),
            "polarization": process["polarizationMode"],
            **pixel_spacing,
        }
        item = {
            "amplitude": amplitude,
            "params": params,
            "label": record.label,
            "sample_id": record.sample_id,
            "acquisition_id": record.acquisition_id,
        }
        if self.support_prior_rows is not None:
            if record.sample_id not in self.support_prior_rows:
                raise KeyError(f"support prior manifest has no row for {(self.split, record.sample_id)}")
            prior_path, summary_path = self.support_prior_rows[record.sample_id]
            summary = json.loads((self.support_prior_root / summary_path).read_text(encoding="utf-8"))
            expected = {
                "template_name": "generic_aircraft_support_union",
                "scale_source": "sar_image_driven",
                "scale_constraint_mode": "image_only",
                "uses_gt_class_for_geometry": False,
                "uses_class_specific_dimensions": False,
            }
            bad = {name: (summary.get(name), value) for name, value in expected.items() if summary.get(name) != value}
            if bad:
                raise ValueError(f"support prior contract violation for {record.sample_id}: {bad}")
            valid = bool(summary.get("prior_valid", False))
            binary = None
            with np.load(self.support_prior_root / prior_path) as arrays:
                prior = np.asarray(arrays["M"], dtype=np.float32)
                if self.include_binary_support or self.support_prior_mode == "rectangle":
                    binary = np.asarray(arrays["B"], dtype=np.uint8)
            if prior.shape != matrix.shape or (binary is not None and binary.shape != matrix.shape):
                raise ValueError(f"support/image shape mismatch for {record.sample_id}")
            if not valid:
                prior = np.ones_like(prior, dtype=np.float32)
                if self.include_binary_support:
                    binary = np.ones(prior.shape, dtype=np.uint8)
            elif self.support_prior_mode == "center_gaussian":
                height, width = prior.shape
                y = (np.arange(height, dtype=np.float32) + 0.5 - height / 2) / (0.25 * height)
                x = (np.arange(width, dtype=np.float32) + 0.5 - width / 2) / (0.25 * width)
                prior = np.exp(-0.5 * (y[:, None] ** 2 + x[None, :] ** 2))
                if self.include_binary_support:
                    binary = (prior >= 0.5).astype(np.uint8)
            elif self.support_prior_mode == "rectangle":
                y, x = np.nonzero(binary)
                if not x.size:
                    raise ValueError(f"Valid SVG support is empty for {record.sample_id}")
                binary = np.zeros_like(binary)
                binary[y.min():y.max() + 1, x.min():x.max() + 1] = 1
                prior = binary.astype(np.float32)
            soft, hard = support_prior_to_model_inputs(
                prior, binary if self.include_binary_support else None,
                self.image_size, geometry_mode=self.geometry_mode,
            )
            item.update({
                "support_prior": soft,
                "prior_valid": valid,
            })
            if hard is not None:
                item["binary_support"] = hard
        return item


def build_fair_csar_dataloader(
    dataset: FairCSARAircraftDataset,
    batch_size: int,
    num_workers: int,
    *,
    class_balanced: bool = False,
    sampler_seed: int = 0,
    shuffle_train: bool = True,
) -> DataLoader:
    assert batch_size > 0 and num_workers >= 0
    if class_balanced and dataset.split != "train":
        raise ValueError("class-balanced sampling is permitted only for the training split")
    sampler = None
    if class_balanced:
        labels = torch.as_tensor([record.label for record in dataset.records], dtype=torch.long)
        if labels.numel() == 0 or torch.any(labels < 0):
            raise ValueError("class-balanced sampling requires non-empty non-negative labels")
        class_counts = torch.bincount(labels)
        if torch.any(class_counts == 0):
            raise ValueError("class-balanced sampling requires every indexed class to be present")
        sample_weights = class_counts.to(torch.double).reciprocal()[labels]
        generator = torch.Generator().manual_seed(int(sampler_seed))
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle_train and dataset.split == "train" and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
