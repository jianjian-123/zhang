"""Evaluate the local rebuttal checkpoints on the complete FAIR-CSAR test split."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from sklearn.metrics import f1_score

from scripts.common import build_loader, normalize_legacy_config, project_path, project_relative_path, set_seed
from scripts.evaluate import evaluate, load_evaluation_model

EXPERIMENTS_DIR = Path("rebuttal_experiments")
EXPERIMENTS = {
    "R1-P3": ("uniform_multivariate",),
    "R2-P1": ("attribute_shuffle", "center_gaussian", "rectangle"),
    "R3-P3": ("attribute_prediction",),
}
# Fingerprints and full-test scores recorded when the original checkpoints were selected.
REFERENCE_METRICS = {
    "uniform_multivariate": ("322a63627934b37347669a521e0d387e6c992d6780e412736cd8f4c0132cef03", 0.5844047854165332),
    "attribute_shuffle": ("4abe5938bf1741f52da57b6c97db1c7ff1fd2d80179db129a95298f5e5580cf7", 0.5607961723558568),
    "center_gaussian": ("3cc836d6cb01bde9ae5d8eb0dfbf27f4e599439fb671195e3fce84c534ad3003", 0.585818595939097),
    "rectangle": ("acd2b873caf5e3e2a088784af0798d1b88202c20485c3c2b2baf79f369f78d9f", 0.5785780745980202),
    "attribute_prediction": ("eae782a2ec69ef83ef9a23fa50f58aca7bb389cd564177d5befdb68b8814995e", 0.5879514359145762),
}
TEST_SAMPLES = 1904
CSV_FIELDS = (
    'attribute', 'type', 'valid_samples', 'reference', 'mae', 'rmse',
    'correct_0_15', 'hit_rate_0_15', 'accuracy', 'macro_f1',
)

DEFAULT_METHOD = "strict-0.15"
METHODS = ("tolerance", "interval", "error-only", "strict-0.20", DEFAULT_METHOD)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Relative paths are interpreted from the project root.",
    )
    parser.add_argument("experiment", nargs="?", type=str.upper, default="ALL",
                        choices=(*EXPERIMENTS, "ALL"))
    parser.add_argument("--attribute-method", choices=METHODS,
                        help="print R3-P3 attribute scores using this method (the CSV uses strict-0.15)")
    parser.add_argument("--dry-run", action="store_true", help="print scores without replacing CSVs")
    parser.add_argument("--experiments-dir", type=Path, default=EXPERIMENTS_DIR)
    parser.add_argument("--output-dir", type=Path, help="parent of the result folders (default: --experiments-dir)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.attribute_method is not None and args.experiment != "R3-P3":
        parser.error("--attribute-method requires R3-P3")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers must be nonnegative")
    return args


def count_hits(hit):
    return int(hit.sum()), float(hit.mean())


def score_attributes(stored, knowledge, method):
    labels = stored['labels'].numpy()
    continuous_predictions = stored['continuous_mean'].numpy()
    assert np.isfinite(continuous_predictions).all()
    rows = []
    for i, name in enumerate(knowledge.continuous_names):
        valid = knowledge.continuous_valid[:, i].numpy()[labels]
        target = knowledge.continuous_mean[:, i].numpy()[labels[valid]]
        prediction = continuous_predictions[valid, i]
        error = np.abs(prediction.astype(np.float64) - target)
        row = dict(
            attribute=name, type='continuous', valid_samples=int(valid.sum()),
            reference='true_family_prototype_mean', mae=float(error.mean()),
            rmse=float(np.sqrt(np.mean(np.square(error)))),
        )
        if method == 'tolerance':
            row['correct_0_10'], row['hit_rate_0_10'] = count_hits(error <= 0.10)
            row['correct_0_05'], row['hit_rate_0_05'] = count_hits(error <= 0.05)
        elif method == 'strict-0.20':
            row['correct_lt_0_20'], row['hit_rate_lt_0_20'] = count_hits(error < 0.20)
        elif method == 'strict-0.15':
            row['correct_0_15'], row['hit_rate_0_15'] = count_hits(error < 0.15)
        elif method == 'interval':
            lower = knowledge.continuous_lower[:, i].numpy()[labels[valid]]
            upper = knowledge.continuous_upper[:, i].numpy()[labels[valid]]
            row['reference'] = 'true_family_prototype_interval'
            row['correct_interval'], row['interval_hit_rate'] = count_hits(
                (lower <= prediction) & (prediction <= upper)
            )
            row['point_interval_samples'] = int((lower == upper).sum())
        rows.append(row)

    for name in knowledge.categorical_names:
        valid = knowledge.categorical_valid[name].numpy()[labels]
        target = knowledge.categorical_prototypes[name].numpy()[labels[valid]]
        logits = stored['categorical_logits'][name].numpy()[valid]
        assert np.isfinite(logits).all()
        prediction = logits.argmax(axis=1)
        correct, accuracy = count_hits(prediction == target)
        rows.append(dict(
            attribute=name, type='categorical', valid_samples=int(valid.sum()),
            reference='true_family_prototype_category', correct=correct, accuracy=accuracy,
            macro_f1=float(f1_score(target, prediction, average='macro', zero_division=0)),
        ))
    return rows


def summarize_attribute_counts(rows):
    results = {}
    for kind, count_key in (("continuous", "correct_0_15"), ("categorical", "correct")):
        group = [row for row in rows if row["type"] == kind]
        correct = sum(row[count_key] for row in group)
        total = sum(row["valid_samples"] for row in group)
        results.update({f"{kind}_correct": correct, f"{kind}_total": total, f"{kind}_accuracy": correct / total})
    return results


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_experiments(args):
    groups = EXPERIMENTS if args.experiment == "ALL" else (args.experiment,)
    experiments = project_path(args.experiments_dir)
    output_root = project_path(args.output_dir) if args.output_dir else experiments
    torch.set_num_threads(4)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu or a CUDA-enabled environment.")
    args.split = "test"
    args.knowledge_mode = "correct"
    args.metadata_mode = "correct"
    args.seed = 17
    args.max_batches = None

    results = []
    printed_attributes = []
    for group in groups:
        experiment_dir = output_root / group
        experiment_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".evaluation-", dir=experiment_dir) as scratch:
            scratch = Path(scratch)
            group_results = []
            csv_files = {}
            for name in EXPERIMENTS[group]:
                checkpoint_path = (
                    project_path("results/best_saved.pt") if group == "R3-P3"
                    else experiments / group / f"{name}.pt"
                )
                expected_hash, reference_f1 = REFERENCE_METRICS[name]
                with checkpoint_path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != expected_hash:
                    raise SystemExit(f"Checkpoint SHA-256 differs from the recorded hash: {checkpoint_path}")
                print(f"Evaluating {group} / {name}", file=sys.stderr, flush=True)
                set_seed(args.seed)
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                config = normalize_legacy_config(deepcopy(checkpoint["config"]["config"]))
                selected_epoch = checkpoint["epoch"] + 1
                if name in {"center_gaussian", "rectangle"}:
                    config["dataset"]["support_prior_manifest"] = "datasets/data/prior_manifest.csv"
                    config["dataset"]["support_prior_mode"] = name
                model, knowledge = load_evaluation_model(config, checkpoint, device)
                del checkpoint
                loader = build_loader(config, args.split, args.batch_size, args.num_workers)
                output_dir = scratch / name
                output_dir.mkdir()
                attribute_rows = []

                def capture_attributes(stored, knowledge):
                    attribute_rows.extend(score_attributes(stored, knowledge, DEFAULT_METHOD))
                    if args.attribute_method == DEFAULT_METHOD:
                        printed_attributes.extend(attribute_rows)
                    elif args.attribute_method is not None:
                        printed_attributes.extend(score_attributes(stored, knowledge, args.attribute_method))

                metrics = evaluate(
                    args, config, model, knowledge, loader, output_dir,
                    on_attribute_predictions=capture_attributes if group == "R3-P3" else None,
                )
                del model, loader
                if metrics["samples"] != TEST_SAMPLES:
                    raise RuntimeError(f"{name}: evaluated {metrics['samples']} of {TEST_SAMPLES} test samples")
                predictions = experiment_dir / f"{name}_predictions.csv"
                csv_files[predictions] = output_dir / "predictions.csv"
                result = {
                    "experiment": group,
                    "name": name,
                    "checkpoint": project_relative_path(checkpoint_path),
                    "checkpoint_sha256": digest,
                    "selected_epoch": selected_epoch,
                    "test_samples": metrics["samples"],
                    "test_accuracy": metrics["final"]["accuracy"],
                    "test_balanced_accuracy": metrics["final"]["balanced_accuracy"],
                    "test_macro_f1": metrics["final"]["macro_f1"],
                    "training_record_test_macro_f1": reference_f1,
                    "predictions_file": project_relative_path(predictions),
                }
                if attribute_rows:
                    destination = experiment_dir / "attribute_metrics.csv"
                    generated = output_dir / destination.name
                    write_csv(generated, attribute_rows, CSV_FIELDS)
                    csv_files[destination] = generated
                    result["attribute_metrics_file"] = project_relative_path(destination)
                    result.update(summarize_attribute_counts(attribute_rows))
                group_results.append(result)

            if not args.dry_run:
                summary = scratch / "metrics.csv"
                write_csv(summary, group_results, list(group_results[0]))
                for destination, generated in csv_files.items():
                    generated.replace(destination)
                summary.replace(experiment_dir / summary.name)
            results.extend(group_results)

    return results, printed_attributes


def main():
    args = parse_args()
    results, attributes = evaluate_experiments(args)
    print(json.dumps(attributes if args.attribute_method is not None else results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
