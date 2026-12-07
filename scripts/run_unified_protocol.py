"""Run the locked statistical, robustness, and protocol-audit evaluation.

This script extends the clean capacity-matched IBD-OWM ablation without
changing its data cohort, player split, backbone, training budget, tuning
budget, or selected hyperparameters. It reports ten-seed uncertainty,
prespecified paired tests with Holm correction, deterministic test-time
robustness perturbations, and an audit of legacy protocol-specific scores.

Decision inputs contain observable current/history variables only. Future
quantities remain auxiliary training targets and are never supplied at
validation or test inference time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp, wilcoxon
from sklearn.metrics import accuracy_score, f1_score, log_loss

import run_ibd_ablation as ibd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "interim" / "powerwash.duckdb"

DATA_VERSION_PATH = DATA.with_name("data_version.json")
if not DATA_VERSION_PATH.is_file():
    DATA_VERSION_PATH = ROOT / "metadata" / "data_version.json"
DATA_VERSION = json.loads(DATA_VERSION_PATH.read_text(encoding="utf-8"))
EXPECTED_FINGERPRINTS = DATA_VERSION["formal_protocol_fingerprints"]
SELECTED_HYPERPARAMETERS = {
    "learning_rate": 7e-4,
    "weight_decay": 1e-4,
    "auxiliary_weight": 0.03,
}
SELECTED_TUNING_TRIAL = 2
CANONICAL = {
    "sample_players": 2000,
    "player_offset": 2000,
    "action_per_class": 8000,
    "max_gap_minutes": 720,
    "split_seed": 2026,
    "epochs": 40,
    "batch_size": 512,
    "hidden_dim": 128,
    "dropout": 0.15,
    "evaluation_seeds": 10,
}
ROBUST_CONFIGURATIONS = {"D", "Full IBD-OWM"}
CLEAN_METRICS = [
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "log_loss",
    "brier_score",
    "expected_calibration_error",
    "js_distribution_divergence",
    "normalized_levenshtein",
    "normalized_dtw",
]
PRIMARY_METRICS = ["accuracy", "macro_f1"]
COMPARISONS = [
    ("B+D vs D", "D", "B+D"),
    ("I+B+D vs B+D", "B+D", "I+B+D"),
    ("I+B+D+OWM vs I+B+D", "I+B+D", "I+B+D+OWM"),
    ("Full vs I+B+D+OWM", "I+B+D+OWM", "Full IBD-OWM"),
    ("Full vs D", "D", "Full IBD-OWM"),
]
CONDITION_ORDER = [
    "clean",
    "channel_missing_5pct",
    "channel_missing_10pct",
    "channel_missing_20pct",
    "numeric_noise_0.05sd",
    "numeric_noise_0.10sd",
    "numeric_noise_0.20sd",
    "history_removed",
]
OUTPUT_NAMES = [
    "unified_protocol_results.csv",
    "unified_protocol_seed_metrics.csv",
    "unified_protocol_significance.csv",
    "unified_protocol_robustness.csv",
    "unified_protocol_robustness_seed_metrics.csv",
    "unified_protocol_protocol_audit.csv",
    "unified_protocol_predictions.parquet",
    "unified_protocol_figure_data.csv",
    "unified_protocol_report.md",
    "unified_protocol_SOURCE.md",
    "unified_protocol_metadata.json",
    "unified_protocol.png",
    "unified_protocol.svg",
    "unified_protocol.pdf",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATA)
    parser.add_argument("--sample-players", type=int, default=CANONICAL["sample_players"])
    parser.add_argument("--player-offset", type=int, default=CANONICAL["player_offset"])
    parser.add_argument("--action-per-class", type=int, default=CANONICAL["action_per_class"])
    parser.add_argument("--max-gap-minutes", type=int, default=CANONICAL["max_gap_minutes"])
    parser.add_argument("--split-seed", type=int, default=CANONICAL["split_seed"])
    parser.add_argument("--epochs", type=int, default=CANONICAL["epochs"])
    parser.add_argument("--batch-size", type=int, default=CANONICAL["batch_size"])
    parser.add_argument("--hidden-dim", type=int, default=CANONICAL["hidden_dim"])
    parser.add_argument("--dropout", type=float, default=CANONICAL["dropout"])
    parser.add_argument("--evaluation-seeds", type=int, default=CANONICAL["evaluation_seeds"])
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def canonicalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.smoke:
        args.sample_players = 240
        args.player_offset = CANONICAL["player_offset"]
        args.action_per_class = 400
        args.epochs = 2
        args.evaluation_seeds = 1
        args.bootstrap_repetitions = 50
        return args
    for key, expected in CANONICAL.items():
        actual = getattr(args, key)
        if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Canonical unified protocol requires --{key.replace('_', '-')}={expected}; got {actual}."
            )
    if args.bootstrap_repetitions < 2000:
        raise ValueError("Canonical inference requires at least 2,000 player-bootstrap repetitions.")
    return args


def array_sha256(*arrays: np.ndarray) -> str:
    payload = b"".join(np.ascontiguousarray(array).tobytes() for array in arrays)
    return hashlib.sha256(payload).hexdigest()


def protocol_fingerprints(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    bundle: ibd.MultiTaskBundle,
) -> dict[str, str]:
    return {
        "dataset_sha256": ibd.frame_fingerprint(frame),
        "input_sha256": array_sha256(bundle.input_matrix),
        "auxiliary_targets_sha256": array_sha256(
            bundle.belief_target,
            bundle.intention_target,
            bundle.world_target,
            bundle.governance_target,
        ),
        "split_sha256": array_sha256(split.train, split.validation, split.test),
    }


def validate_fingerprints(fingerprints: dict[str, str], smoke: bool) -> None:
    if smoke:
        return
    mismatches = {
        key: {"expected": EXPECTED_FINGERPRINTS[key], "observed": value}
        for key, value in fingerprints.items()
        if value != EXPECTED_FINGERPRINTS[key]
    }
    if mismatches:
        raise AssertionError(f"Locked clean protocol fingerprint mismatch: {mismatches}")


def raw_feature_groups(feature_names: list[str]) -> dict[str, np.ndarray]:
    groups: dict[str, np.ndarray] = {}
    for raw in ibd.DECISION_NUMERIC:
        expected = f"numeric__{raw}"
        indices = np.flatnonzero(np.asarray(feature_names, dtype=object) == expected)
        if len(indices) != 1:
            raise AssertionError(f"Expected one transformed numeric feature for {raw}; got {len(indices)}.")
        groups[raw] = indices
    for raw in ibd.DECISION_CATEGORICAL:
        prefix = f"categorical__{raw}_"
        indices = np.flatnonzero(
            np.asarray([name.startswith(prefix) for name in feature_names], dtype=bool)
        )
        if len(indices) == 0:
            raise AssertionError(f"No transformed categorical features found for {raw}.")
        groups[raw] = indices
    return groups


def build_robustness_conditions(
    bundle: ibd.MultiTaskBundle,
    split: ibd.SplitIndices,
    split_seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    clean = bundle.input_matrix[split.test].astype(np.float32, copy=True)
    groups = raw_feature_groups(bundle.input_feature_names)
    conditions: dict[str, np.ndarray] = {"clean": clean}

    missing_rng = np.random.default_rng(split_seed + 50_003)
    missing_uniform = missing_rng.random((len(clean), len(groups)))
    group_items = list(groups.items())
    for proportion, name in [
        (0.05, "channel_missing_5pct"),
        (0.10, "channel_missing_10pct"),
        (0.20, "channel_missing_20pct"),
    ]:
        matrix = clean.copy()
        for group_index, (_, columns) in enumerate(group_items):
            rows = np.flatnonzero(missing_uniform[:, group_index] < proportion)
            matrix[np.ix_(rows, columns)] = 0.0
        conditions[name] = matrix

    numeric_columns = np.concatenate([groups[name] for name in ibd.DECISION_NUMERIC])
    noise_rng = np.random.default_rng(split_seed + 70_019)
    base_noise = noise_rng.normal(size=(len(clean), len(numeric_columns))).astype(np.float32)
    for standard_deviation, name in [
        (0.05, "numeric_noise_0.05sd"),
        (0.10, "numeric_noise_0.10sd"),
        (0.20, "numeric_noise_0.20sd"),
    ]:
        matrix = clean.copy()
        matrix[:, numeric_columns] += standard_deviation * base_noise
        conditions[name] = matrix

    history_raw = [
        "playtime_lag_1",
        "task_progress_lag_1",
        "action_lag_1",
        "action_lag_2",
        "action_lag_3",
        "event_lag_1",
        "event_lag_2",
    ]
    history_columns = np.concatenate([groups[name] for name in history_raw])
    history_removed = clean.copy()
    history_removed[:, history_columns] = 0.0
    conditions["history_removed"] = history_removed

    if list(conditions) != CONDITION_ORDER:
        raise AssertionError("Robustness condition order changed unexpectedly.")
    metadata = {
        "missingness_definition": (
            "For each raw observable channel and test row, a fixed nested Bernoulli mask "
            "zeros the full train-fitted transformed channel; 0 is the standardized training "
            "center for numeric inputs and an all-zero unknown vector for one-hot inputs."
        ),
        "noise_definition": (
            "A fixed standard-normal matrix is added only to train-standardized numeric "
            "test inputs at 0.05, 0.10, or 0.20 standard deviations."
        ),
        "history_definition": "All seven lagged observable channels are zeroed at test time.",
        "shared_masks": True,
        "nested_missingness": True,
        "raw_channel_count": len(groups),
        "numeric_transformed_columns": int(len(numeric_columns)),
        "history_raw_channels": history_raw,
        "history_transformed_columns": int(len(history_columns)),
        "perturbation_seed_missing": split_seed + 50_003,
        "perturbation_seed_noise": split_seed + 70_019,
    }
    return conditions, metadata


def basic_probability_metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = probability.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(len(ibd.LABELS)),
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(log_loss(truth, probability, labels=np.arange(len(ibd.LABELS)))),
    }


def holm_adjust(values: pd.Series) -> pd.Series:
    p_values = values.to_numpy(dtype=float)
    adjusted = np.full(len(p_values), np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p_values))
    if len(valid) == 0:
        return pd.Series(adjusted, index=values.index)
    ordered = valid[np.argsort(p_values[valid], kind="mergesort")]
    running = 0.0
    total = len(ordered)
    for rank, index in enumerate(ordered):
        candidate = min(1.0, (total - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return pd.Series(adjusted, index=values.index)


def paired_seed_statistics(differences: np.ndarray) -> dict[str, float]:
    differences = np.asarray(differences, dtype=float)
    count = len(differences)
    mean = float(np.mean(differences))
    standard_deviation = float(np.std(differences, ddof=1)) if count > 1 else 0.0
    if count > 1 and standard_deviation > 0:
        margin = float(student_t.ppf(0.975, count - 1) * standard_deviation / math.sqrt(count))
        t_p_value = float(ttest_1samp(differences, popmean=0.0).pvalue)
        effect_size = mean / standard_deviation
    else:
        margin = 0.0
        t_p_value = 1.0 if math.isclose(mean, 0.0, abs_tol=1e-15) else 0.0
        effect_size = 0.0 if math.isclose(mean, 0.0, abs_tol=1e-15) else math.copysign(math.inf, mean)
    if np.allclose(differences, 0.0):
        wilcoxon_p_value = 1.0
    else:
        wilcoxon_p_value = float(
            wilcoxon(differences, zero_method="wilcox", alternative="two-sided").pvalue
        )
    return {
        "seed_delta_mean": mean,
        "seed_delta_std": standard_deviation,
        "seed_delta_ci_low": mean - margin,
        "seed_delta_ci_high": mean + margin,
        "cohen_dz": float(effect_size),
        "paired_t_p_value": t_p_value,
        "seed_sign_flip_p_value": ibd.paired_seed_sign_flip_p_value(differences),
        "wilcoxon_p_value": wilcoxon_p_value,
    }


def metric_function(metric: str) -> Callable[[np.ndarray, np.ndarray], float]:
    if metric == "accuracy":
        return lambda truth, prediction: float(accuracy_score(truth, prediction))
    if metric == "macro_f1":
        return lambda truth, prediction: float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(len(ibd.LABELS)),
                average="macro",
                zero_division=0,
            )
        )
    raise KeyError(metric)


def clustered_player_bootstrap(
    truth: np.ndarray,
    previous: np.ndarray,
    current: np.ndarray,
    players: np.ndarray,
    metric: str,
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    score = metric_function(metric)
    observed = score(truth, current) - score(truth, previous)
    unique_players = np.unique(players)
    rows_by_player = {player: np.flatnonzero(players == player) for player in unique_players}
    rng = np.random.default_rng(seed)
    differences = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        sampled = rng.choice(unique_players, size=len(unique_players), replace=True)
        rows = np.concatenate([rows_by_player[player] for player in sampled])
        differences[repetition] = score(truth[rows], current[rows]) - score(
            truth[rows], previous[rows]
        )
    lower, upper = np.quantile(differences, [0.025, 0.975])
    tail_count = min(int(np.sum(differences <= 0)), int(np.sum(differences >= 0)))
    p_value = min(1.0, 2.0 * (tail_count + 1) / (repetitions + 1))
    return {
        "ensemble_delta": float(observed),
        "player_bootstrap_ci_low": float(lower),
        "player_bootstrap_ci_high": float(upper),
        "player_bootstrap_p_value": float(p_value),
    }


def metric_from_confusion(confusion: np.ndarray, metric: str) -> np.ndarray:
    confusion = np.asarray(confusion, dtype=float)
    if metric == "accuracy":
        numerator = np.trace(confusion, axis1=-2, axis2=-1)
        denominator = confusion.sum(axis=(-2, -1))
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=float),
            where=denominator > 0,
        )
    if metric == "macro_f1":
        true_positive = np.diagonal(confusion, axis1=-2, axis2=-1)
        denominator = confusion.sum(axis=-1) + confusion.sum(axis=-2)
        per_class = np.divide(
            2.0 * true_positive,
            denominator,
            out=np.zeros_like(true_positive, dtype=float),
            where=denominator > 0,
        )
        return per_class.mean(axis=-1)
    raise KeyError(metric)


def seed_player_confusions(
    truth: np.ndarray,
    predictions: list[np.ndarray],
    players: np.ndarray,
) -> np.ndarray:
    _, player_index = np.unique(players, return_inverse=True)
    class_count = len(ibd.LABELS)
    player_count = int(player_index.max()) + 1
    output = np.zeros(
        (len(predictions), player_count, class_count, class_count), dtype=np.int32
    )
    for seed_index, probability in enumerate(predictions):
        predicted = probability.argmax(axis=1)
        encoded = (
            player_index * class_count * class_count
            + truth * class_count
            + predicted
        )
        output[seed_index] = np.bincount(
            encoded,
            minlength=player_count * class_count * class_count,
        ).reshape(player_count, class_count, class_count)
    return output


def paired_seed_player_bootstrap(
    truth: np.ndarray,
    previous_probabilities: list[np.ndarray],
    current_probabilities: list[np.ndarray],
    players: np.ndarray,
    metric: str,
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    """Jointly resample paired training seeds and clustered test players."""

    previous_confusion = seed_player_confusions(truth, previous_probabilities, players)
    current_confusion = seed_player_confusions(truth, current_probabilities, players)
    if previous_confusion.shape != current_confusion.shape:
        raise AssertionError("Hierarchical bootstrap prediction shapes do not match.")
    seed_count, player_count = previous_confusion.shape[:2]
    rng = np.random.default_rng(seed)
    player_draws = rng.integers(0, player_count, size=(repetitions, player_count))
    player_multiplicity = np.zeros((repetitions, player_count), dtype=np.float32)
    np.add.at(
        player_multiplicity,
        (np.repeat(np.arange(repetitions), player_count), player_draws.ravel()),
        1.0,
    )
    previous_resampled = np.einsum(
        "rp,spij->rsij",
        player_multiplicity,
        previous_confusion.astype(np.float32),
        optimize=True,
    )
    current_resampled = np.einsum(
        "rp,spij->rsij",
        player_multiplicity,
        current_confusion.astype(np.float32),
        optimize=True,
    )
    previous_scores = metric_from_confusion(previous_resampled, metric)
    current_scores = metric_from_confusion(current_resampled, metric)
    seed_draws = rng.integers(0, seed_count, size=(repetitions, seed_count))
    repetition_index = np.arange(repetitions)[:, None]
    differences = (
        current_scores[repetition_index, seed_draws]
        - previous_scores[repetition_index, seed_draws]
    ).mean(axis=1)
    previous_observed = metric_from_confusion(previous_confusion.sum(axis=1), metric)
    current_observed = metric_from_confusion(current_confusion.sum(axis=1), metric)
    observed = float(np.mean(current_observed - previous_observed))
    lower, upper = np.quantile(differences, [0.025, 0.975])
    tail_count = min(int(np.sum(differences <= 0)), int(np.sum(differences >= 0)))
    p_value = min(1.0, 2.0 * (tail_count + 1) / (repetitions + 1))
    return {
        "hierarchical_delta": observed,
        "hierarchical_ci_low": float(lower),
        "hierarchical_ci_high": float(upper),
        "hierarchical_p_value": float(p_value),
    }


class PredictionWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.writer: pq.ParquetWriter | None = None
        self.schema = pa.schema(
            [
                ("configuration", pa.string()),
                ("seed", pa.int32()),
                ("condition", pa.string()),
                ("row_index", pa.int32()),
                ("pid", pa.string()),
                ("time", pa.timestamp("ns")),
                ("truth", pa.int8()),
                ("prediction", pa.int8()),
                *[(f"probability_{label}", pa.float32()) for label in ibd.LABELS],
            ]
        )

    def append(
        self,
        configuration: str,
        seed: int,
        condition: str,
        frame: pd.DataFrame,
        split: ibd.SplitIndices,
        truth: np.ndarray,
        probability: np.ndarray,
    ) -> None:
        test_frame = frame.iloc[split.test]
        count = len(test_frame)
        arrays: list[pa.Array] = [
            pa.array([configuration] * count, type=pa.string()),
            pa.array(np.full(count, seed, dtype=np.int32), type=pa.int32()),
            pa.array([condition] * count, type=pa.string()),
            pa.array(split.test.astype(np.int32), type=pa.int32()),
            pa.array(test_frame["pid"].astype(str).tolist(), type=pa.string()),
            pa.array(pd.to_datetime(test_frame["time"]).to_numpy(), type=pa.timestamp("ns")),
            pa.array(truth.astype(np.int8), type=pa.int8()),
            pa.array(probability.argmax(axis=1).astype(np.int8), type=pa.int8()),
        ]
        arrays.extend(
            pa.array(probability[:, index].astype(np.float32), type=pa.float32())
            for index in range(len(ibd.LABELS))
        )
        table = pa.Table.from_arrays(arrays, schema=self.schema)
        if self.writer is None:
            self.writer = pq.ParquetWriter(
                self.path,
                self.schema,
                compression="zstd",
                use_dictionary=["configuration", "condition", "pid"],
            )
        self.writer.write_table(table)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def summarize_clean_results(
    seed_metrics: pd.DataFrame,
    ensemble_probabilities: dict[str, np.ndarray],
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    y: np.ndarray,
    parameter_count: int,
    fingerprints: dict[str, str],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for order, (configuration, active_modules) in enumerate(ibd.CONFIGURATIONS, start=1):
        selected = seed_metrics[seed_metrics["configuration"] == configuration]
        ensemble = ibd.evaluate_probability(
            frame,
            split,
            y,
            ensemble_probabilities[configuration],
        )
        row: dict[str, Any] = {
            "order": order,
            "configuration": configuration,
            "active_modules": "+".join(
                module for module in ["I", "B", "D", "OWM", "G"] if module in active_modules
            ),
            "n_train": len(split.train),
            "n_validation": len(split.validation),
            "n_test": len(split.test),
            "trainable_parameters": parameter_count,
            "epochs_per_run": args.epochs,
            "evaluation_seeds": args.evaluation_seeds,
            "tuning_trials": len(ibd.HYPERPARAMETERS),
            "selected_tuning_trial": SELECTED_TUNING_TRIAL,
            **{f"selected_{key}": value for key, value in SELECTED_HYPERPARAMETERS.items()},
            **fingerprints,
        }
        for metric in CLEAN_METRICS:
            values = selected[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            row[f"ensemble_{metric}"] = ensemble[metric]
        row["best_epoch_mean"] = float(selected["best_epoch"].mean())
        row["best_epoch_std"] = float(selected["best_epoch"].std(ddof=1))
        row["training_seconds_mean"] = float(selected["training_seconds"].mean())
        row["training_seconds_std"] = float(selected["training_seconds"].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def build_significance_table(
    seed_metrics: pd.DataFrame,
    seed_probabilities: dict[str, list[np.ndarray]],
    ensemble_probabilities: dict[str, np.ndarray],
    truth: np.ndarray,
    players: np.ndarray,
    repetitions: int,
    split_seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for comparison_index, (comparison, previous, current) in enumerate(COMPARISONS):
        previous_rows = (
            seed_metrics[seed_metrics["configuration"] == previous]
            .set_index("seed")
            .sort_index()
        )
        current_rows = (
            seed_metrics[seed_metrics["configuration"] == current]
            .set_index("seed")
            .sort_index()
        )
        if not previous_rows.index.equals(current_rows.index):
            raise AssertionError(f"Seed pairing failed for {comparison}.")
        previous_prediction = ensemble_probabilities[previous].argmax(axis=1)
        current_prediction = ensemble_probabilities[current].argmax(axis=1)
        for metric_index, metric in enumerate(PRIMARY_METRICS):
            differences = (
                current_rows[metric].to_numpy(dtype=float)
                - previous_rows[metric].to_numpy(dtype=float)
            )
            seed_statistics = paired_seed_statistics(differences)
            bootstrap = clustered_player_bootstrap(
                truth,
                previous_prediction,
                current_prediction,
                players,
                metric,
                repetitions,
                split_seed + 1_000 + 101 * comparison_index + metric_index,
            )
            hierarchical = paired_seed_player_bootstrap(
                truth,
                seed_probabilities[previous],
                seed_probabilities[current],
                players,
                metric,
                repetitions,
                split_seed + 5_000 + 101 * comparison_index + metric_index,
            )
            row = {
                "comparison_order": comparison_index + 1,
                "comparison": comparison,
                "previous_configuration": previous,
                "current_configuration": current,
                "metric": metric,
                "n_seeds": len(differences),
                **seed_statistics,
                **hierarchical,
                **bootstrap,
                "mcnemar_p_value": (
                    ibd.mcnemar_p_value(truth, previous_prediction, current_prediction)
                    if metric == "accuracy"
                    else np.nan
                ),
            }
            rows.append(row)
    table = pd.DataFrame(rows)
    for metric in PRIMARY_METRICS:
        selected = table["metric"] == metric
        for column in [
            "seed_sign_flip_p_value",
            "wilcoxon_p_value",
            "paired_t_p_value",
            "hierarchical_p_value",
            "player_bootstrap_p_value",
            "mcnemar_p_value",
        ]:
            table.loc[selected, f"{column}_holm"] = holm_adjust(
                table.loc[selected, column]
            ).to_numpy()
    table["primary_significant"] = (
        (table["hierarchical_p_value_holm"] < 0.05)
        & (
            (table["hierarchical_ci_low"] > 0)
            | (table["hierarchical_ci_high"] < 0)
        )
    )
    return table


def build_robustness_summary(
    seed_metrics: pd.DataFrame,
    probabilities: dict[str, dict[str, list[np.ndarray]]],
    truth: np.ndarray,
    players: np.ndarray,
    repetitions: int,
    split_seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for configuration_index, configuration in enumerate(sorted(ROBUST_CONFIGURATIONS)):
        configuration_rows = seed_metrics[seed_metrics["configuration"] == configuration]
        clean_rows = (
            configuration_rows[configuration_rows["condition"] == "clean"]
            .set_index("seed")
            .sort_index()
        )
        clean_ensemble = np.mean(probabilities[configuration]["clean"], axis=0)
        clean_prediction = clean_ensemble.argmax(axis=1)
        for condition_index, condition in enumerate(CONDITION_ORDER):
            condition_rows = (
                configuration_rows[configuration_rows["condition"] == condition]
                .set_index("seed")
                .sort_index()
            )
            if not clean_rows.index.equals(condition_rows.index):
                raise AssertionError(f"Robustness seed pairing failed for {configuration}/{condition}.")
            condition_ensemble = np.mean(probabilities[configuration][condition], axis=0)
            condition_prediction = condition_ensemble.argmax(axis=1)
            for metric_index, metric in enumerate(PRIMARY_METRICS):
                clean_values = clean_rows[metric].to_numpy(dtype=float)
                values = condition_rows[metric].to_numpy(dtype=float)
                difference = values - clean_values
                if condition == "clean":
                    seed_statistics = {
                        "seed_delta_mean": 0.0,
                        "seed_delta_std": 0.0,
                        "seed_delta_ci_low": 0.0,
                        "seed_delta_ci_high": 0.0,
                        "cohen_dz": 0.0,
                        "paired_t_p_value": 1.0,
                        "seed_sign_flip_p_value": 1.0,
                        "wilcoxon_p_value": 1.0,
                    }
                    score = metric_function(metric)
                    bootstrap = {
                        "ensemble_delta": 0.0,
                        "player_bootstrap_ci_low": 0.0,
                        "player_bootstrap_ci_high": 0.0,
                        "player_bootstrap_p_value": 1.0,
                    }
                    hierarchical = {
                        "hierarchical_delta": 0.0,
                        "hierarchical_ci_low": 0.0,
                        "hierarchical_ci_high": 0.0,
                        "hierarchical_p_value": 1.0,
                    }
                    ensemble_value = score(truth, condition_prediction)
                    ensemble_clean = ensemble_value
                else:
                    seed_statistics = paired_seed_statistics(difference)
                    bootstrap = clustered_player_bootstrap(
                        truth,
                        clean_prediction,
                        condition_prediction,
                        players,
                        metric,
                        repetitions,
                        split_seed
                        + 20_000
                        + 1_000 * configuration_index
                        + 10 * condition_index
                        + metric_index,
                    )
                    hierarchical = paired_seed_player_bootstrap(
                        truth,
                        probabilities[configuration]["clean"],
                        probabilities[configuration][condition],
                        players,
                        metric,
                        repetitions,
                        split_seed
                        + 30_000
                        + 1_000 * configuration_index
                        + 10 * condition_index
                        + metric_index,
                    )
                    score = metric_function(metric)
                    ensemble_clean = score(truth, clean_prediction)
                    ensemble_value = score(truth, condition_prediction)
                rows.append(
                    {
                        "configuration": configuration,
                        "condition_order": condition_index,
                        "condition": condition,
                        "metric": metric,
                        "n_seeds": len(values),
                        "value_mean": float(np.mean(values)),
                        "value_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                        "clean_mean": float(np.mean(clean_values)),
                        "clean_std": (
                            float(np.std(clean_values, ddof=1)) if len(clean_values) > 1 else 0.0
                        ),
                        "ensemble_value": ensemble_value,
                        "ensemble_clean": ensemble_clean,
                        **seed_statistics,
                        **hierarchical,
                        **bootstrap,
                    }
                )
    table = pd.DataFrame(rows)
    for configuration in sorted(ROBUST_CONFIGURATIONS):
        for metric in PRIMARY_METRICS:
            family = (
                (table["configuration"] == configuration)
                & (table["metric"] == metric)
                & (table["condition"] != "clean")
            )
            for column in [
                "seed_sign_flip_p_value",
                "wilcoxon_p_value",
                "paired_t_p_value",
                "hierarchical_p_value",
                "player_bootstrap_p_value",
            ]:
                table.loc[family, f"{column}_holm"] = holm_adjust(
                    table.loc[family, column]
                ).to_numpy()
    table["robustness_significant"] = (
        (table["condition"] != "clean")
        & (table["hierarchical_p_value_holm"] < 0.05)
        & (
            (table["hierarchical_ci_low"] > 0)
            | (table["hierarchical_ci_high"] < 0)
        )
    )
    return table


def build_protocol_audit(clean_results: pd.DataFrame) -> pd.DataFrame:
    # Display-only snapshots preserve the explanation of previously reported,
    # non-comparable values without retaining obsolete result bundles.
    legacy_main = pd.Series(
        {
            "accuracy": 0.8132045089,
            "macro_f1": 0.8118841999,
            "n_train": 9975,
            "n_val": 2920,
            "n_test": 3105,
        }
    )
    official = pd.Series(
        {
            "accuracy": 0.7838776928,
            "macro_f1": 0.7832967378,
            "n_train": 10680,
            "n_val": 2442,
            "n_test": 2878,
        }
    )
    family = pd.Series(
        {
            "accuracy": 0.8188845941,
            "macro_f1": 0.8177124070,
            "n_train": 6865,
            "n_val": 1324,
            "n_test": 1811,
        }
    )
    supplement = pd.Series(
        {
            "accuracy": 0.7951635846,
            "macro_f1": 0.7940153902,
            "n_test": 2109,
        }
    )
    full = clean_results[clean_results["configuration"] == "Full IBD-OWM"].iloc[0]
    future_fields = "minutes_to_next; progress_delta; psychological_delta; reasoning_reward"
    rows = [
        {
            "protocol_order": 1,
            "protocol": "Legacy main decision table",
            "reported_display_accuracy": "0.8132",
            "accuracy": float(legacy_main["accuracy"]),
            "accuracy_std": np.nan,
            "macro_f1": float(legacy_main["macro_f1"]),
            "n_train": int(legacy_main["n_train"]),
            "n_validation": int(legacy_main["n_val"]),
            "n_test": int(legacy_main["n_test"]),
            "class_cap": 4000,
            "seed_runs": 1,
            "model_implementation": "Tuned HGB/Markov IBD decision model",
            "sampling_and_split": "Legacy stochastic balanced sample; legacy player split",
            "future_derived_decision_inputs": future_fields,
            "status": "legacy_non_comparable",
            "explanation": "Different cohort, split, feature set, implementation, and one-run reporting.",
        },
        {
            "protocol_order": 2,
            "protocol": "Official-baseline common split",
            "reported_display_accuracy": "0.7839",
            "accuracy": float(official["accuracy"]),
            "accuracy_std": np.nan,
            "macro_f1": float(official["macro_f1"]),
            "n_train": int(official["n_train"]),
            "n_validation": int(official["n_val"]),
            "n_test": int(official["n_test"]),
            "class_cap": 4000,
            "seed_runs": 1,
            "model_implementation": "Tuned HGB IBD on sequence-filtered baseline split",
            "sampling_and_split": "Sequence length 8; separate common split for official baselines",
            "future_derived_decision_inputs": future_fields,
            "status": "legacy_non_comparable",
            "explanation": "Different sequence eligibility, split, feature set, implementation, and one run.",
        },
        {
            "protocol_order": 3,
            "protocol": "Method-family table",
            "reported_display_accuracy": "0.8189",
            "accuracy": float(family["accuracy"]),
            "accuracy_std": np.nan,
            "macro_f1": float(family["macro_f1"]),
            "n_train": int(family["n_train"]),
            "n_validation": int(family["n_val"]),
            "n_test": int(family["n_test"]),
            "class_cap": 2500,
            "seed_runs": 1,
            "model_implementation": "IBD/BID method-family implementation",
            "sampling_and_split": "2,500/class legacy stochastic sample; independent player split",
            "future_derived_decision_inputs": future_fields,
            "status": "legacy_non_comparable",
            "explanation": "Different class cap, cohort, split, features, implementation, and one run.",
        },
        {
            "protocol_order": 4,
            "protocol": "Supplementary robustness clean",
            "reported_display_accuracy": "0.7952",
            "accuracy": float(supplement["accuracy"]),
            "accuracy_std": np.nan,
            "macro_f1": float(supplement["macro_f1"]),
            "n_train": np.nan,
            "n_validation": np.nan,
            "n_test": int(supplement["n_test"]),
            "class_cap": 3000,
            "seed_runs": 1,
            "model_implementation": "Supplementary tuned IBD/BID",
            "sampling_and_split": "3,000/class legacy stochastic sample; supplementary split",
            "future_derived_decision_inputs": future_fields,
            "status": "legacy_non_comparable",
            "explanation": "Different class cap, test set, feature set, implementation, and one run.",
        },
        {
            "protocol_order": 5,
            "protocol": "Unified leakage-safe Full IBD-OWM",
            "reported_display_accuracy": f"{full['accuracy_mean']:.4f} +/- {full['accuracy_std']:.4f}",
            "accuracy": float(full["accuracy_mean"]),
            "accuracy_std": float(full["accuracy_std"]),
            "macro_f1": float(full["macro_f1_mean"]),
            "n_train": int(full["n_train"]),
            "n_validation": int(full["n_validation"]),
            "n_test": int(full["n_test"]),
            "class_cap": 8000,
            "seed_runs": int(full["evaluation_seeds"]),
            "model_implementation": "Fixed-capacity PyTorch IBD-OWM backbone",
            "sampling_and_split": "Deterministic 8,000/class cohort; locked 70/15/15 player split",
            "future_derived_decision_inputs": "none",
            "status": "primary",
            "explanation": "Canonical primary estimate with ten paired seeds and observable-only inference.",
        },
    ]
    return pd.DataFrame(rows)


def build_figure_data(
    clean_results: pd.DataFrame,
    significance: pd.DataFrame,
    robustness: pd.DataFrame,
    audit: pd.DataFrame,
) -> pd.DataFrame:
    frames = []
    clean = clean_results[
        ["order", "configuration", "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std"]
    ].copy()
    clean.insert(0, "panel", "A_clean_results")
    frames.append(clean)
    effects = significance[significance["metric"] == "accuracy"][
        [
            "comparison_order",
            "comparison",
            "hierarchical_delta",
            "hierarchical_ci_low",
            "hierarchical_ci_high",
            "hierarchical_p_value_holm",
        ]
    ].copy()
    effects.insert(0, "panel", "B_paired_effects")
    frames.append(effects)
    robust = robustness[
        (robustness["configuration"] == "Full IBD-OWM")
        & (robustness["metric"] == "accuracy")
    ][
        [
            "condition_order",
            "condition",
            "value_mean",
            "value_std",
            "seed_delta_mean",
            "player_bootstrap_p_value_holm",
        ]
    ].copy()
    robust.insert(0, "panel", "C_robustness")
    frames.append(robust)
    audited = audit[
        ["protocol_order", "protocol", "accuracy", "accuracy_std", "status", "reported_display_accuracy"]
    ].copy()
    audited.insert(0, "panel", "D_protocol_audit")
    frames.append(audited)
    return pd.concat(frames, ignore_index=True, sort=False)


def plot_figure(
    clean_results: pd.DataFrame,
    significance: pd.DataFrame,
    robustness: pd.DataFrame,
    audit: pd.DataFrame,
    output_base: Path,
) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    colors = ["#4C78A8", "#72B7B2", "#F2CF5B", "#F58518", "#B279A2"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), constrained_layout=True)

    ax = axes[0, 0]
    x = np.arange(len(clean_results))
    ax.errorbar(
        x,
        clean_results["accuracy_mean"],
        yerr=clean_results["accuracy_std"],
        fmt="none",
        ecolor="#303030",
        elinewidth=0.9,
        capsize=2.5,
        zorder=1,
    )
    ax.scatter(x, clean_results["accuracy_mean"], c=colors, s=34, edgecolor="white", linewidth=0.5, zorder=2)
    ax.set_xticks(x, ["D", "B+D", "I+B+D", "+OWM", "Full"], rotation=20, ha="right")
    lower = float((clean_results["accuracy_mean"] - clean_results["accuracy_std"]).min())
    upper = float((clean_results["accuracy_mean"] + clean_results["accuracy_std"]).max())
    padding = max(0.003, 0.35 * (upper - lower))
    ax.set_ylim(lower - padding, upper + padding)
    ax.set_ylabel("Test accuracy")
    ax.set_title("A  Locked ten-seed estimates", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    ax.text(0.99, 0.02, "mean +/- SD", transform=ax.transAxes, ha="right", va="bottom", color="#555555")

    ax = axes[0, 1]
    effects = significance[significance["metric"] == "accuracy"].sort_values("comparison_order")
    y_position = np.arange(len(effects))[::-1]
    effect_colors = ["#C44E52" if value < 0 else "#2A9D8F" for value in effects["hierarchical_delta"]]
    for position, (_, row), color in zip(y_position, effects.iterrows(), effect_colors):
        ax.plot(
            [row["hierarchical_ci_low"], row["hierarchical_ci_high"]],
            [position, position],
            color=color,
            linewidth=1.4,
        )
        ax.scatter(row["hierarchical_delta"], position, color=color, s=24, edgecolor="white", linewidth=0.4, zorder=2)
        if row["hierarchical_p_value_holm"] < 0.05:
            ax.text(row["hierarchical_ci_high"] + 0.00035, position, "*", va="center", fontsize=8)
    ax.axvline(0, color="#555555", linewidth=0.7, linestyle="--")
    ax.set_yticks(y_position, effects["comparison"])
    ax.set_xlabel("Paired mean accuracy difference")
    ax.set_title("B  Prespecified seed x player effects", loc="left", fontweight="bold")
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.5)
    ax.text(
        0.99,
        0.98,
        "Two-level bootstrap 95% CI",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#555555",
    )

    ax = axes[1, 0]
    robust = robustness[
        (robustness["configuration"] == "Full IBD-OWM")
        & (robustness["metric"] == "accuracy")
    ].sort_values("condition_order")
    short_labels = ["Clean", "Miss 5%", "Miss 10%", "Miss 20%", "Noise .05", "Noise .10", "Noise .20", "No history"]
    robust_x = np.arange(len(robust))
    robust_colors = ["#303030"] + ["#4C78A8"] * 3 + ["#F58518"] * 3 + ["#B279A2"]
    ax.errorbar(
        robust_x,
        robust["value_mean"],
        yerr=robust["value_std"],
        fmt="none",
        ecolor="#454545",
        elinewidth=0.8,
        capsize=2,
        zorder=1,
    )
    ax.scatter(robust_x, robust["value_mean"], c=robust_colors, s=28, edgecolor="white", linewidth=0.4, zorder=2)
    ax.axvline(3.5, color="#D8D8D8", linewidth=0.6)
    ax.axvline(6.5, color="#D8D8D8", linewidth=0.6)
    ax.set_xticks(robust_x, short_labels, rotation=25, ha="right")
    ax.set_ylabel("Full IBD-OWM accuracy")
    ax.set_title("C  Fixed-mask test-time robustness", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    ax.text(
        0.99,
        0.98,
        "Synthetic perturbations; mean +/- SD",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#555555",
    )

    ax = axes[1, 1]
    audited = audit.sort_values("protocol_order")
    audit_y = np.arange(len(audited))[::-1]
    audit_colors = ["#9B9B9B" if status != "primary" else "#2A9D8F" for status in audited["status"]]
    ax.scatter(audited["accuracy"], audit_y, c=audit_colors, s=32, edgecolor="white", linewidth=0.5)
    primary = audited["status"] == "primary"
    if primary.any():
        primary_row = audited[primary].iloc[0]
        primary_position = audit_y[np.flatnonzero(primary.to_numpy())[0]]
        ax.errorbar(
            primary_row["accuracy"],
            primary_position,
            xerr=primary_row["accuracy_std"],
            fmt="none",
            ecolor="#2A9D8F",
            capsize=2.5,
            linewidth=1.2,
        )
    labels = [
        "Legacy main (0.8132)",
        "Official split (0.7839)",
        "Method family (0.8189)",
        "Supplement (0.7952)",
        "Unified primary",
    ]
    ax.set_yticks(audit_y, labels)
    ax.set_xlabel("Reported accuracy")
    ax.set_title("D  Protocol audit", loc="left", fontweight="bold")
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.5)
    ax.text(
        0.02,
        0.98,
        "Legacy points are not directly comparable",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="#555555",
    )

    for label, ax in zip(["A", "B", "C", "D"], axes.flat):
        ax.tick_params(width=0.6, length=3)
        ax.set_facecolor("white")
        ax.set_gid(f"panel_{label}")
    fig.patch.set_facecolor("white")
    fig.savefig(output_base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    selected = frame[columns].copy()
    for column in selected.columns:
        if pd.api.types.is_float_dtype(selected[column]):
            selected[column] = selected[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.{digits}f}"
            )
    return selected.to_markdown(index=False)


def build_report(
    clean_results: pd.DataFrame,
    significance: pd.DataFrame,
    robustness: pd.DataFrame,
    audit: pd.DataFrame,
    fingerprints: dict[str, str],
    perturbation_metadata: dict[str, Any],
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    parameter_count: int,
    seeds: list[int],
    args: argparse.Namespace,
    elapsed_seconds: float,
    device: torch.device,
) -> str:
    clean_display = clean_results.copy()
    clean_display["accuracy_mean_sd"] = clean_display.apply(
        lambda row: f"{row['accuracy_mean']:.4f} +/- {row['accuracy_std']:.4f}", axis=1
    )
    clean_display["macro_f1_mean_sd"] = clean_display.apply(
        lambda row: f"{row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f}", axis=1
    )
    accuracy_significance = significance[significance["metric"] == "accuracy"].copy()
    full_robustness = robustness[
        (robustness["configuration"] == "Full IBD-OWM")
        & (robustness["metric"] == "accuracy")
    ].copy()
    supported_rows = accuracy_significance[accuracy_significance["primary_significant"]]
    supported = [
        f"{row['comparison']} ({'increase' if row['hierarchical_delta'] > 0 else 'decrease'})"
        for _, row in supported_rows.iterrows()
    ]
    endpoint = accuracy_significance[accuracy_significance["comparison"] == "Full vs D"].iloc[0]
    return f"""# Unified Statistical and Robustness Protocol

## Locked Experimental Protocol

- Dataset / input / auxiliary-target / split fingerprints: `{fingerprints['dataset_sha256']}`, `{fingerprints['input_sha256']}`, `{fingerprints['auxiliary_targets_sha256']}`, `{fingerprints['split_sha256']}`.
- Rows / players: {len(frame)} / {frame['pid'].nunique()}.
- Player-disjoint rows (train / validation / test): {len(split.train)} / {len(split.validation)} / {len(split.test)}.
- Player-disjoint test players: {frame.iloc[split.test]['pid'].nunique()}.
- Balanced class cap: {args.action_per_class} transitions per action.
- Fixed backbone: {parameter_count:,} trainable parameters for every configuration.
- Shared training budget: {args.epochs} maximum epochs, batch size {args.batch_size}, validation checkpoint selection, and the same ten final seeds.
- Equal tuning budget: {len(ibd.HYPERPARAMETERS)} trials per configuration; locked shared trial {SELECTED_TUNING_TRIAL} selected before robustness testing ({json.dumps(SELECTED_HYPERPARAMETERS)}).
- Final seeds: {seeds}.
- Inference inputs: observable current/history variables only; all fields in the future-derived denylist remain excluded.

## Ten-Seed Results

{markdown_table(clean_display, ['configuration', 'trainable_parameters', 'accuracy_mean_sd', 'macro_f1_mean_sd', 'ensemble_accuracy', 'ensemble_macro_f1', 'ensemble_normalized_dtw'])}

Values before the ensemble columns are arithmetic mean +/- sample SD over the same ten paired seeds. The ensemble averages class probabilities across those seeds.

## Prespecified Paired Tests

{markdown_table(accuracy_significance, ['comparison', 'hierarchical_delta', 'hierarchical_ci_low', 'hierarchical_ci_high', 'hierarchical_p_value_holm', 'seed_delta_mean', 'seed_sign_flip_p_value_holm', 'ensemble_delta', 'player_bootstrap_p_value_holm'])}

The primary inferential test is a paired two-level bootstrap that jointly resamples the ten matched training seeds and the 288 clustered test players, with Holm correction across the five prespecified comparisons. Paired t intervals, exact sign-flip tests, and Wilcoxon tests provide seed-level sensitivity analyses. The player-clustered bootstrap on the fixed ensemble and exact McNemar tests are conditional paired-prediction diagnostics and are retained in the CSV.

- Holm-significant two-level accuracy comparisons: {supported if supported else 'none'}.
- Full-versus-D two-level difference: {endpoint['hierarchical_delta']:+.4f} (95% seed x player bootstrap CI {endpoint['hierarchical_ci_low']:+.4f} to {endpoint['hierarchical_ci_high']:+.4f}; Holm p={endpoint['hierarchical_p_value_holm']:.4f}).
- Full-versus-D seed mean difference: {endpoint['seed_delta_mean']:+.4f} (95% paired-seed CI {endpoint['seed_delta_ci_low']:+.4f} to {endpoint['seed_delta_ci_high']:+.4f}).
- Full-versus-D fixed-ensemble difference: {endpoint['ensemble_delta']:+.4f} (95% conditional player-bootstrap CI {endpoint['player_bootstrap_ci_low']:+.4f} to {endpoint['player_bootstrap_ci_high']:+.4f}; Holm p={endpoint['player_bootstrap_p_value_holm']:.4f}).

The endpoint is interpreted as parity unless its corrected two-level bootstrap interval and p-value support a directional difference. Module-specific auxiliary improvements from the clean ablation remain separate from action-prediction increments.

## Robustness

{markdown_table(full_robustness, ['condition', 'value_mean', 'value_std', 'hierarchical_delta', 'hierarchical_ci_low', 'hierarchical_ci_high', 'hierarchical_p_value_holm', 'seed_delta_mean'])}

Robustness perturbations are deterministic and shared across configurations and seeds. {perturbation_metadata['missingness_definition']} {perturbation_metadata['noise_definition']} {perturbation_metadata['history_definition']} Training data and parameters are unchanged. These tests measure synthetic input sensitivity, not robustness to every real deployment shift.

## Why Four IBD Accuracies Appeared

{markdown_table(audit, ['protocol', 'reported_display_accuracy', 'n_train', 'n_validation', 'n_test', 'class_cap', 'seed_runs', 'future_derived_decision_inputs', 'status'])}

The values 0.8132, 0.7839, 0.8189, and 0.7952 are not repeated random-seed estimates of one model. They came from four single-run protocols with different class caps, sampled cohorts, split/test sizes, sequence eligibility, feature sets, and model implementations. Their legacy decision inputs also included future-derived quantities such as time to the next event and next-step deltas. Consequently they must not be averaged, pooled, or presented as interchangeable evidence. The score difference from the unified estimate cannot be attributed to one factor alone; it reflects the combined change in cohort, target/sampling details, split, feature availability, implementation, and multi-seed reporting.

The canonical primary PowerWash estimate is now the ten-seed leakage-safe row. Legacy values may be retained only in an explicitly labeled protocol-sensitivity audit, not as coequal main results.

## Statistical Interpretation Rules

1. Report mean +/- sample SD across the same ten final seeds for every main method.
2. Use paired tests because all methods share seeds, training/validation/test players, and budgets.
3. Treat the paired seed x player bootstrap with Holm correction as the primary action-accuracy inference.
4. Treat uncorrected p-values as descriptive diagnostics only.
5. Do not infer causal governance effects or cross-CPSS generalization from these observational predictions.

## Runtime and Reproducibility

- Device: `{device}`; Python {platform.python_version()}; PyTorch {torch.__version__}; CUDA available={torch.cuda.is_available()}.
- Deterministic PyTorch algorithms enabled; TF32 disabled; fixed SQL total order inherited from the clean ablation builder.
- Bootstrap repetitions: {args.bootstrap_repetitions} per inferential comparison.
- End-to-end runtime: {elapsed_seconds / 60.0:.2f} minutes.
- Per-seed predictions and class probabilities are stored in `unified_protocol_predictions.parquet`.
"""


def build_source_notes(
    fingerprints: dict[str, str],
    perturbation_metadata: dict[str, Any],
) -> str:
    return f"""# Source and Figure Contract: Unified Protocol

## Core Conclusion

Under one leakage-safe, player-disjoint, capacity-matched protocol, IBD-OWM results must be interpreted through ten-seed uncertainty and paired effects; the four legacy accuracies near 0.8 are protocol-specific, non-comparable point estimates.

## Evidence Chain

- Panel A: five-stage clean ablation, mean +/- sample SD across ten matched seeds.
- Panel B: five prespecified paired mean-accuracy effects with 95% seed x player bootstrap intervals and Holm correction.
- Panel C: Full IBD-OWM sensitivity to fixed channel missingness, standardized numeric noise, and removal of observable history.
- Panel D: protocol audit separating four legacy single-run values from the canonical leakage-safe estimate.

## Figure Archetype and Export

- Archetype: quantitative grid.
- Backend: Python/matplotlib only.
- Final size: 7.2 x 5.5 inches; white background; editable SVG/PDF text.
- Exports: 600-dpi PNG, SVG, and PDF.
- Figure source data: `unified_protocol_figure_data.csv`.

## Statistics

- Error bars in Panels A and C: sample SD across ten matched random seeds.
- Error bars in Panel B: 95% paired two-level bootstrap confidence intervals that jointly resample training seeds and clustered test players.
- Multiplicity: Holm correction across five prespecified clean accuracy comparisons and, separately, across seven perturbations per configuration/metric.
- Raw seed-level tests: paired t interval/test, exact sign-flip test, and Wilcoxon signed-rank test.

## Perturbation Integrity

- {perturbation_metadata['missingness_definition']}
- {perturbation_metadata['noise_definition']}
- {perturbation_metadata['history_definition']}
- Missingness masks are nested by severity and shared by every model and seed.
- Training data, checkpoints, and targets are never perturbed.

## Review Risks and Scope

- Legacy high-score protocols included future-derived decision inputs; their points are shown only to explain prior table inconsistency.
- The unified score change cannot be assigned solely to leakage because cohort, split, sampling, and implementation also changed.
- Robustness perturbations are synthetic and operate in the train-fitted transformed input space.
- Ten seeds quantify initialization/training-order variability but do not exhaust dataset uncertainty.
- Results validate a PowerWash behavior-modeling scene and do not establish universal CPSS generalization or causal intervention effects.

## Traceability

- Dataset SHA-256: `{fingerprints['dataset_sha256']}`
- Observable input SHA-256: `{fingerprints['input_sha256']}`
- Auxiliary-target SHA-256: `{fingerprints['auxiliary_targets_sha256']}`
- Split SHA-256: `{fingerprints['split_sha256']}`
"""


def verify_prior_reproduction(clean_results: pd.DataFrame, smoke: bool) -> float | None:
    prior_path = RESULTS / "ibd_ablation_results.csv"
    if smoke or not prior_path.exists():
        return None
    prior = pd.read_csv(prior_path).set_index("configuration")
    current = clean_results.set_index("configuration")
    differences = []
    for configuration, _ in ibd.CONFIGURATIONS:
        for metric in ["accuracy_mean", "macro_f1_mean", "ensemble_accuracy", "ensemble_macro_f1"]:
            differences.append(abs(float(current.loc[configuration, metric]) - float(prior.loc[configuration, metric])))
    maximum = max(differences)
    if maximum > 1e-8:
        raise AssertionError(f"Clean-result reproduction drifted from the locked ablation: max delta={maximum}.")
    return maximum


def publish_outputs(staging: Path) -> None:
    for name in OUTPUT_NAMES:
        source = staging / name
        if not source.exists():
            raise FileNotFoundError(f"Expected staged output is missing: {source}")
    for name in OUTPUT_NAMES:
        os.replace(staging / name, RESULTS / name)
    staging.rmdir()


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    args = canonicalize_args(args)
    device = ibd.select_device(args.device)
    staging_name = ".unified_protocol_smoke" if args.smoke else ".unified_protocol_staging"
    staging = (RESULTS / staging_name).resolve()
    if staging.parent != RESULTS.resolve():
        raise AssertionError("Staging directory escaped the results directory.")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    prediction_writer = PredictionWriter(staging / "unified_protocol_predictions.parquet")
    try:
        print(f"[device] {device}")
        print("[data] rebuilding deterministic cohort and locked player split")
        frame = ibd.load_action_sample(
            args.database,
            args.sample_players,
            args.player_offset,
            args.action_per_class,
            args.max_gap_minutes,
        )
        split = ibd.make_split(frame, args.split_seed)
        bundle = ibd.build_multitask_bundle(frame, split)
        fingerprints = protocol_fingerprints(frame, split, bundle)
        validate_fingerprints(fingerprints, args.smoke)
        y = ibd.labels_to_indices(frame["action"])
        truth = y[split.test]
        players = frame.iloc[split.test]["pid"].to_numpy(dtype=object)
        conditions, perturbation_metadata = build_robustness_conditions(
            bundle, split, args.split_seed
        )
        parameter_count = ibd.count_multitask_parameters(
            bundle.input_matrix.shape[1], args.hidden_dim, args.dropout
        )
        seeds = [args.split_seed + 1009 * (index + 1) for index in range(args.evaluation_seeds)]
        print(
            f"[protocol] rows={len(frame)} players={frame['pid'].nunique()} "
            f"input={bundle.input_matrix.shape[1]} parameters={parameter_count} seeds={seeds}"
        )

        clean_seed_rows: list[dict[str, Any]] = []
        robustness_seed_rows: list[dict[str, Any]] = []
        clean_probabilities: dict[str, list[np.ndarray]] = {
            configuration: [] for configuration, _ in ibd.CONFIGURATIONS
        }
        robustness_probabilities: dict[str, dict[str, list[np.ndarray]]] = {
            configuration: {condition: [] for condition in CONDITION_ORDER}
            for configuration in ROBUST_CONFIGURATIONS
        }

        for configuration, active_modules in ibd.CONFIGURATIONS:
            print(f"[configuration] {configuration}")
            for seed in seeds:
                print(f"  [seed] {seed}")
                model, training = ibd.train_multitask_backbone(
                    bundle,
                    y,
                    split,
                    active_modules,
                    seed,
                    SELECTED_HYPERPARAMETERS,
                    args.epochs,
                    args.batch_size,
                    args.hidden_dim,
                    args.dropout,
                    device,
                )
                clean_tensor = torch.tensor(
                    conditions["clean"], dtype=torch.float32, device=device
                )
                clean_probability = ibd.predict_multitask_outputs(model, clean_tensor)["decision"]
                clean_metrics = ibd.evaluate_probability(
                    frame, split, y, clean_probability
                )
                clean_probabilities[configuration].append(clean_probability)
                clean_seed_rows.append(
                    {
                        "configuration": configuration,
                        "seed": seed,
                        **training,
                        **clean_metrics,
                    }
                )
                prediction_writer.append(
                    configuration,
                    seed,
                    "clean",
                    frame,
                    split,
                    truth,
                    clean_probability,
                )

                if configuration in ROBUST_CONFIGURATIONS:
                    robustness_probabilities[configuration]["clean"].append(clean_probability)
                    robustness_seed_rows.append(
                        {
                            "configuration": configuration,
                            "seed": seed,
                            "condition_order": 0,
                            "condition": "clean",
                            **basic_probability_metrics(truth, clean_probability),
                        }
                    )
                    for condition_order, condition in enumerate(CONDITION_ORDER[1:], start=1):
                        condition_tensor = torch.tensor(
                            conditions[condition], dtype=torch.float32, device=device
                        )
                        probability = ibd.predict_multitask_outputs(model, condition_tensor)[
                            "decision"
                        ]
                        robustness_probabilities[configuration][condition].append(probability)
                        robustness_seed_rows.append(
                            {
                                "configuration": configuration,
                                "seed": seed,
                                "condition_order": condition_order,
                                "condition": condition,
                                **basic_probability_metrics(truth, probability),
                            }
                        )
                        prediction_writer.append(
                            configuration,
                            seed,
                            condition,
                            frame,
                            split,
                            truth,
                            probability,
                        )
                        del condition_tensor
                del model, clean_tensor
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        prediction_writer.close()
        clean_seed_metrics = pd.DataFrame(clean_seed_rows)
        robustness_seed_metrics = pd.DataFrame(robustness_seed_rows)
        ensemble_probabilities = {
            configuration: np.mean(probabilities, axis=0)
            for configuration, probabilities in clean_probabilities.items()
        }
        clean_results = summarize_clean_results(
            clean_seed_metrics,
            ensemble_probabilities,
            frame,
            split,
            y,
            parameter_count,
            fingerprints,
            args,
        )
        significance = build_significance_table(
            clean_seed_metrics,
            clean_probabilities,
            ensemble_probabilities,
            truth,
            players,
            args.bootstrap_repetitions,
            args.split_seed,
        )
        robustness = build_robustness_summary(
            robustness_seed_metrics,
            robustness_probabilities,
            truth,
            players,
            args.bootstrap_repetitions,
            args.split_seed,
        )
        audit = build_protocol_audit(clean_results)
        figure_data = build_figure_data(clean_results, significance, robustness, audit)
        reproduction_delta = verify_prior_reproduction(clean_results, args.smoke)

        clean_results.to_csv(staging / "unified_protocol_results.csv", index=False)
        clean_seed_metrics.to_csv(staging / "unified_protocol_seed_metrics.csv", index=False)
        significance.to_csv(staging / "unified_protocol_significance.csv", index=False)
        robustness.to_csv(staging / "unified_protocol_robustness.csv", index=False)
        robustness_seed_metrics.to_csv(
            staging / "unified_protocol_robustness_seed_metrics.csv", index=False
        )
        audit.to_csv(staging / "unified_protocol_protocol_audit.csv", index=False)
        figure_data.to_csv(staging / "unified_protocol_figure_data.csv", index=False)
        plot_figure(
            clean_results,
            significance,
            robustness,
            audit,
            staging / "unified_protocol",
        )
        elapsed = time.perf_counter() - started
        report = build_report(
            clean_results,
            significance,
            robustness,
            audit,
            fingerprints,
            perturbation_metadata,
            frame,
            split,
            parameter_count,
            seeds,
            args,
            elapsed,
            device,
        )
        (staging / "unified_protocol_report.md").write_text(report, encoding="utf-8")
        (staging / "unified_protocol_SOURCE.md").write_text(
            build_source_notes(fingerprints, perturbation_metadata), encoding="utf-8"
        )
        metadata = {
            "canonical": not args.smoke,
            "fingerprints": fingerprints,
            "rows": len(frame),
            "players": int(frame["pid"].nunique()),
            "split_rows": {
                "train": len(split.train),
                "validation": len(split.validation),
                "test": len(split.test),
            },
            "split_players": {
                "train": int(frame.iloc[split.train]["pid"].nunique()),
                "validation": int(frame.iloc[split.validation]["pid"].nunique()),
                "test": int(frame.iloc[split.test]["pid"].nunique()),
            },
            "parameter_count": parameter_count,
            "selected_tuning_trial": SELECTED_TUNING_TRIAL,
            "selected_hyperparameters": SELECTED_HYPERPARAMETERS,
            "evaluation_seeds": seeds,
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "perturbations": perturbation_metadata,
            "prior_clean_reproduction_max_abs_delta": reproduction_delta,
            "runtime_seconds": elapsed,
            "device": str(device),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
        }
        (staging / "unified_protocol_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        if args.smoke:
            print(
                f"[smoke] completed rows={len(frame)} test={len(split.test)} "
                f"outputs={len(OUTPUT_NAMES)}"
            )
            shutil.rmtree(staging)
        else:
            publish_outputs(staging)
            print(f"[complete] unified protocol published in {elapsed / 60.0:.2f} minutes")
    except Exception:
        prediction_writer.close()
        if args.smoke and staging.exists():
            shutil.rmtree(staging)
        raise


if __name__ == "__main__":
    run(parse_args())
