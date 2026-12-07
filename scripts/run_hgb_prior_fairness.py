"""Audit how much A17 decision performance is attributable to the HGB prior.

The audit keeps the A17 backbone, split, optimization budget, and paired seeds
fixed. It disables or separates the two HGB injection sites and reuses the
already-published canonical ``both`` runs only after replaying their
checkpoints against the stored probabilities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib_cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
sys.path.insert(0, str(SCRIPTS))

import run_architecture_study as architecture  # noqa: E402
import run_ibd_ablation as ibd  # noqa: E402
import run_unified_protocol as unified  # noqa: E402


@dataclass(frozen=True)
class Condition:
    condition_id: str
    display_name: str
    model_family: str
    active_modules: frozenset[str]
    prior_mode: str
    canonical_configuration: str | None = None


CONDITIONS = (
    Condition("D_no_hgb", "D: no HGB", "D", frozenset({"D"}), "none"),
    Condition(
        "D_hgb_both",
        "D: HGB both",
        "D",
        frozenset({"D"}),
        "both",
        "D",
    ),
    Condition(
        "Full_no_hgb",
        "Full: no HGB",
        "Full",
        frozenset({"I", "B", "D", "OWM", "G"}),
        "none",
    ),
    Condition(
        "Full_hgb_fusion",
        "Full: HGB fusion",
        "Full",
        frozenset({"I", "B", "D", "OWM", "G"}),
        "fusion",
    ),
    Condition(
        "Full_hgb_late",
        "Full: HGB late",
        "Full",
        frozenset({"I", "B", "D", "OWM", "G"}),
        "late",
    ),
    Condition(
        "Full_hgb_both",
        "Full: HGB both",
        "Full",
        frozenset({"I", "B", "D", "OWM", "G"}),
        "both",
        "Full IBD-OWM",
    ),
)

COMPARISONS = (
    ("D_no_hgb", "D_hgb_both", "HGB effect in D"),
    ("Full_no_hgb", "Full_hgb_both", "Total HGB effect in Full"),
    ("D_no_hgb", "Full_no_hgb", "Full minus D without HGB"),
    ("D_hgb_both", "Full_hgb_both", "Full minus D with HGB"),
    ("Full_no_hgb", "Full_hgb_fusion", "Fusion-only HGB effect"),
    ("Full_no_hgb", "Full_hgb_late", "Late-only HGB effect"),
    ("Full_hgb_fusion", "Full_hgb_both", "Late increment after fusion"),
    ("Full_hgb_late", "Full_hgb_both", "Fusion increment after late"),
)

METRICS = (
    ("test_macro_f1", "Macro-F1", "higher"),
    ("test_accuracy", "Accuracy", "higher"),
    ("test_log_loss", "Log loss", "lower"),
)

OUTPUTS = (
    "hgb_prior_fairness_results.csv",
    "hgb_prior_fairness_seed_metrics.csv",
    "hgb_prior_fairness_predictions.parquet",
    "hgb_prior_fairness_significance.csv",
    "hgb_prior_fairness_metadata.json",
    "hgb_prior_fairness_report.md",
    "hgb_prior_fairness.pdf",
    "hgb_prior_fairness.png",
    "hgb_prior_fairness.svg",
)

CANONICAL_RESULTS = RESULTS / "strengthened_ablation_results.csv"
CANONICAL_SEED_METRICS = RESULTS / "strengthened_ablation_seed_metrics.csv"
CANONICAL_PREDICTIONS = RESULTS / "strengthened_ablation_predictions.parquet"
CANONICAL_METADATA = RESULTS / "strengthened_ablation_metadata.json"
CANONICAL_CHECKPOINTS = RESULTS / "strengthened_checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ibd.DATA)
    parser.add_argument("--sample-players", type=int, default=2000)
    parser.add_argument("--player-offset", type=int, default=2000)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--max-gap-minutes", type=int, default=720)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--max-sequence-length", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--evaluation-interval", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--evaluation-seeds", type=int, default=10)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def frozen_candidate() -> architecture.Candidate:
    lookup = {
        candidate.candidate_id: candidate
        for candidate in architecture.refinement_candidates()
    }
    candidate = lookup["A17"]
    if (
        not candidate.use_tree_prior
        or not candidate.use_semantic_feedback
        or candidate.tree_prior_mode != "both"
    ):
        raise AssertionError("The frozen A17 architecture contract changed.")
    return candidate


def split_fingerprint(data: dict[str, Any]) -> str:
    split = data["split"]
    return hashlib.sha256(
        split.train.tobytes() + split.validation.tobytes() + split.test.tobytes()
    ).hexdigest()


def clean_staging(staging: Path) -> None:
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)


def canonical_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    required = (
        CANONICAL_RESULTS,
        CANONICAL_SEED_METRICS,
        CANONICAL_PREDICTIONS,
        CANONICAL_METADATA,
        CANONICAL_CHECKPOINTS,
    )
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing canonical A17 artifact: {path}")
    seed_metrics = pd.read_csv(CANONICAL_SEED_METRICS)
    predictions = pd.read_parquet(CANONICAL_PREDICTIONS)
    metadata = json.loads(CANONICAL_METADATA.read_text(encoding="utf-8"))
    if not metadata.get("canonical", False) or metadata.get("candidate_id") != "A17":
        raise AssertionError("The strengthened artifacts are not canonical A17 outputs.")
    return seed_metrics, predictions, metadata


def validate_canonical_contract(
    data: dict[str, Any],
    candidate: architecture.Candidate,
    seeds: list[int],
    canonical_metrics: pd.DataFrame,
    canonical_predictions: pd.DataFrame,
    canonical_metadata: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    if canonical_metadata["split_sha256"] != split_fingerprint(data):
        raise AssertionError("Current data split differs from the canonical A17 split.")
    if canonical_metadata["sequence_sha256"] != data["sequence_index"].fingerprint:
        raise AssertionError("Current sequence construction differs from canonical A17.")
    if not args.smoke and canonical_metadata["epochs"] != args.epochs:
        raise AssertionError("Epoch budget differs from the canonical A17 budget.")
    if canonical_metadata["parameter_count"] != sum(
        parameter.numel()
        for parameter in architecture.TemporalIBDNetwork(
            data["bundle"].input_matrix.shape[1], len(ibd.LABELS), candidate
        ).parameters()
    ):
        raise AssertionError("A17 parameter count differs from canonical metadata.")
    expected = set(seeds)
    for configuration in ("D", "Full IBD-OWM"):
        observed = set(
            canonical_metrics.loc[
                canonical_metrics["configuration"].eq(configuration), "seed"
            ].astype(int)
        )
        if not expected.issubset(observed):
            raise AssertionError(
                f"Canonical {configuration} seeds are incomplete: {expected - observed}"
            )
        predicted = set(
            canonical_predictions.loc[
                canonical_predictions["configuration"].eq(configuration), "seed"
            ].astype(int)
        )
        if not expected.issubset(predicted):
            raise AssertionError(
                f"Canonical {configuration} predictions are incomplete: "
                f"{expected - predicted}"
            )


def canonical_checkpoint_path(configuration: str, seed: int) -> Path:
    prefix = "D" if configuration == "D" else "Full"
    return CANONICAL_CHECKPOINTS / f"{prefix}_{seed}.pt"


def replay_canonical_predictions(
    data: dict[str, Any],
    canonical_predictions: pd.DataFrame,
    seeds: list[int],
) -> float:
    """Ensure current code exactly preserves the reused canonical ``both`` path."""

    test = np.asarray(data["split"].test, dtype=np.int64)
    probability_columns = [f"probability_{label}" for label in ibd.LABELS]
    maximum_error = 0.0
    for configuration in ("D", "Full IBD-OWM"):
        for seed in seeds:
            # Canonical training disables TF32 and enables deterministic kernels.
            # Restore that numerical contract before replaying a saved checkpoint.
            architecture.seed_everything(seed)
            path = canonical_checkpoint_path(configuration, seed)
            if not path.exists():
                raise FileNotFoundError(path)
            model, candidate, payload = architecture.load_strengthened_checkpoint(
                path, data["bundle"].input_matrix.shape[1], data["device"]
            )
            if candidate.tree_prior_mode != "both":
                raise AssertionError("A reused checkpoint does not implement both priors.")
            if int(payload["seed"]) != seed or payload["configuration"] != configuration:
                raise AssertionError("Canonical checkpoint metadata mismatch.")
            actual = architecture.predict_decision(model, test, candidate, data)
            expected = canonical_predictions[
                canonical_predictions["configuration"].eq(configuration)
                & canonical_predictions["seed"].eq(seed)
            ].sort_values("row_index", kind="mergesort")
            if not np.array_equal(expected["row_index"].to_numpy(), test):
                raise AssertionError("Canonical prediction rows do not match current test rows.")
            error = float(
                np.max(
                    np.abs(
                        actual.astype(np.float64)
                        - expected[probability_columns].to_numpy(dtype=np.float64)
                    )
                )
            )
            maximum_error = max(maximum_error, error)
            del model
            if data["device"].type == "cuda":
                torch.cuda.empty_cache()
    if maximum_error > 2e-6:
        raise AssertionError(
            f"Canonical checkpoint replay error is too large: {maximum_error:.3e}"
        )
    return maximum_error


def reused_condition_frames(
    condition: Condition,
    seeds: list[int],
    canonical_metrics: pd.DataFrame,
    canonical_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if condition.canonical_configuration is None:
        raise ValueError("Condition is not backed by a canonical run.")
    metrics = canonical_metrics[
        canonical_metrics["configuration"].eq(condition.canonical_configuration)
        & canonical_metrics["seed"].isin(seeds)
    ].copy()
    metrics["canonical_configuration"] = metrics["configuration"]
    metrics["condition_id"] = condition.condition_id
    metrics["configuration"] = condition.display_name
    metrics["model_family"] = condition.model_family
    metrics["prior_mode"] = condition.prior_mode
    metrics["source"] = "canonical checkpoint replay"
    predictions = canonical_predictions[
        canonical_predictions["configuration"].eq(
            condition.canonical_configuration
        )
        & canonical_predictions["seed"].isin(seeds)
    ].copy()
    predictions["condition_id"] = condition.condition_id
    predictions["configuration"] = condition.display_name
    predictions["model_family"] = condition.model_family
    predictions["prior_mode"] = condition.prior_mode
    predictions["source"] = "canonical checkpoint replay"
    return metrics, predictions


def train_condition(
    condition: Condition,
    candidate: architecture.Candidate,
    data: dict[str, Any],
    seed: int,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], pd.DataFrame]:
    configured = replace(candidate, tree_prior_mode=condition.prior_mode)
    model, validation = architecture.train_one(
        data,
        configured,
        set(condition.active_modules),
        seed,
        args.epochs,
        args.evaluation_interval,
        args.patience,
    )
    test = np.asarray(data["split"].test, dtype=np.int64)
    test_metrics = architecture.evaluate(model, test, configured, data)
    probability = architecture.predict_decision(model, test, configured, data)
    row = {
        "configuration": condition.display_name,
        "condition_id": condition.condition_id,
        "model_family": condition.model_family,
        "prior_mode": condition.prior_mode,
        "canonical_configuration": "",
        "source": "new matched training",
        "seed": seed,
        "active_modules": "+".join(sorted(condition.active_modules)),
        "parameter_count": int(validation["parameter_count"]),
        "best_epoch": validation["best_epoch"],
        "epochs_run": validation["epochs_run"],
        "training_seconds": validation["training_seconds"],
        **{
            f"validation_{key}": value
            for key, value in validation.items()
            if key
            not in {
                "parameter_count",
                "best_epoch",
                "epochs_run",
                "training_seconds",
            }
        },
        **{f"test_{key}": value for key, value in test_metrics.items()},
    }
    test_frame = data["frame"].iloc[test]
    prediction = pd.DataFrame(
        {
            "configuration": condition.display_name,
            "condition_id": condition.condition_id,
            "model_family": condition.model_family,
            "prior_mode": condition.prior_mode,
            "source": "new matched training",
            "seed": seed,
            "row_index": test,
            "pid": test_frame["pid"].astype(str).to_numpy(),
            "truth": data["y"][test],
        }
    )
    for class_index, label in enumerate(ibd.LABELS):
        prediction[f"probability_{label}"] = probability[:, class_index]
    del model
    if data["device"].type == "cuda":
        torch.cuda.empty_cache()
    return row, prediction


def summarize(seed_metrics: pd.DataFrame, hgb_metrics: dict[str, float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for order, condition in enumerate(CONDITIONS, start=1):
        selected = seed_metrics[seed_metrics["condition_id"].eq(condition.condition_id)]
        if selected.empty:
            raise AssertionError(f"Missing condition: {condition.condition_id}")
        row: dict[str, Any] = {
            "order": order,
            "condition_id": condition.condition_id,
            "configuration": condition.display_name,
            "model_family": condition.model_family,
            "prior_mode": condition.prior_mode,
            "active_modules": "+".join(sorted(condition.active_modules)),
            "instantiated_parameters": int(selected["parameter_count"].iloc[0]),
            "evaluation_seeds": len(selected),
            "best_epoch_mean": float(selected["best_epoch"].mean()),
            "training_seconds_mean": float(selected["training_seconds"].mean()),
        }
        for metric, _, _ in METRICS:
            row[f"{metric}_mean"] = float(selected[metric].mean())
            row[f"{metric}_std"] = float(selected[metric].std(ddof=1))
        rows.append(row)
    rows.append(
        {
            "order": len(CONDITIONS) + 1,
            "condition_id": "HGB",
            "configuration": "HGB standalone",
            "model_family": "HGB",
            "prior_mode": "standalone",
            "active_modules": "tree baseline",
            "instantiated_parameters": np.nan,
            "evaluation_seeds": 1,
            "best_epoch_mean": np.nan,
            "training_seconds_mean": np.nan,
            "test_macro_f1_mean": hgb_metrics["macro_f1"],
            "test_macro_f1_std": 0.0,
            "test_accuracy_mean": hgb_metrics["accuracy"],
            "test_accuracy_std": 0.0,
            "test_log_loss_mean": hgb_metrics["log_loss"],
            "test_log_loss_std": 0.0,
        }
    )
    return pd.DataFrame(rows)


def condition_probabilities(
    predictions: pd.DataFrame, condition_id: str, seeds: list[int]
) -> tuple[pd.DataFrame, list[np.ndarray]]:
    probability_columns = [f"probability_{label}" for label in ibd.LABELS]
    reference: pd.DataFrame | None = None
    probabilities: list[np.ndarray] = []
    for seed in seeds:
        selected = predictions[
            predictions["condition_id"].eq(condition_id)
            & predictions["seed"].eq(seed)
        ].sort_values("row_index", kind="mergesort")
        if selected.empty:
            raise AssertionError(f"Missing predictions for {condition_id}, seed {seed}.")
        if reference is None:
            reference = selected
        elif not np.array_equal(
            reference["row_index"].to_numpy(), selected["row_index"].to_numpy()
        ):
            raise AssertionError("Prediction rows differ across paired seeds.")
        probabilities.append(selected[probability_columns].to_numpy(dtype=float))
    if reference is None:
        raise RuntimeError("No predictions were selected.")
    return reference, probabilities


def paired_seed_player_log_loss_bootstrap(
    truth: np.ndarray,
    previous_probabilities: list[np.ndarray],
    current_probabilities: list[np.ndarray],
    players: np.ndarray,
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    """Joint seed/player bootstrap for a lower-is-better probabilistic endpoint."""

    previous = np.stack(previous_probabilities).astype(np.float64)
    current = np.stack(current_probabilities).astype(np.float64)
    if previous.shape != current.shape:
        raise AssertionError("Log-loss prediction arrays are not paired.")
    row_index = np.arange(len(truth))
    previous_loss = -np.log(np.clip(previous[:, row_index, truth], 1e-12, 1.0))
    current_loss = -np.log(np.clip(current[:, row_index, truth], 1e-12, 1.0))
    unique_players, player_index = np.unique(players, return_inverse=True)
    player_count = len(unique_players)
    counts = np.bincount(player_index, minlength=player_count).astype(np.float64)
    previous_sums = np.stack(
        [
            np.bincount(player_index, weights=loss, minlength=player_count)
            for loss in previous_loss
        ]
    )
    current_sums = np.stack(
        [
            np.bincount(player_index, weights=loss, minlength=player_count)
            for loss in current_loss
        ]
    )
    rng = np.random.default_rng(seed)
    player_draws = rng.integers(0, player_count, size=(repetitions, player_count))
    multiplicity = np.zeros((repetitions, player_count), dtype=np.float32)
    np.add.at(
        multiplicity,
        (np.repeat(np.arange(repetitions), player_count), player_draws.ravel()),
        1.0,
    )
    denominator = multiplicity @ counts
    previous_scores = (multiplicity @ previous_sums.T) / denominator[:, None]
    current_scores = (multiplicity @ current_sums.T) / denominator[:, None]
    seed_count = previous.shape[0]
    seed_draws = rng.integers(0, seed_count, size=(repetitions, seed_count))
    repetition_index = np.arange(repetitions)[:, None]
    differences = (
        previous_scores[repetition_index, seed_draws]
        - current_scores[repetition_index, seed_draws]
    ).mean(axis=1)
    observed = float(np.mean(previous_loss.mean(axis=1) - current_loss.mean(axis=1)))
    lower, upper = np.quantile(differences, [0.025, 0.975])
    tail_count = min(int(np.sum(differences <= 0)), int(np.sum(differences >= 0)))
    return {
        "hierarchical_delta": observed,
        "hierarchical_ci_low": float(lower),
        "hierarchical_ci_high": float(upper),
        "hierarchical_p_value": min(
            1.0, 2.0 * (tail_count + 1) / (repetitions + 1)
        ),
    }


def build_significance(
    seed_metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    seeds: list[int],
    repetitions: int,
    base_seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cache = {
        condition.condition_id: condition_probabilities(
            predictions, condition.condition_id, seeds
        )
        for condition in CONDITIONS
    }
    for comparison_index, (previous, current, contrast) in enumerate(COMPARISONS):
        previous_metrics = seed_metrics[
            seed_metrics["condition_id"].eq(previous)
        ].set_index("seed")
        current_metrics = seed_metrics[
            seed_metrics["condition_id"].eq(current)
        ].set_index("seed")
        shared = previous_metrics.index.intersection(current_metrics.index).sort_values()
        if list(shared.astype(int)) != seeds:
            raise AssertionError(f"Unpaired seeds for contrast: {contrast}")
        previous_reference, previous_probability = cache[previous]
        current_reference, current_probability = cache[current]
        if not np.array_equal(
            previous_reference["row_index"].to_numpy(),
            current_reference["row_index"].to_numpy(),
        ):
            raise AssertionError(f"Unpaired test rows for contrast: {contrast}")
        truth = previous_reference["truth"].to_numpy(dtype=np.int64)
        players = previous_reference["pid"].astype(str).to_numpy()
        for metric_index, (metric, endpoint, direction) in enumerate(METRICS):
            previous_values = previous_metrics.loc[shared, metric].to_numpy(dtype=float)
            current_values = current_metrics.loc[shared, metric].to_numpy(dtype=float)
            differences = (
                current_values - previous_values
                if direction == "higher"
                else previous_values - current_values
            )
            seed_statistics = unified.paired_seed_statistics(differences)
            bootstrap_seed = base_seed + comparison_index * 100 + metric_index
            if endpoint == "Log loss":
                hierarchical = paired_seed_player_log_loss_bootstrap(
                    truth,
                    previous_probability,
                    current_probability,
                    players,
                    repetitions,
                    bootstrap_seed,
                )
            else:
                hierarchical = unified.paired_seed_player_bootstrap(
                    truth,
                    previous_probability,
                    current_probability,
                    players,
                    "macro_f1" if endpoint == "Macro-F1" else "accuracy",
                    repetitions,
                    bootstrap_seed,
                )
            rows.append(
                {
                    "contrast_order": comparison_index + 1,
                    "contrast": contrast,
                    "previous": previous,
                    "current": current,
                    "metric": metric,
                    "endpoint": endpoint,
                    "direction": direction,
                    "paired_seeds": len(shared),
                    "test_players": len(np.unique(players)),
                    **seed_statistics,
                    **hierarchical,
                }
            )
    result = pd.DataFrame(rows)
    result["holm_seed_sign_flip_p"] = np.nan
    result["holm_hierarchical_p"] = np.nan
    for endpoint in result["endpoint"].unique():
        selected = result["endpoint"].eq(endpoint)
        result.loc[selected, "holm_seed_sign_flip_p"] = unified.holm_adjust(
            result.loc[selected, "seed_sign_flip_p_value"]
        ).to_numpy()
        result.loc[selected, "holm_hierarchical_p"] = unified.holm_adjust(
            result.loc[selected, "hierarchical_p_value"]
        ).to_numpy()
    return result


def append_hgb_predictions(
    predictions: pd.DataFrame, data: dict[str, Any], split_seed: int
) -> pd.DataFrame:
    test = np.asarray(data["split"].test, dtype=np.int64)
    logits = data["tensors"]["tree_logits"][test].detach().cpu().numpy()
    probability = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    test_frame = data["frame"].iloc[test]
    hgb = pd.DataFrame(
        {
            "configuration": "HGB standalone",
            "condition_id": "HGB",
            "model_family": "HGB",
            "prior_mode": "standalone",
            "source": "train-only final HGB",
            "seed": split_seed,
            "row_index": test,
            "pid": test_frame["pid"].astype(str).to_numpy(),
            "truth": data["y"][test],
        }
    )
    for class_index, label in enumerate(ibd.LABELS):
        hgb[f"probability_{label}"] = probability[:, class_index]
    return pd.concat([predictions, hgb], ignore_index=True)


def plot_results(
    results: pd.DataFrame, significance: pd.DataFrame, output: Path
) -> None:
    """Quantitative-grid figure: absolute performance plus paired attribution."""

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    neural = results[results["condition_id"].ne("HGB")].copy()
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)
    positions = np.arange(len(neural))
    family_colors = {
        "D": "#7A7A7A",
        "Full": "#3F7F78",
    }
    colors = [family_colors[family] for family in neural["model_family"]]
    axes[0].errorbar(
        positions,
        neural["test_macro_f1_mean"],
        yerr=neural["test_macro_f1_std"],
        fmt="none",
        ecolor="#626F6D",
        elinewidth=1.0,
        capsize=2.5,
        zorder=1,
    )
    axes[0].scatter(
        positions,
        neural["test_macro_f1_mean"],
        c=colors,
        s=30,
        edgecolor="white",
        linewidth=0.6,
        zorder=2,
    )
    hgb = float(
        results.loc[results["condition_id"].eq("HGB"), "test_macro_f1_mean"].iloc[0]
    )
    axes[0].axhline(hgb, color="#B85C5C", linestyle="--", linewidth=1.0, label="HGB")
    axes[0].set_xticks(
        positions,
        [
            "D\nnone",
            "D\nboth",
            "Full\nnone",
            "Full\nfusion",
            "Full\nlate",
            "Full\nboth",
        ],
    )
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_ylabel("Test Macro-F1 (mean +/- SD)")
    axes[0].set_title("A  Absolute action prediction", loc="left", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=7)

    key_contrasts = [
        "HGB effect in D",
        "Total HGB effect in Full",
        "Full minus D without HGB",
        "Full minus D with HGB",
        "Fusion-only HGB effect",
        "Late-only HGB effect",
    ]
    effects = significance[
        significance["endpoint"].eq("Macro-F1")
        & significance["contrast"].isin(key_contrasts)
    ].copy()
    effects["contrast"] = pd.Categorical(
        effects["contrast"], categories=key_contrasts, ordered=True
    )
    effects = effects.sort_values("contrast")
    labels = [
        "HGB in D",
        "HGB in Full",
        "Full - D, no HGB",
        "Full - D, both",
        "Fusion only",
        "Late only",
    ]
    y = np.arange(len(effects))
    delta = effects["hierarchical_delta"].to_numpy(dtype=float)
    lower = delta - effects["hierarchical_ci_low"].to_numpy(dtype=float)
    upper = effects["hierarchical_ci_high"].to_numpy(dtype=float) - delta
    point_colors = np.where(delta >= 0, "#347A57", "#B85C5C")
    axes[1].errorbar(
        delta,
        y,
        xerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor="#6E7774",
        elinewidth=1.0,
        capsize=2.5,
        zorder=1,
    )
    axes[1].scatter(
        delta,
        y,
        c=point_colors,
        s=28,
        edgecolor="white",
        linewidth=0.6,
        zorder=2,
    )
    axes[1].axvline(0.0, color="#777777", linewidth=0.8)
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Paired Macro-F1 improvement (95% CI)")
    axes[1].set_title("B  HGB attribution", loc="left", fontweight="bold")
    for axis in axes:
        axis.tick_params(labelsize=7)
        axis.grid(axis="y", color="#ECECEC", linewidth=0.5, zorder=0)
    for suffix in ("pdf", "svg", "png"):
        target = output.with_suffix(f".{suffix}")
        if suffix == "png":
            figure.savefig(target, dpi=600, bbox_inches="tight", facecolor="white")
        else:
            figure.savefig(target, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def contrast_sentence(significance: pd.DataFrame, contrast: str) -> str:
    row = significance[
        significance["contrast"].eq(contrast)
        & significance["endpoint"].eq("Macro-F1")
    ].iloc[0]
    excludes_zero = row["hierarchical_ci_low"] > 0 or row["hierarchical_ci_high"] < 0
    qualifier = "excluded zero" if excludes_zero else "included zero"
    return (
        f"{contrast}: paired delta {row['hierarchical_delta']:+.4f}, "
        f"95% player/seed bootstrap CI [{row['hierarchical_ci_low']:+.4f}, "
        f"{row['hierarchical_ci_high']:+.4f}] ({qualifier})."
    )


def write_report(
    results: pd.DataFrame,
    significance: pd.DataFrame,
    metadata: dict[str, Any],
    output: Path,
) -> None:
    result_columns = [
        "configuration",
        "prior_mode",
        "instantiated_parameters",
        "evaluation_seeds",
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "test_log_loss_mean",
        "test_log_loss_std",
    ]
    significance_columns = [
        "contrast",
        "endpoint",
        "seed_delta_mean",
        "seed_delta_ci_low",
        "seed_delta_ci_high",
        "seed_sign_flip_p_value",
        "holm_seed_sign_flip_p",
        "hierarchical_delta",
        "hierarchical_ci_low",
        "hierarchical_ci_high",
        "hierarchical_p_value",
        "holm_hierarchical_p",
    ]
    lines = [
        "# HGB Prior Fairness and Attribution Audit",
        "",
        "## Estimand",
        "",
        "This experiment separates A17's explicit Goal-Belief-Decision decomposition "
        "from information supplied by the HGB prior. Positive directed deltas mean "
        "improvement for every endpoint, including lower log loss.",
        "",
        "## Matched Protocol",
        "",
        f"- Rows / players: {metadata['rows']} / {metadata['players']}.",
        f"- Train / validation / test rows: {metadata['split_rows']}.",
        f"- Split SHA-256: {metadata['split_sha256']}.",
        f"- A17 instantiated parameters: {metadata['parameter_count']} in every neural condition.",
        f"- Seeds: {metadata['seeds']}; epoch cap: {metadata['epochs']}.",
        "- The no-HGB controls disable both shared-representation fusion and direct "
        "addition to Decision logits while retaining the same instantiated topology.",
        "- Fusion and late modes isolate the two HGB injection sites; both is canonical A17.",
        "- HGB training-row priors are out-of-fold. Validation and test priors come from "
        "one HGB fit on training players only.",
        "- Canonical both-mode runs were reused only after checkpoint replay; maximum "
        f"probability error was {metadata['canonical_replay_max_abs_error']:.3e}.",
        "- All comparisons pair the same optimization seeds and test rows. Confidence "
        "intervals jointly resample seeds and test players; Holm correction is applied "
        "within each endpoint family.",
        "",
        "## Decision Results",
        "",
        results[result_columns].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Paired Attribution Tests",
        "",
        significance[significance_columns].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Primary Reading",
        "",
        f"- {contrast_sentence(significance, 'HGB effect in D')}",
        f"- {contrast_sentence(significance, 'Total HGB effect in Full')}",
        f"- {contrast_sentence(significance, 'Full minus D without HGB')}",
        f"- {contrast_sentence(significance, 'Full minus D with HGB')}",
        "",
        "These are predictive attribution estimates under one fixed split and training "
        "protocol. They are not causal intervention effects and do not establish a "
        "psychological Goal construct.",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def publish(staging: Path) -> None:
    for name in OUTPUTS:
        source = staging / name
        if not source.exists() or source.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty staged output: {source}")
    for name in OUTPUTS:
        destination = RESULTS / name
        if destination.exists():
            destination.unlink()
        shutil.move(str(staging / name), str(destination))
    staging.rmdir()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.epochs = min(args.epochs, 4)
        args.evaluation_seeds = 1
        args.bootstrap_repetitions = min(args.bootstrap_repetitions, 200)
    staging = RESULTS / ".hgb_prior_fairness_staging"
    clean_staging(staging)
    started = time.perf_counter()
    data = architecture.load_data(args)
    candidate = frozen_candidate()
    seeds = [
        args.split_seed + 1009 * (index + 1)
        for index in range(args.evaluation_seeds)
    ]
    canonical_metrics, canonical_predictions, canonical_metadata = canonical_inputs()
    validate_canonical_contract(
        data,
        candidate,
        seeds,
        canonical_metrics,
        canonical_predictions,
        canonical_metadata,
        args,
    )
    replay_error = replay_canonical_predictions(data, canonical_predictions, seeds)
    seed_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    for condition in CONDITIONS:
        if condition.canonical_configuration is not None:
            metrics, predictions = reused_condition_frames(
                condition,
                seeds,
                canonical_metrics,
                canonical_predictions,
            )
            seed_frames.append(metrics)
            prediction_frames.append(predictions)
            print(f"[reuse] condition={condition.condition_id}", flush=True)
            continue
        rows: list[dict[str, Any]] = []
        predictions: list[pd.DataFrame] = []
        for seed in seeds:
            print(
                f"[train] condition={condition.condition_id} seed={seed}",
                flush=True,
            )
            row, prediction = train_condition(
                condition, candidate, data, seed, args
            )
            rows.append(row)
            predictions.append(prediction)
        seed_frames.append(pd.DataFrame(rows))
        prediction_frames.append(pd.concat(predictions, ignore_index=True))
    seed_metrics = pd.concat(seed_frames, ignore_index=True, sort=False)
    predictions = pd.concat(prediction_frames, ignore_index=True, sort=False)
    test = np.asarray(data["split"].test, dtype=np.int64)
    truth = data["y"][test]
    tree_logits = data["tensors"]["tree_logits"][test].detach().cpu().numpy()
    tree_probability = np.exp(tree_logits - tree_logits.max(axis=1, keepdims=True))
    tree_probability /= tree_probability.sum(axis=1, keepdims=True)
    hgb_metrics = architecture.decision_metrics(truth, tree_probability)
    results = summarize(seed_metrics, hgb_metrics)
    significance = build_significance(
        seed_metrics,
        predictions,
        seeds,
        args.bootstrap_repetitions,
        args.split_seed + 120000,
    )
    predictions = append_hgb_predictions(predictions, data, args.split_seed)
    parameter_count = int(seed_metrics["parameter_count"].iloc[0])
    if seed_metrics["parameter_count"].nunique() != 1:
        raise AssertionError("Neural parameter counts are not identical.")
    expected_runs = len(CONDITIONS) * len(seeds)
    if len(seed_metrics) != expected_runs:
        raise AssertionError(
            f"Expected {expected_runs} neural runs, observed {len(seed_metrics)}."
        )
    if seed_metrics.duplicated(["condition_id", "seed"]).any():
        raise AssertionError("Duplicate seed-metric rows.")
    if predictions.duplicated(["condition_id", "seed", "row_index"]).any():
        raise AssertionError("Duplicate prediction rows.")
    expected_prediction_rows = expected_runs * len(test) + len(test)
    if len(predictions) != expected_prediction_rows:
        raise AssertionError(
            f"Expected {expected_prediction_rows} predictions, observed {len(predictions)}."
        )
    metadata = {
        "canonical": not args.smoke,
        "experiment": "HGB prior fairness and attribution",
        "candidate_id": candidate.candidate_id,
        "candidate": asdict(candidate),
        "conditions": [
            {
                **asdict(condition),
                "active_modules": sorted(condition.active_modules),
            }
            for condition in CONDITIONS
        ],
        "rows": len(data["frame"]),
        "players": int(data["frame"]["pid"].nunique()),
        "split_rows": {
            "train": len(data["split"].train),
            "validation": len(data["split"].validation),
            "test": len(data["split"].test),
        },
        "split_sha256": split_fingerprint(data),
        "sequence_sha256": data["sequence_index"].fingerprint,
        "parameter_count": parameter_count,
        "epochs": args.epochs,
        "evaluation_interval": args.evaluation_interval,
        "patience": args.patience,
        "seeds": seeds,
        "evaluation_seeds": len(seeds),
        "new_training_runs": sum(
            condition.canonical_configuration is None for condition in CONDITIONS
        )
        * len(seeds),
        "reused_canonical_runs": sum(
            condition.canonical_configuration is not None for condition in CONDITIONS
        )
        * len(seeds),
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "test_players": int(data["frame"].iloc[test]["pid"].nunique()),
        "hgb_training_contract": (
            "OOF on training rows; final fit on training players only for validation/test"
        ),
        "no_hgb_contract": (
            "tree fusion and late-logit injection disabled; identical instantiated topology"
        ),
        "canonical_replay_max_abs_error": replay_error,
        "canonical_metadata_sha256": hashlib.sha256(
            CANONICAL_METADATA.read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "architecture_script_sha256": hashlib.sha256(
            (SCRIPTS / "run_architecture_study.py").read_bytes()
        ).hexdigest(),
        "device": str(data["device"]),
        "cuda_device": (
            torch.cuda.get_device_name(data["device"])
            if data["device"].type == "cuda"
            else None
        ),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "runtime_seconds": time.perf_counter() - started,
    }
    results.to_csv(staging / "hgb_prior_fairness_results.csv", index=False)
    seed_metrics.to_csv(
        staging / "hgb_prior_fairness_seed_metrics.csv", index=False
    )
    predictions.to_parquet(
        staging / "hgb_prior_fairness_predictions.parquet",
        index=False,
        compression="zstd",
    )
    significance.to_csv(
        staging / "hgb_prior_fairness_significance.csv", index=False
    )
    (staging / "hgb_prior_fairness_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    write_report(
        results,
        significance,
        metadata,
        staging / "hgb_prior_fairness_report.md",
    )
    plot_results(results, significance, staging / "hgb_prior_fairness")
    publish(staging)
    print(f"[done] runtime_seconds={metadata['runtime_seconds']:.2f}", flush=True)


if __name__ == "__main__":
    main()
