"""Run the canonical strengthened A17 IBD-OWM experiment suite.

The first phase produces the five-stage PowerWash ablation using one frozen
temporal backbone, one player split, one OOF tree prior, and paired seeds.
Outputs are published only after every run and integrity check succeeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict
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

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
sys.path.insert(0, str(SCRIPTS))

import run_architecture_study as architecture  # noqa: E402
import run_ibd_ablation as ibd  # noqa: E402
import run_unified_protocol as unified  # noqa: E402


CONFIGURATIONS = (
    ("D", {"D"}),
    ("B+D", {"D", "B"}),
    ("I+B+D", {"D", "B", "I"}),
    ("I+B+D+OWM", {"D", "B", "I", "OWM"}),
    ("Full IBD-OWM", {"D", "B", "I", "OWM", "G"}),
)
OUTPUTS = (
    "strengthened_ablation_results.csv",
    "strengthened_ablation_seed_metrics.csv",
    "strengthened_ablation_significance.csv",
    "strengthened_ablation_predictions.parquet",
    "strengthened_ablation_metadata.json",
    "strengthened_ablation_report.md",
    "strengthened_ablation.png",
    "strengthened_ablation.svg",
    "strengthened_ablation.pdf",
)
CHECKPOINTS = RESULTS / "strengthened_checkpoints"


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
    parser.add_argument("--statistics-only", action="store_true")
    return parser.parse_args()


def frozen_candidate() -> architecture.Candidate:
    candidates = {
        candidate.candidate_id: candidate
        for candidate in architecture.refinement_candidates()
    }
    candidate = candidates["A17"]
    if not candidate.use_tree_prior or not candidate.use_semantic_feedback:
        raise AssertionError("A17 architecture contract changed.")
    return candidate


def clean_staging(staging: Path) -> None:
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)


def exact_sign_flip_p_value(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=float)
    if len(differences) == 0 or np.allclose(differences, 0.0):
        return 1.0
    observed = abs(float(np.mean(differences)))
    null = np.empty(1 << len(differences), dtype=float)
    for mask in range(len(null)):
        signs = np.array(
            [1.0 if mask & (1 << index) else -1.0 for index in range(len(differences))]
        )
        null[mask] = abs(float(np.mean(differences * signs)))
    return float(np.mean(null >= observed - 1e-12))


def seed_interval(
    differences: np.ndarray, repetitions: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(
        differences, size=(repetitions, len(differences)), replace=True
    ).mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return float(lower), float(upper)


def build_significance(
    seed_metrics: pd.DataFrame, repetitions: int, seed: int
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    comparisons = [
        ("D", "B+D", "test_belief_rmse", "lower", "Belief RMSE"),
        ("B+D", "I+B+D", "test_intention_macro_f1", "higher", "Goal Macro-F1"),
        ("I+B+D", "I+B+D+OWM", "test_owm_rmse", "lower", "OWM RMSE"),
        (
            "I+B+D+OWM",
            "Full IBD-OWM",
            "test_governance_rmse",
            "lower",
            "Governance RMSE",
        ),
        ("D", "Full IBD-OWM", "test_macro_f1", "higher", "Decision Macro-F1"),
        ("D", "Full IBD-OWM", "test_accuracy", "higher", "Decision Accuracy"),
    ]
    for order, (previous, current, metric, direction, endpoint) in enumerate(comparisons):
        previous_rows = seed_metrics[seed_metrics["configuration"] == previous].set_index(
            "seed"
        )
        current_rows = seed_metrics[seed_metrics["configuration"] == current].set_index(
            "seed"
        )
        shared = previous_rows.index.intersection(current_rows.index)
        if direction == "higher":
            differences = (
                current_rows.loc[shared, metric].to_numpy(dtype=float)
                - previous_rows.loc[shared, metric].to_numpy(dtype=float)
            )
        else:
            differences = (
                previous_rows.loc[shared, metric].to_numpy(dtype=float)
                - current_rows.loc[shared, metric].to_numpy(dtype=float)
            )
        lower, upper = seed_interval(differences, repetitions, seed + order)
        rows.append(
            {
                "previous": previous,
                "current": current,
                "endpoint": endpoint,
                "metric": metric,
                "direction": direction,
                "paired_seeds": len(shared),
                "directed_difference": float(np.mean(differences)),
                "difference_std": float(np.std(differences, ddof=1)),
                "ci95_low": lower,
                "ci95_high": upper,
                "exact_sign_flip_p": exact_sign_flip_p_value(differences),
            }
        )
    return pd.DataFrame(rows)


def add_hierarchical_action_inference(
    significance: pd.DataFrame,
    predictions: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    output = significance.copy()
    probability_columns = [f"probability_{label}" for label in ibd.LABELS]
    seeds = sorted(predictions["seed"].astype(int).unique())
    d_probabilities: list[np.ndarray] = []
    full_probabilities: list[np.ndarray] = []
    reference: pd.DataFrame | None = None
    for run_seed in seeds:
        d = predictions[
            predictions["configuration"].eq("D")
            & predictions["seed"].eq(run_seed)
        ].sort_values("row_index", kind="mergesort")
        full = predictions[
            predictions["configuration"].eq("Full IBD-OWM")
            & predictions["seed"].eq(run_seed)
        ].sort_values("row_index", kind="mergesort")
        if not np.array_equal(d["row_index"].to_numpy(), full["row_index"].to_numpy()):
            raise AssertionError("Full/D hierarchical rows are not paired.")
        if reference is None:
            reference = d
        elif not np.array_equal(
            reference["row_index"].to_numpy(), d["row_index"].to_numpy()
        ):
            raise AssertionError("Hierarchical rows differ across seeds.")
        d_probabilities.append(d[probability_columns].to_numpy(dtype=float))
        full_probabilities.append(full[probability_columns].to_numpy(dtype=float))
    if reference is None:
        raise RuntimeError("No strengthened predictions are available.")
    truth = reference["truth"].to_numpy(dtype=np.int64)
    players = reference["pid"].astype(str).to_numpy()
    output["hierarchical_delta"] = np.nan
    output["hierarchical_ci_low"] = np.nan
    output["hierarchical_ci_high"] = np.nan
    output["hierarchical_p_value"] = np.nan
    for offset, (metric_name, endpoint) in enumerate(
        [("macro_f1", "Decision Macro-F1"), ("accuracy", "Decision Accuracy")]
    ):
        statistics = unified.paired_seed_player_bootstrap(
            truth,
            d_probabilities,
            full_probabilities,
            players,
            metric_name,
            repetitions,
            seed + offset,
        )
        selected = output["endpoint"].eq(endpoint)
        for column in (
            "hierarchical_delta",
            "hierarchical_ci_low",
            "hierarchical_ci_high",
            "hierarchical_p_value",
        ):
            output.loc[selected, column] = statistics[column]
    return output


def refresh_statistics(args: argparse.Namespace) -> None:
    seed_metrics = pd.read_csv(RESULTS / "strengthened_ablation_seed_metrics.csv")
    predictions = pd.read_parquet(
        RESULTS / "strengthened_ablation_predictions.parquet"
    )
    results = pd.read_csv(RESULTS / "strengthened_ablation_results.csv")
    metadata = json.loads(
        (RESULTS / "strengthened_ablation_metadata.json").read_text(encoding="utf-8")
    )
    significance = build_significance(
        seed_metrics, args.bootstrap_repetitions, args.split_seed + 80000
    )
    significance = add_hierarchical_action_inference(
        significance,
        predictions,
        args.bootstrap_repetitions,
        args.split_seed + 90000,
    )
    significance.to_csv(
        RESULTS / "strengthened_ablation_significance.csv", index=False
    )
    write_report(
        results,
        significance,
        metadata,
        RESULTS / "strengthened_ablation_report.md",
    )
    plot_results(results, significance, RESULTS / "strengthened_ablation")
    print("[statistics] refreshed hierarchical Full-D inference", flush=True)


def summarize(seed_metrics: pd.DataFrame, hgb_metrics: dict[str, float]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for order, (configuration, modules) in enumerate(CONFIGURATIONS, start=1):
        selected = seed_metrics[seed_metrics["configuration"] == configuration]
        row: dict[str, Any] = {
            "order": order,
            "configuration": configuration,
            "active_modules": "+".join(
                module for module in ("I", "B", "D", "OWM", "G") if module in modules
            ),
            "trainable_parameters": int(selected["parameter_count"].iloc[0]),
            "evaluation_seeds": len(selected),
            "best_epoch_mean": float(selected["best_epoch"].mean()),
            "training_seconds_mean": float(selected["training_seconds"].mean()),
        }
        for metric in (
            "test_accuracy",
            "test_macro_f1",
            "test_log_loss",
            "test_intention_macro_f1",
            "test_belief_rmse",
            "test_owm_rmse",
            "test_governance_rmse",
        ):
            row[f"{metric}_mean"] = float(selected[metric].mean())
            row[f"{metric}_std"] = float(selected[metric].std(ddof=1))
        rows.append(row)
    rows.append(
        {
            "order": len(CONFIGURATIONS) + 1,
            "configuration": "HGB",
            "active_modules": "tree baseline",
            "trainable_parameters": np.nan,
            "evaluation_seeds": 1,
            "best_epoch_mean": 100.0,
            "training_seconds_mean": np.nan,
            "test_accuracy_mean": hgb_metrics["accuracy"],
            "test_accuracy_std": 0.0,
            "test_macro_f1_mean": hgb_metrics["macro_f1"],
            "test_macro_f1_std": 0.0,
            "test_log_loss_mean": hgb_metrics["log_loss"],
            "test_log_loss_std": 0.0,
        }
    )
    return pd.DataFrame(rows)


def plot_results(
    results: pd.DataFrame, significance: pd.DataFrame, output: Path
) -> None:
    """Figure contract: show action parity/competitiveness separately from module function."""
    neural = results[results["configuration"].isin([name for name, _ in CONFIGURATIONS])]
    labels = ["D", "B+D", "I+B+D", "IBD+OWM", "Full"]
    colors = ["#8C8C8C", "#6A9FB5", "#8FBC8F", "#D8A657", "#8064A2"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    positions = np.arange(len(neural))
    means = neural["test_macro_f1_mean"].to_numpy(dtype=float)
    errors = neural["test_macro_f1_std"].to_numpy(dtype=float)
    axes[0].bar(positions, means, color=colors, width=0.72, edgecolor="white")
    axes[0].errorbar(
        positions, means, yerr=errors, fmt="none", color="#222222", capsize=2, lw=0.8
    )
    hgb = results[results["configuration"] == "HGB"]["test_macro_f1_mean"].iloc[0]
    axes[0].axhline(hgb, color="#C44E52", ls="--", lw=1.0, label="HGB")
    axes[0].set_xticks(positions, labels, rotation=20, ha="right")
    axes[0].set_ylabel("Test Macro-F1")
    axes[0].set_title("A  Strengthened action prediction", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7)
    module = significance.iloc[:4].copy()
    module_labels = ["Belief", "Goal", "OWM", "Governance"]
    effect = module["directed_difference"].to_numpy(dtype=float)
    lower = effect - module["ci95_low"].to_numpy(dtype=float)
    upper = module["ci95_high"].to_numpy(dtype=float) - effect
    axes[1].errorbar(
        effect,
        np.arange(4),
        xerr=np.vstack([lower, upper]),
        fmt="o",
        color="#2F6B4F",
        ecolor="#6B8F7A",
        capsize=2,
        lw=1.0,
    )
    axes[1].axvline(0, color="#777777", lw=0.8)
    axes[1].set_yticks(np.arange(4), module_labels)
    axes[1].set_xlabel("Directed held-out improvement")
    axes[1].set_title("B  Added-module endpoints", loc="left", fontweight="bold")
    axes[1].invert_yaxis()
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=7)
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"
    for suffix in ("png", "svg", "pdf"):
        target = output.with_suffix("." + suffix)
        if suffix == "png":
            fig.savefig(target, dpi=600, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(target, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(
    results: pd.DataFrame,
    significance: pd.DataFrame,
    metadata: dict[str, Any],
    output: Path,
) -> None:
    display_columns = [
        "configuration",
        "trainable_parameters",
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "test_intention_macro_f1_mean",
        "test_belief_rmse_mean",
        "test_owm_rmse_mean",
        "test_governance_rmse_mean",
    ]
    lines = [
        "# Strengthened A17 Controlled Ablation",
        "",
        "All five neural configurations use the same temporal architecture, OOF tree prior, "
        "parameter count, training budget, and paired seeds.",
        "",
        "## Protocol",
        "",
        f"- Rows / players: {metadata['rows']} / {metadata['players']}.",
        f"- Split fingerprint: {metadata['split_sha256']}.",
        f"- Candidate: {metadata['candidate_id']}; parameters: {metadata['parameter_count']}.",
        f"- Seeds: {metadata['evaluation_seeds']}; epoch cap: {metadata['epochs']}.",
        "- Test probabilities are produced only by current-or-past observable inputs.",
        "",
        "## Results",
        "",
        results[[column for column in display_columns if column in results]].to_markdown(
            index=False, floatfmt=".5f"
        ),
        "",
        "## Paired Effects",
        "",
        significance.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Interpretation",
        "",
        "Action prediction and module-specific endpoints are reported separately. A positive "
        "auxiliary effect is not treated as evidence of a causal intervention or subjective "
        "intention.",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def publish(staging: Path) -> None:
    for name in OUTPUTS:
        source = staging / name
        if not source.exists():
            raise FileNotFoundError(source)
    for name in OUTPUTS:
        destination = RESULTS / name
        if destination.exists():
            destination.unlink()
        shutil.move(str(staging / name), str(destination))
    if CHECKPOINTS.exists():
        shutil.rmtree(CHECKPOINTS)
    shutil.move(str(staging / "strengthened_checkpoints"), str(CHECKPOINTS))
    staging.rmdir()


def main() -> None:
    args = parse_args()
    if args.statistics_only:
        refresh_statistics(args)
        return
    if args.smoke:
        args.epochs = min(args.epochs, 4)
        args.evaluation_seeds = 1
        args.bootstrap_repetitions = 100
    staging = RESULTS / ("smoke_powerwash" if args.smoke else ".strengthened_ablation_staging")
    clean_staging(staging)
    checkpoint_staging = staging / "strengthened_checkpoints"
    checkpoint_staging.mkdir()
    started = time.perf_counter()
    data = architecture.load_data(args)
    fingerprints = unified.protocol_fingerprints(data["frame"], data["split"], data["bundle"])
    unified.validate_fingerprints(fingerprints, args.smoke)
    candidate = frozen_candidate()
    seeds = [
        args.split_seed + 1009 * (index + 1)
        for index in range(args.evaluation_seeds)
    ]
    seed_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    test = np.asarray(data["split"].test, dtype=np.int64)
    truth = data["y"][test]
    test_frame = data["frame"].iloc[test]
    for configuration, modules in CONFIGURATIONS:
        for run_seed in seeds:
            print(
                f"[ablation] configuration={configuration} seed={run_seed}", flush=True
            )
            model, validation = architecture.train_one(
                data,
                candidate,
                modules,
                run_seed,
                args.epochs,
                args.evaluation_interval,
                args.patience,
            )
            test_metrics = architecture.evaluate(model, test, candidate, data)
            probability = architecture.predict_decision(model, test, candidate, data)
            seed_rows.append(
                {
                    "configuration": configuration,
                    "seed": run_seed,
                    "active_modules": "+".join(sorted(modules)),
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
            )
            prediction = pd.DataFrame(
                {
                    "configuration": configuration,
                    "seed": run_seed,
                    "row_index": test,
                    "pid": test_frame["pid"].astype(str).to_numpy(),
                    "truth": truth,
                }
            )
            for class_index, label in enumerate(ibd.LABELS):
                prediction[f"probability_{label}"] = probability[:, class_index]
            prediction_frames.append(prediction)
            if configuration in {"D", "Full IBD-OWM"}:
                safe_name = "D" if configuration == "D" else "Full"
                torch.save(
                    {
                        "candidate": asdict(candidate),
                        "configuration": configuration,
                        "seed": run_seed,
                        "state_dict": {
                            key: value.detach().cpu()
                            for key, value in model.state_dict().items()
                        },
                    },
                    checkpoint_staging / f"{safe_name}_{run_seed}.pt",
                )
            del model
            if data["device"].type == "cuda":
                torch.cuda.empty_cache()
    seed_metrics = pd.DataFrame(seed_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    tree_logits = data["tensors"]["tree_logits"][test].detach().cpu().numpy()
    tree_probability = np.exp(tree_logits - tree_logits.max(axis=1, keepdims=True))
    tree_probability /= tree_probability.sum(axis=1, keepdims=True)
    hgb_metrics = architecture.decision_metrics(truth, tree_probability)
    results = summarize(seed_metrics, hgb_metrics)
    significance = build_significance(
        seed_metrics, args.bootstrap_repetitions, args.split_seed + 80000
    )
    metadata = {
        "canonical": not args.smoke,
        "data_version_id": unified.DATA_VERSION["data_version_id"] if not args.smoke else None,
        "protocol_fingerprints": fingerprints,
        "candidate_id": candidate.candidate_id,
        "candidate": asdict(candidate),
        "rows": len(data["frame"]),
        "players": int(data["frame"]["pid"].nunique()),
        "split_rows": {
            "train": len(data["split"].train),
            "validation": len(data["split"].validation),
            "test": len(data["split"].test),
        },
        "split_sha256": hashlib.sha256(
            data["split"].train.tobytes()
            + data["split"].validation.tobytes()
            + data["split"].test.tobytes()
        ).hexdigest(),
        "sequence_sha256": data["sequence_index"].fingerprint,
        "parameter_count": int(
            seed_metrics["parameter_count"].dropna().iloc[0]
        ),
        "epochs": args.epochs,
        "evaluation_seeds": args.evaluation_seeds,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "device": str(data["device"]),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "runtime_seconds": time.perf_counter() - started,
    }
    results.to_csv(staging / "strengthened_ablation_results.csv", index=False)
    seed_metrics.to_csv(
        staging / "strengthened_ablation_seed_metrics.csv", index=False
    )
    significance.to_csv(
        staging / "strengthened_ablation_significance.csv", index=False
    )
    predictions.to_parquet(
        staging / "strengthened_ablation_predictions.parquet",
        index=False,
        compression="zstd",
    )
    (staging / "strengthened_ablation_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    write_report(
        results,
        significance,
        metadata,
        staging / "strengthened_ablation_report.md",
    )
    plot_results(results, significance, staging / "strengthened_ablation")
    joblib.dump(data["tree_model"], checkpoint_staging / "tree_prior.joblib")
    (checkpoint_staging / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    if len(seed_metrics) != len(CONFIGURATIONS) * len(seeds):
        raise AssertionError("Ablation run count mismatch.")
    if predictions.duplicated(["configuration", "seed", "row_index"]).any():
        raise AssertionError("Duplicate prediction rows.")
    if args.smoke:
        print(f"[done] smoke outputs={staging} runtime_seconds={metadata['runtime_seconds']:.2f}", flush=True)
        return
    publish(staging)
    print(f"[done] runtime_seconds={metadata['runtime_seconds']:.2f}", flush=True)


if __name__ == "__main__":
    main()
