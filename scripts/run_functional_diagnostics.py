"""Run reviewer-motivated functional, continual, and class-level diagnostics.

The script reuses the locked PowerWash and OULAD cohorts. It adds evidence that
is not available from the staged ablation alone: capacity-matched single-task
ceilings, multi-task loss-weight sensitivity, sequential entity arrival with
and without replay, an OULAD SASRec-style baseline, per-class diagnostics, and
one transparently selected module-failure audit case.

Only files with the ``functional_diagnostics`` prefix are replaced. Existing
canonical experiment groups are read-only inputs.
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
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
sys.path.insert(0, str(SCRIPTS))

import run_architecture_study as architecture  # noqa: E402
import run_cross_dataset_validation as cross  # noqa: E402
import run_ibd_ablation as ibd  # noqa: E402


PREFIX = "functional_diagnostics"
POWERWASH_LABELS = ["continue", "pause", "quit", "switch_task"]
# The OULAD module reuses the PowerWash helpers and mutates their module-level
# label list at import time. Keep the active domain explicit in this orchestrator.
ibd.LABELS = POWERWASH_LABELS.copy()
OUTPUT_NAMES = (
    f"{PREFIX}_single_task.csv",
    f"{PREFIX}_loss_weights.csv",
    f"{PREFIX}_continual.csv",
    f"{PREFIX}_classification.csv",
    f"{PREFIX}_subgroups.csv",
    f"{PREFIX}_goal_multiplicity.csv",
    f"{PREFIX}_noninferiority.csv",
    f"{PREFIX}_oulad.csv",
    f"{PREFIX}_oulad_predictions.parquet",
    f"{PREFIX}_metadata.json",
    f"{PREFIX}_report.md",
    f"{PREFIX}.png",
    f"{PREFIX}.svg",
    f"{PREFIX}.pdf",
)
POWERWASH_SEEDS = [3035, 4044, 5053, 6062, 7071, 8080, 9089, 10098, 11107, 12116]
FULL_TASKS = {"D", "I", "B", "OWM", "G"}
ENDPOINTS = {
    "D": ("macro_f1", "higher"),
    "I": ("intention_macro_f1", "higher"),
    "B": ("belief_rmse", "lower"),
    "OWM": ("owm_rmse", "lower"),
    "G": ("governance_rmse", "lower"),
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.0,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--evaluation-interval", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--single-task-seeds", type=int, default=10)
    parser.add_argument("--sensitivity-seeds", type=int, default=5)
    parser.add_argument("--continual-seeds", type=int, default=3)
    parser.add_argument("--continual-blocks", type=int, default=5)
    parser.add_argument("--continual-update-epochs", type=int, default=4)
    parser.add_argument("--replay-capacity", type=int, default=4096)
    parser.add_argument("--oulad-seeds", type=int, default=10)
    parser.add_argument("--oulad-tuning-trials", type=int, default=16)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the canonical diagnostic figure from existing result tables.",
    )
    return parser.parse_args()


def frozen_candidate() -> architecture.Candidate:
    candidates = {
        candidate.candidate_id: candidate
        for candidate in architecture.refinement_candidates()
    }
    candidate = candidates["A17"]
    if not candidate.use_semantic_feedback:
        raise AssertionError("The locked temporal-backbone contract changed.")
    return candidate


def powerwash_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        database=ibd.DATA,
        sample_players=2000,
        player_offset=2000,
        action_per_class=8000,
        max_gap_minutes=720,
        split_seed=2026,
        max_sequence_length=16,
        epochs=args.epochs,
        evaluation_interval=args.evaluation_interval,
        patience=args.patience,
        device=args.device,
    )


def clean_staging(staging: Path) -> None:
    expected = (RESULTS / f".{PREFIX}_staging").resolve()
    if staging.resolve() != expected:
        raise RuntimeError(f"Refusing to clean unexpected staging directory: {staging}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)


def publish(staging: Path) -> None:
    for name in OUTPUT_NAMES:
        source = staging / name
        if not source.exists():
            raise FileNotFoundError(source)
    for path in RESULTS.glob(f"{PREFIX}*"):
        if path.is_dir():
            raise RuntimeError(f"Unexpected result directory: {path}")
        path.unlink()
    for name in OUTPUT_NAMES:
        shutil.move(str(staging / name), str(RESULTS / name))
    staging.rmdir()


def endpoint_value(metrics: dict[str, float], task: str) -> float:
    return float(metrics[ENDPOINTS[task][0]])


def improved_endpoint(current: float, best: float | None, task: str) -> bool:
    if best is None:
        return True
    return current > best + 1e-8 if ENDPOINTS[task][1] == "higher" else current < best - 1e-8


def task_loss(
    output: dict[str, torch.Tensor],
    batch: torch.Tensor,
    data: dict[str, Any],
    action_criterion: nn.Module,
    orientation_criterion: nn.Module,
    task: str,
) -> torch.Tensor:
    losses = architecture.batch_losses(
        output, batch, data, action_criterion, orientation_criterion
    )
    return losses[task]


def train_single_task(
    data: dict[str, Any],
    candidate: architecture.Candidate,
    task: str,
    seed: int,
    epochs: int,
    evaluation_interval: int,
    patience: int,
) -> tuple[architecture.TemporalIBDNetwork, dict[str, float]]:
    architecture.seed_everything(seed)
    model = architecture.TemporalIBDNetwork(
        data["bundle"].input_matrix.shape[1], len(ibd.LABELS), candidate
    ).to(data["device"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=candidate.learning_rate, weight_decay=candidate.weight_decay
    )
    warmup_epochs = min(5, max(1, epochs // 10))

    def scale(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    action_criterion = nn.CrossEntropyLoss(
        weight=data["action_weights"], label_smoothing=candidate.label_smoothing
    )
    orientation_criterion = nn.CrossEntropyLoss(weight=data["intention_weights"])
    train_rows = torch.as_tensor(
        data["split"].train, dtype=torch.long, device=data["device"]
    )
    generator = torch.Generator(device=data["device"].type)
    generator.manual_seed(seed)
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] | None = None
    best_score: float | None = None
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = train_rows[
            torch.randperm(len(train_rows), generator=generator, device=data["device"])
        ]
        for start in range(0, len(permutation), candidate.batch_size):
            batch = permutation[start : start + candidate.batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(
                data["tensors"]["sequence"][batch, -candidate.sequence_length :],
                data["tensors"]["lengths"][batch].clamp(max=candidate.sequence_length),
                data["tensors"]["tree_logits"][batch],
            )
            loss = task_loss(
                output, batch, data, action_criterion, orientation_criterion, task
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        if epoch != epochs and epoch % max(1, evaluation_interval) != 0:
            continue
        validation = architecture.evaluate(
            model, data["split"].validation, candidate, data
        )
        score = endpoint_value(validation, task)
        if improved_endpoint(score, best_score, task):
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_metrics = validation
            best_score = score
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None or best_metrics is None:
        raise RuntimeError(f"No checkpoint selected for single task {task}.")
    model.load_state_dict(best_state)
    return model, {
        **best_metrics,
        "best_epoch": float(best_epoch),
        "epochs_run": float(epoch),
        "training_seconds": time.perf_counter() - started,
        "parameter_count": float(sum(p.numel() for p in model.parameters())),
    }


def run_single_task(
    data: dict[str, Any], args: argparse.Namespace, staging: Path
) -> pd.DataFrame:
    candidate = frozen_candidate()
    seeds = POWERWASH_SEEDS[: args.single_task_seeds]
    canonical = pd.read_csv(RESULTS / "strengthened_ablation_seed_metrics.csv")
    full = canonical[canonical["configuration"].eq("Full IBD-OWM")].copy()
    rows: list[dict[str, Any]] = []
    for task in ["I", "B", "OWM", "G"]:
        for seed in seeds:
            print(f"[single-task] task={task} seed={seed}", flush=True)
            model, training = train_single_task(
                data,
                candidate,
                task,
                seed,
                args.epochs,
                args.evaluation_interval,
                args.patience,
            )
            test = architecture.evaluate(
                model, data["split"].test, candidate, data
            )
            joint_row = full[full["seed"].astype(int).eq(seed)].iloc[0]
            metric, direction = ENDPOINTS[task]
            joint_value = float(joint_row[f"test_{metric}"])
            single_value = float(test[metric])
            retention = (
                joint_value / single_value
                if direction == "higher"
                else single_value / joint_value
            )
            rows.append(
                {
                    "task": task,
                    "metric": metric,
                    "direction": direction,
                    "seed": seed,
                    "single_task_value": single_value,
                    "joint_full_value": joint_value,
                    "joint_retention_ratio": retention,
                    "single_minus_joint_directed": (
                        single_value - joint_value
                        if direction == "higher"
                        else joint_value - single_value
                    ),
                    "parameter_count": int(training["parameter_count"]),
                    "single_best_epoch": int(training["best_epoch"]),
                    "single_epochs_run": int(training["epochs_run"]),
                    "training_seconds": training["training_seconds"],
                }
            )
            del model
            if data["device"].type == "cuda":
                torch.cuda.empty_cache()
    output = pd.DataFrame(rows)
    output.to_csv(staging / f"{PREFIX}_single_task.csv", index=False)
    return output


def train_uncertainty_weighted(
    data: dict[str, Any],
    candidate: architecture.Candidate,
    seed: int,
    epochs: int,
    evaluation_interval: int,
    patience: int,
) -> tuple[architecture.TemporalIBDNetwork, dict[str, float], dict[str, float]]:
    architecture.seed_everything(seed)
    model = architecture.TemporalIBDNetwork(
        data["bundle"].input_matrix.shape[1], len(ibd.LABELS), candidate
    ).to(data["device"])
    log_variances = nn.ParameterDict(
        {task: nn.Parameter(torch.zeros((), device=data["device"])) for task in FULL_TASKS}
    )
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(log_variances.parameters()),
        lr=candidate.learning_rate,
        weight_decay=candidate.weight_decay,
    )
    warmup_epochs = min(5, max(1, epochs // 10))

    def scale(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    action_criterion = nn.CrossEntropyLoss(
        weight=data["action_weights"], label_smoothing=candidate.label_smoothing
    )
    orientation_criterion = nn.CrossEntropyLoss(weight=data["intention_weights"])
    train_rows = torch.as_tensor(
        data["split"].train, dtype=torch.long, device=data["device"]
    )
    generator = torch.Generator(device=data["device"].type)
    generator.manual_seed(seed)
    best_state: dict[str, torch.Tensor] | None = None
    best_log_variances: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = train_rows[
            torch.randperm(len(train_rows), generator=generator, device=data["device"])
        ]
        for start in range(0, len(permutation), candidate.batch_size):
            batch = permutation[start : start + candidate.batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(
                data["tensors"]["sequence"][batch, -candidate.sequence_length :],
                data["tensors"]["lengths"][batch].clamp(max=candidate.sequence_length),
                data["tensors"]["tree_logits"][batch],
            )
            losses = architecture.batch_losses(
                output, batch, data, action_criterion, orientation_criterion
            )
            loss = sum(
                torch.exp(-log_variances[task]) * losses[task]
                + log_variances[task]
                for task in FULL_TASKS
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(log_variances.parameters()), 1.0
            )
            optimizer.step()
        scheduler.step()
        if epoch != epochs and epoch % max(1, evaluation_interval) != 0:
            continue
        validation = architecture.evaluate(
            model, data["split"].validation, candidate, data
        )
        improved = best_metrics is None or validation["macro_f1"] > best_metrics[
            "macro_f1"
        ] + 1e-8
        if improved:
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_log_variances = {
                task: value.detach().cpu().clone()
                for task, value in log_variances.items()
            }
            best_metrics = validation
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None or best_log_variances is None or best_metrics is None:
        raise RuntimeError("No uncertainty-weighted checkpoint selected.")
    model.load_state_dict(best_state)
    effective = {
        task: float(torch.exp(-value).item())
        for task, value in best_log_variances.items()
    }
    return model, {
        **best_metrics,
        "best_epoch": float(best_epoch),
        "epochs_run": float(epoch),
        "training_seconds": time.perf_counter() - started,
        "parameter_count": float(sum(p.numel() for p in model.parameters()) + len(FULL_TASKS)),
    }, effective


def run_loss_sensitivity(
    data: dict[str, Any], args: argparse.Namespace, staging: Path
) -> pd.DataFrame:
    candidate = frozen_candidate()
    seeds = POWERWASH_SEEDS[: args.sensitivity_seeds]
    canonical = pd.read_csv(RESULTS / "strengthened_ablation_seed_metrics.csv")
    canonical = canonical[canonical["configuration"].eq("Full IBD-OWM")]
    profiles: dict[str, architecture.Candidate | None] = {
        "locked": None,
        "half_auxiliary": replace(
            candidate,
            candidate_id="half_auxiliary",
            weight_I=candidate.weight_I * 0.5,
            weight_B=candidate.weight_B * 0.5,
            weight_OWM=candidate.weight_OWM * 0.5,
            weight_G=candidate.weight_G * 0.5,
        ),
        "double_auxiliary": replace(
            candidate,
            candidate_id="double_auxiliary",
            weight_I=candidate.weight_I * 2.0,
            weight_B=candidate.weight_B * 2.0,
            weight_OWM=candidate.weight_OWM * 2.0,
            weight_G=candidate.weight_G * 2.0,
        ),
        "uncertainty_weighted": candidate,
    }
    rows: list[dict[str, Any]] = []
    for profile, profile_candidate in profiles.items():
        for seed in seeds:
            effective: dict[str, float]
            if profile == "locked":
                source = canonical[canonical["seed"].astype(int).eq(seed)].iloc[0]
                test = {
                    metric: float(source[f"test_{metric}"])
                    for metric in [
                        "accuracy",
                        "macro_f1",
                        "log_loss",
                        "intention_macro_f1",
                        "belief_rmse",
                        "owm_rmse",
                        "governance_rmse",
                    ]
                }
                training = {
                    "best_epoch": float(source["best_epoch"]),
                    "epochs_run": float(source["epochs_run"]),
                    "training_seconds": float(source["training_seconds"]),
                    "parameter_count": float(source["parameter_count"]),
                }
                effective = candidate.loss_weights()
            else:
                print(f"[loss-weight] profile={profile} seed={seed}", flush=True)
                if profile == "uncertainty_weighted":
                    model, training, effective = train_uncertainty_weighted(
                        data,
                        candidate,
                        seed,
                        args.epochs,
                        args.evaluation_interval,
                        args.patience,
                    )
                else:
                    assert profile_candidate is not None
                    model, training = architecture.train_one(
                        data,
                        profile_candidate,
                        FULL_TASKS,
                        seed,
                        args.epochs,
                        args.evaluation_interval,
                        args.patience,
                    )
                    effective = profile_candidate.loss_weights()
                test = architecture.evaluate(
                    model, data["split"].test, candidate, data
                )
                del model
                if data["device"].type == "cuda":
                    torch.cuda.empty_cache()
            rows.append(
                {
                    "profile": profile,
                    "seed": seed,
                    **{f"test_{key}": value for key, value in test.items()},
                    **{f"effective_weight_{key}": value for key, value in effective.items()},
                    **training,
                }
            )
    output = pd.DataFrame(rows)
    output.to_csv(staging / f"{PREFIX}_loss_weights.csv", index=False)
    return output


def stable_player_partition(
    players: Iterable[str], block_index: int, probe_fraction: float = 0.20
) -> tuple[list[str], list[str]]:
    ranked = sorted(
        (str(player) for player in players),
        key=lambda player: hashlib.sha256(
            f"{player}|{block_index}|2026".encode("utf-8")
        ).hexdigest(),
    )
    probe_count = max(1, int(round(len(ranked) * probe_fraction)))
    if probe_count >= len(ranked):
        raise RuntimeError("A continual-arrival block is too small to split by entity.")
    return ranked[probe_count:], ranked[:probe_count]


def chronological_player_blocks(
    frame: pd.DataFrame,
    train_indices: np.ndarray,
    blocks: int,
) -> list[dict[str, np.ndarray]]:
    train = frame.iloc[train_indices].copy()
    train["_time"] = pd.to_datetime(train["time"], errors="coerce", utc=True)
    first_time = train.groupby("pid", sort=False)["_time"].min()
    fallback = first_time.dropna().max()
    if pd.isna(fallback):
        raise RuntimeError("No valid player timestamps are available for sequential arrival.")
    first_time = first_time.fillna(fallback)
    ordered_players = first_time.sort_values(kind="mergesort").index.astype(str).tolist()
    player_blocks = [list(values) for values in np.array_split(ordered_players, blocks)]
    output: list[dict[str, np.ndarray]] = []
    train_set = set(np.asarray(train_indices, dtype=np.int64).tolist())
    pid = frame["pid"].astype(str)
    for block_index, players in enumerate(player_blocks, start=1):
        update_players, probe_players = stable_player_partition(players, block_index)
        update_rows = np.array(
            sorted(train_set & set(np.flatnonzero(pid.isin(update_players)))), dtype=np.int64
        )
        probe_rows = np.array(
            sorted(train_set & set(np.flatnonzero(pid.isin(probe_players)))), dtype=np.int64
        )
        if not len(update_rows) or not len(probe_rows):
            raise RuntimeError(f"Empty update/probe partition in block {block_index}.")
        output.append(
            {
                "update": update_rows,
                "probe": probe_rows,
                "players": np.asarray(players, dtype=object),
            }
        )
    return output


def build_stream_data(
    frame: pd.DataFrame,
    train_rows: np.ndarray,
    validation_rows: np.ndarray,
    test_rows: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    split = ibd.SplitIndices(
        train=np.asarray(train_rows, dtype=np.int64),
        validation=np.asarray(validation_rows, dtype=np.int64),
        test=np.asarray(test_rows, dtype=np.int64),
    )
    ibd.assert_disjoint_players(frame, split)
    bundle = ibd.build_multitask_bundle(frame, split)
    y = ibd.labels_to_indices(frame["action"])
    sequence_index = architecture.external.make_sequence_index(frame, 16)
    sequence = bundle.input_matrix[sequence_index.contexts].astype(np.float32)
    tensors = {
        "sequence": torch.as_tensor(sequence, dtype=torch.float32, device=device),
        "lengths": torch.as_tensor(
            sequence_index.lengths, dtype=torch.long, device=device
        ),
        "tree_logits": torch.zeros(
            (len(frame), len(ibd.LABELS)), dtype=torch.float32, device=device
        ),
        "y": torch.as_tensor(y, dtype=torch.long, device=device),
        "belief": torch.as_tensor(bundle.belief_target, dtype=torch.float32, device=device),
        "belief_mask": torch.as_tensor(bundle.belief_mask, dtype=torch.bool, device=device),
        "intention": torch.as_tensor(
            bundle.intention_target, dtype=torch.long, device=device
        ),
        "intention_mask": torch.as_tensor(
            bundle.intention_mask, dtype=torch.bool, device=device
        ),
        "world": torch.as_tensor(bundle.world_target, dtype=torch.float32, device=device),
        "world_mask": torch.as_tensor(bundle.world_mask, dtype=torch.bool, device=device),
        "governance": torch.as_tensor(
            bundle.governance_target, dtype=torch.float32, device=device
        ),
        "governance_mask": torch.as_tensor(
            bundle.governance_mask, dtype=torch.bool, device=device
        ),
    }
    action_counts = np.bincount(y[split.train], minlength=len(ibd.LABELS)).astype(float)
    action_weights = action_counts.sum() / np.maximum(action_counts, 1.0)
    action_weights /= action_weights.mean()
    orientation_rows = split.train[bundle.intention_mask[split.train]]
    orientation_counts = np.bincount(
        bundle.intention_target[orientation_rows], minlength=5
    ).astype(float)
    orientation_weights = orientation_counts.sum() / np.maximum(orientation_counts, 1.0)
    orientation_weights = np.clip(
        orientation_weights / orientation_weights.mean(), 0.25, 4.0
    )
    return {
        "frame": frame,
        "split": split,
        "bundle": bundle,
        "y": y,
        "sequence_index": sequence_index,
        "tensors": tensors,
        "action_weights": torch.as_tensor(
            action_weights, dtype=torch.float32, device=device
        ),
        "intention_weights": torch.as_tensor(
            orientation_weights, dtype=torch.float32, device=device
        ),
        "device": device,
    }


def replay_update(
    model: architecture.TemporalIBDNetwork,
    optimizer: torch.optim.Optimizer,
    data: dict[str, Any],
    candidate: architecture.Candidate,
    current_rows: np.ndarray,
    replay_rows: np.ndarray,
    strategy: str,
    epochs: int,
    seed: int,
) -> float:
    if strategy not in {"naive", "replay"}:
        raise ValueError(strategy)
    rng = np.random.default_rng(seed)
    action_criterion = nn.CrossEntropyLoss(
        weight=data["action_weights"], label_smoothing=candidate.label_smoothing
    )
    orientation_criterion = nn.CrossEntropyLoss(weight=data["intention_weights"])
    weights = candidate.loss_weights()
    batch_size = candidate.batch_size
    steps = max(1, math.ceil(len(current_rows) / batch_size))
    started = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for _ in range(steps):
            if strategy == "replay" and len(replay_rows):
                current = rng.choice(
                    current_rows, size=batch_size // 2, replace=len(current_rows) < batch_size // 2
                )
                replay = rng.choice(
                    replay_rows, size=batch_size - len(current), replace=len(replay_rows) < batch_size - len(current)
                )
                selected = np.concatenate([current, replay])
                rng.shuffle(selected)
            else:
                selected = rng.choice(
                    current_rows, size=batch_size, replace=len(current_rows) < batch_size
                )
            batch = torch.as_tensor(selected, dtype=torch.long, device=data["device"])
            optimizer.zero_grad(set_to_none=True)
            output = model(
                data["tensors"]["sequence"][batch, -candidate.sequence_length :],
                data["tensors"]["lengths"][batch].clamp(max=candidate.sequence_length),
                data["tensors"]["tree_logits"][batch],
            )
            losses = architecture.batch_losses(
                output, batch, data, action_criterion, orientation_criterion
            )
            loss = losses["D"] + sum(
                weights[task] * losses[task] for task in FULL_TASKS - {"D"}
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
    return time.perf_counter() - started


def append_continual_metrics(
    rows: list[dict[str, Any]],
    model: architecture.TemporalIBDNetwork,
    data: dict[str, Any],
    candidate: architecture.Candidate,
    indices: np.ndarray,
    strategy: str,
    seed: int,
    block: int,
    scope: str,
    update_seconds: float,
) -> None:
    metrics = architecture.evaluate(model, indices, candidate, data)
    rows.append(
        {
            "strategy": strategy,
            "seed": seed,
            "block": block,
            "scope": scope,
            "rows": len(indices),
            "players": int(data["frame"].iloc[indices]["pid"].nunique()),
            "update_seconds": update_seconds,
            **metrics,
        }
    )


def run_continual(
    canonical_data: dict[str, Any], args: argparse.Namespace, staging: Path
) -> pd.DataFrame:
    blocks = chronological_player_blocks(
        canonical_data["frame"], canonical_data["split"].train, args.continual_blocks
    )
    stream_data = build_stream_data(
        canonical_data["frame"],
        blocks[0]["update"],
        blocks[0]["probe"],
        canonical_data["split"].test,
        canonical_data["device"],
    )
    candidate = replace(
        frozen_candidate(),
        candidate_id="locked_no_tree_prior",
        use_tree_prior=False,
        tree_prior_mode="none",
    )
    rows: list[dict[str, Any]] = []
    for seed in POWERWASH_SEEDS[: args.continual_seeds]:
        print(f"[continual] initial seed={seed}", flush=True)
        initial_model, _ = architecture.train_one(
            stream_data,
            candidate,
            FULL_TASKS,
            seed,
            args.epochs,
            args.evaluation_interval,
            args.patience,
        )
        initial_state = deepcopy(initial_model.state_dict())
        del initial_model
        for strategy in ["frozen", "naive", "replay"]:
            model = architecture.TemporalIBDNetwork(
                stream_data["bundle"].input_matrix.shape[1], len(ibd.LABELS), candidate
            ).to(stream_data["device"])
            model.load_state_dict(initial_state)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=candidate.learning_rate, weight_decay=candidate.weight_decay
            )
            replay_rows = blocks[0]["update"].copy()
            rng = np.random.default_rng(seed + 9000)
            if len(replay_rows) > args.replay_capacity:
                replay_rows = rng.choice(
                    replay_rows, size=args.replay_capacity, replace=False
                )
            for block_index, block in enumerate(blocks, start=1):
                update_seconds = 0.0
                if block_index > 1 and strategy != "frozen":
                    print(
                        f"[continual] strategy={strategy} seed={seed} block={block_index}",
                        flush=True,
                    )
                    update_seconds = replay_update(
                        model,
                        optimizer,
                        stream_data,
                        candidate,
                        block["update"],
                        replay_rows,
                        strategy,
                        args.continual_update_epochs,
                        seed + 100 * block_index + (0 if strategy == "naive" else 1),
                    )
                    combined = np.concatenate([replay_rows, block["update"]])
                    if len(combined) > args.replay_capacity:
                        replay_rows = rng.choice(
                            combined, size=args.replay_capacity, replace=False
                        )
                    else:
                        replay_rows = combined
                for scope, indices in [
                    ("early_probe", blocks[0]["probe"]),
                    ("current_probe", block["probe"]),
                    ("heldout_test", canonical_data["split"].test),
                ]:
                    append_continual_metrics(
                        rows,
                        model,
                        stream_data,
                        candidate,
                        indices,
                        strategy,
                        seed,
                        block_index,
                        scope,
                        update_seconds,
                    )
            del model, optimizer
            if stream_data["device"].type == "cuda":
                torch.cuda.empty_cache()
    output = pd.DataFrame(rows)
    output.to_csv(staging / f"{PREFIX}_continual.csv", index=False)
    return output


class SASRecStyleClassifier(nn.Module):
    """Causal self-attention next-activity baseline over the locked input panel."""

    def __init__(
        self,
        input_dim: int,
        classes: int,
        sequence_length: int,
        model_dim: int,
        feedforward_dim: int,
        layers: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.projection = nn.Linear(input_dim, model_dim)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, model_dim))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(model_dim)
        self.head = nn.Linear(model_dim, classes)

    def forward(self, sequence: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        steps = sequence.shape[1]
        lengths = lengths.clamp(min=1, max=steps)
        positions = torch.arange(steps, device=sequence.device)[None, :]
        source_positions = positions + (steps - lengths)[:, None]
        source_positions = source_positions.clamp(max=steps - 1)
        left_aligned = sequence.gather(
            1, source_positions[:, :, None].expand(-1, -1, sequence.shape[2])
        )
        padding = positions >= lengths[:, None]
        left_aligned = left_aligned.masked_fill(padding[:, :, None], 0.0)
        token = self.projection(self.input_norm(left_aligned)) + self.position[:, :steps]
        causal = torch.triu(
            torch.ones((steps, steps), dtype=torch.bool, device=sequence.device),
            diagonal=1,
        )
        encoded = self.encoder(token, mask=causal, src_key_padding_mask=padding)
        batch = torch.arange(len(sequence), device=sequence.device)
        final = encoded[batch, lengths - 1]
        return self.head(self.output_norm(final))


@torch.no_grad()
def predict_sasrec(
    model: SASRecStyleClassifier,
    sequence: torch.Tensor,
    lengths: torch.Tensor,
    indices: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    values: list[np.ndarray] = []
    for start in range(0, len(indices), batch_size):
        selected = torch.as_tensor(
            indices[start : start + batch_size], dtype=torch.long, device=sequence.device
        )
        logits = model(sequence[selected], lengths[selected])
        values.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(values)


def probability_metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.clip(np.asarray(probability, dtype=float), 1e-12, 1.0)
    probability /= probability.sum(axis=1, keepdims=True)
    prediction = probability.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(probability.shape[1]),
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(
            log_loss(truth, probability, labels=np.arange(probability.shape[1]))
        ),
    }


def train_sasrec(
    sequence: torch.Tensor,
    lengths: torch.Tensor,
    truth: torch.Tensor,
    split: ibd.SplitIndices,
    class_weights: torch.Tensor,
    spec: dict[str, Any],
    seed: int,
    epochs: int,
    evaluation_interval: int,
    patience: int,
) -> tuple[SASRecStyleClassifier, dict[str, float]]:
    architecture.seed_everything(seed)
    model = SASRecStyleClassifier(
        input_dim=sequence.shape[2],
        classes=len(cross.ACTION_LABELS),
        sequence_length=sequence.shape[1],
        model_dim=int(spec["model_dim"]),
        feedforward_dim=int(spec["feedforward_dim"]),
        layers=int(spec["layers"]),
        heads=int(spec["heads"]),
        dropout=float(spec["dropout"]),
    ).to(sequence.device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count > int(spec["parameter_cap"]):
        raise RuntimeError(
            f"SASRec-style model exceeds cap: {parameter_count} > {spec['parameter_cap']}"
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(spec["learning_rate"]),
        weight_decay=float(spec["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)
    warmup_epochs = min(5, max(1, epochs // 10))

    def scale(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    train_rows = torch.as_tensor(split.train, dtype=torch.long, device=sequence.device)
    generator = torch.Generator(device=sequence.device.type)
    generator.manual_seed(seed)
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    stale = 0
    started = time.perf_counter()
    batch_size = 256
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = train_rows[
            torch.randperm(len(train_rows), generator=generator, device=sequence.device)
        ]
        for start in range(0, len(permutation), batch_size):
            batch = permutation[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(sequence[batch], lengths[batch])
            loss = criterion(logits, truth[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        if epoch != epochs and epoch % max(1, evaluation_interval) != 0:
            continue
        probability = predict_sasrec(model, sequence, lengths, split.validation)
        validation = probability_metrics(
            truth[torch.as_tensor(split.validation, device=truth.device)].cpu().numpy(),
            probability,
        )
        improved = best_metrics is None or validation["macro_f1"] > best_metrics[
            "macro_f1"
        ] + 1e-8
        if improved:
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_metrics = validation
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None or best_metrics is None:
        raise RuntimeError("No SASRec-style checkpoint selected.")
    model.load_state_dict(best_state)
    return model, {
        **{f"validation_{key}": value for key, value in best_metrics.items()},
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "training_seconds": time.perf_counter() - started,
        "parameter_count": parameter_count,
    }


def sasrec_grid(parameter_cap: int) -> list[dict[str, Any]]:
    architectures = [
        (128, 320, 2, 8),
        (144, 352, 2, 8),
        (160, 384, 2, 8),
        (128, 256, 3, 8),
    ]
    optimization = [
        (1e-3, 1e-5, 0.10),
        (5e-4, 1e-4, 0.10),
        (3e-4, 5e-4, 0.20),
        (1e-4, 1e-4, 0.15),
    ]
    return [
        {
            "model_dim": model_dim,
            "feedforward_dim": feedforward_dim,
            "layers": layers,
            "heads": heads,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "parameter_cap": parameter_cap,
        }
        for model_dim, feedforward_dim, layers, heads in architectures
        for learning_rate, weight_decay, dropout in optimization
    ]


def cluster_bootstrap_metric_difference(
    truth: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    players: np.ndarray,
    repetitions: int,
    seed: int,
) -> tuple[float, float, float, float]:
    labels = np.unique(truth)
    unique_players = np.unique(players)
    rows = {player: np.flatnonzero(players == player) for player in unique_players}
    rng = np.random.default_rng(seed)

    def score(values: np.ndarray, prediction: np.ndarray) -> float:
        return float(
            f1_score(
                values,
                prediction,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )

    observed = score(truth, second) - score(truth, first)
    differences = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        sampled_players = rng.choice(unique_players, len(unique_players), replace=True)
        selected = np.concatenate([rows[player] for player in sampled_players])
        differences[index] = score(truth[selected], second[selected]) - score(
            truth[selected], first[selected]
        )
    low, high = np.quantile(differences, [0.025, 0.975])
    tail = min(int(np.sum(differences <= 0)), int(np.sum(differences >= 0)))
    p_value = min(1.0, 2.0 * (tail + 1) / (repetitions + 1))
    return observed, float(low), float(high), float(p_value)


def run_oulad_baseline(
    args: argparse.Namespace, staging: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ibd.LABELS = list(cross.ACTION_LABELS)
    frame = cross.load_balanced_sample(cross.DATABASE, 8000, 2026)
    split = cross.make_student_split(frame, 2026)
    bundle = cross.build_multitask_bundle(frame, split)
    sequence_index = cross.make_oulad_sequence_index(frame, 8)
    sequence_np = bundle.input_matrix[sequence_index.contexts].astype(np.float32)
    if not np.isfinite(sequence_np).all():
        raise AssertionError("OULAD sequence input contains non-finite values.")
    y_np = cross.labels_to_indices(frame["action"])
    device = ibd.select_device(args.device)
    sequence = torch.as_tensor(sequence_np, dtype=torch.float32, device=device)
    lengths = torch.as_tensor(
        sequence_index.lengths, dtype=torch.long, device=device
    ).clamp(max=8)
    truth = torch.as_tensor(y_np, dtype=torch.long, device=device)
    counts = np.bincount(y_np[split.train], minlength=len(cross.ACTION_LABELS)).astype(float)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights /= weights.mean()
    class_weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
    parameter_cap = 654595
    grid = sasrec_grid(parameter_cap)[: args.oulad_tuning_trials]
    tuning_rows: list[dict[str, Any]] = []
    for trial, spec in enumerate(grid, start=1):
        print(f"[oulad-sasrec] tuning trial={trial}/{len(grid)}", flush=True)
        model, training = train_sasrec(
            sequence,
            lengths,
            truth,
            split,
            class_weights,
            spec,
            2026,
            args.epochs,
            args.evaluation_interval,
            args.patience,
        )
        tuning_rows.append(
            {"record_type": "tuning", "trial": trial, "seed": 2026, **spec, **training}
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    best = sorted(
        tuning_rows,
        key=lambda row: (
            -row["validation_macro_f1"],
            row["validation_log_loss"],
            row["parameter_count"],
            row["trial"],
        ),
    )[0]
    selected_spec = {
        key: best[key]
        for key in [
            "model_dim",
            "feedforward_dim",
            "layers",
            "heads",
            "learning_rate",
            "weight_decay",
            "dropout",
            "parameter_cap",
        ]
    }
    final_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    probabilities: list[np.ndarray] = []
    for seed in POWERWASH_SEEDS[: args.oulad_seeds]:
        print(f"[oulad-sasrec] final seed={seed}", flush=True)
        model, training = train_sasrec(
            sequence,
            lengths,
            truth,
            split,
            class_weights,
            selected_spec,
            seed,
            args.epochs,
            args.evaluation_interval,
            args.patience,
        )
        probability = predict_sasrec(model, sequence, lengths, split.test)
        metrics = probability_metrics(y_np[split.test], probability)
        probabilities.append(probability)
        final_rows.append(
            {
                "record_type": "final_seed",
                "trial": int(best["trial"]),
                "seed": seed,
                **selected_spec,
                **training,
                **{f"test_{key}": value for key, value in metrics.items()},
            }
        )
        prediction = frame.iloc[split.test][
            ["pid", "code_module", "code_presentation", "week_index", "action"]
        ].copy()
        prediction.insert(0, "seed", str(seed))
        for class_index, label in enumerate(cross.ACTION_LABELS):
            prediction[f"probability_{label}"] = probability[:, class_index]
        prediction_rows.append(prediction)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ensemble = np.mean(probabilities, axis=0)
    ensemble_metrics = probability_metrics(y_np[split.test], ensemble)
    ensemble_prediction = ensemble.argmax(axis=1)
    prediction = frame.iloc[split.test][
        ["pid", "code_module", "code_presentation", "week_index", "action"]
    ].copy()
    prediction.insert(0, "seed", "ensemble")
    for class_index, label in enumerate(cross.ACTION_LABELS):
        prediction[f"probability_{label}"] = ensemble[:, class_index]
    prediction_rows.append(prediction)

    existing = pd.read_parquet(RESULTS / "cross_dataset_validation_predictions.parquet")
    existing = existing[existing["evaluation"].eq("student_disjoint")]
    comparisons: list[dict[str, Any]] = []
    keys = ["pid", "code_module", "code_presentation", "week_index"]
    sasrec_keyed = prediction.set_index(keys)
    label_mapping = {label: index for index, label in enumerate(cross.ACTION_LABELS)}
    for reference in ["D", "Full IBD-OWM"]:
        reference_frame = existing[existing["configuration"].eq(reference)].copy()
        reference_frame = reference_frame.set_index(keys).loc[sasrec_keyed.index]
        reference_prediction = reference_frame["prediction"].map(label_mapping).to_numpy(int)
        observed, low, high, p_value = cluster_bootstrap_metric_difference(
            y_np[split.test],
            reference_prediction,
            ensemble_prediction,
            frame.iloc[split.test]["pid"].astype(str).to_numpy(),
            args.bootstrap_repetitions,
            202600 + len(comparisons),
        )
        comparisons.append(
            {
                "record_type": "comparison",
                "reference": reference,
                "comparison": "SASRec-style",
                "metric": "macro_f1",
                "comparison_minus_reference": observed,
                "ci95_low": low,
                "ci95_high": high,
                "player_cluster_p_value": p_value,
            }
        )
    summary = {
        "record_type": "ensemble",
        "trial": int(best["trial"]),
        "seed": "ensemble",
        "parameter_count": int(best["parameter_count"]),
        **selected_spec,
        **{f"test_{key}": value for key, value in ensemble_metrics.items()},
    }
    output = pd.DataFrame(tuning_rows + final_rows + [summary] + comparisons)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    output.to_csv(staging / f"{PREFIX}_oulad.csv", index=False)
    predictions.to_parquet(
        staging / f"{PREFIX}_oulad_predictions.parquet",
        index=False,
        compression="zstd",
    )
    del sequence, lengths, truth
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ibd.LABELS = POWERWASH_LABELS.copy()
    return output, predictions


def add_classification_records(
    rows: list[dict[str, Any]],
    dataset: str,
    model: str,
    truth: np.ndarray,
    probability: np.ndarray,
    labels: list[str],
) -> None:
    probability = np.asarray(probability, dtype=float)
    probability = np.clip(probability, 1e-12, 1.0)
    probability /= probability.sum(axis=1, keepdims=True)
    prediction = probability.argmax(axis=1)
    indices = np.arange(len(labels))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=indices, zero_division=0
    )
    rows.append(
        {
            "record_type": "overall",
            "dataset": dataset,
            "model": model,
            "class": "ALL",
            "support": int(len(truth)),
            "accuracy": float(accuracy_score(truth, prediction)),
            "macro_f1": float(
                f1_score(
                    truth,
                    prediction,
                    labels=indices,
                    average="macro",
                    zero_division=0,
                )
            ),
        }
    )
    for index, label in enumerate(labels):
        rows.append(
            {
                "record_type": "class_metric",
                "dataset": dataset,
                "model": model,
                "class": label,
                "support": int(support[index]),
                "class_share": float(support[index] / max(len(truth), 1)),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
        )
    matrix = confusion_matrix(truth, prediction, labels=indices)
    for true_index, true_label in enumerate(labels):
        denominator = max(int(matrix[true_index].sum()), 1)
        for predicted_index, predicted_label in enumerate(labels):
            rows.append(
                {
                    "record_type": "confusion",
                    "dataset": dataset,
                    "model": model,
                    "true_class": true_label,
                    "predicted_class": predicted_label,
                    "count": int(matrix[true_index, predicted_index]),
                    "row_normalized": float(
                        matrix[true_index, predicted_index] / denominator
                    ),
                }
            )


def run_classification_diagnostics(
    sasrec_predictions: pd.DataFrame, staging: Path
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    powerwash = pd.read_parquet(
        RESULTS / "strengthened_ablation_predictions.parquet"
    )
    powerwash_probability_columns = [
        f"probability_{label}" for label in ibd.LABELS
    ]
    for configuration in ["D", "Full IBD-OWM"]:
        selected = powerwash[powerwash["configuration"].eq(configuration)]
        ensemble = selected.groupby("row_index", sort=True).agg(
            {
                "truth": "first",
                **{column: "mean" for column in powerwash_probability_columns},
            }
        )
        add_classification_records(
            rows,
            "PowerWash",
            configuration,
            ensemble["truth"].to_numpy(dtype=int),
            ensemble[powerwash_probability_columns].to_numpy(dtype=float),
            list(ibd.LABELS),
        )

    keys = ["pid", "code_module", "code_presentation", "week_index"]
    sasrec = sasrec_predictions[sasrec_predictions["seed"].eq("ensemble")].copy()
    if sasrec.duplicated(keys).any():
        raise AssertionError("SASRec ensemble keys are not unique.")
    sasrec = sasrec.set_index(keys).sort_index()
    oulad_mapping = {label: index for index, label in enumerate(cross.ACTION_LABELS)}
    oulad_truth = sasrec["action"].map(oulad_mapping).to_numpy(dtype=int)
    oulad_probability_columns = [
        f"probability_{label}" for label in cross.ACTION_LABELS
    ]
    add_classification_records(
        rows,
        "OULAD",
        "SASRec-style",
        oulad_truth,
        sasrec[oulad_probability_columns].to_numpy(dtype=float),
        list(cross.ACTION_LABELS),
    )
    existing = pd.read_parquet(
        RESULTS / "cross_dataset_validation_predictions.parquet"
    )
    existing = existing[existing["evaluation"].eq("student_disjoint")]
    for configuration in ["D", "Full IBD-OWM"]:
        selected = existing[existing["configuration"].eq(configuration)].copy()
        if selected.duplicated(keys).any():
            raise AssertionError(f"Duplicate OULAD keys for {configuration}.")
        selected = selected.set_index(keys).loc[sasrec.index]
        selected_truth = selected["action"].map(oulad_mapping).to_numpy(dtype=int)
        if not np.array_equal(selected_truth, oulad_truth):
            raise AssertionError(f"OULAD truth misalignment for {configuration}.")
        add_classification_records(
            rows,
            "OULAD",
            configuration,
            oulad_truth,
            selected[oulad_probability_columns].to_numpy(dtype=float),
            list(cross.ACTION_LABELS),
        )
    output = pd.DataFrame(rows)
    output.to_csv(staging / f"{PREFIX}_classification.csv", index=False)
    return output


def subgroup_metrics(
    data: dict[str, Any],
    global_indices: np.ndarray,
    local_mask: np.ndarray,
    output: dict[str, np.ndarray],
) -> dict[str, float]:
    selected = np.flatnonzero(local_mask)
    if not len(selected):
        raise ValueError("Cannot evaluate an empty subgroup.")
    global_rows = global_indices[selected]
    truth = data["y"][global_rows]
    decision = output["decision"][selected]
    prediction = decision.argmax(axis=1)
    bundle = data["bundle"]
    orientation_mask = bundle.intention_mask[global_rows]
    belief_mask = bundle.belief_mask[global_rows]
    world_mask = bundle.world_mask[global_rows]
    governance_mask = bundle.governance_mask[global_rows]

    metrics: dict[str, float] = {
        "rows": float(len(selected)),
        "players": float(data["frame"].iloc[global_rows]["pid"].nunique()),
        "action_accuracy": float(accuracy_score(truth, prediction)),
        "action_macro_f1": float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(len(ibd.LABELS)),
                average="macro",
                zero_division=0,
            )
        ),
        "orientation_support": float(np.sum(orientation_mask)),
        "belief_support": float(np.sum(belief_mask.all(axis=1))),
        "owm_support": float(np.sum(world_mask.all(axis=1))),
        "governance_support": float(np.sum(governance_mask.all(axis=1))),
    }
    if orientation_mask.any():
        metrics["orientation_macro_f1"] = float(
            f1_score(
                bundle.intention_target[global_rows][orientation_mask],
                output["intention"][selected][orientation_mask].argmax(axis=1),
                labels=np.arange(5),
                average="macro",
                zero_division=0,
            )
        )
    else:
        metrics["orientation_macro_f1"] = float("nan")
    for name, prediction_key, target, mask in [
        ("belief_rmse", "belief", bundle.belief_target, belief_mask),
        ("owm_rmse", "world", bundle.world_target, world_mask),
        (
            "governance_rmse",
            "governance",
            bundle.governance_target,
            governance_mask,
        ),
    ]:
        if mask.any():
            residual = output[prediction_key][selected][mask] - target[global_rows][mask]
            metrics[name] = float(np.sqrt(np.mean(residual**2)))
        else:
            metrics[name] = float("nan")
    return metrics


def run_subgroup_audit(
    data: dict[str, Any], args: argparse.Namespace, staging: Path
) -> pd.DataFrame:
    test = np.asarray(data["split"].test, dtype=np.int64)
    accumulated: dict[str, list[np.ndarray]] = {
        key: []
        for key in ["decision", "intention", "belief", "world", "governance"]
    }
    checkpoint_directory = RESULTS / "strengthened_checkpoints"
    for seed in POWERWASH_SEEDS[: args.single_task_seeds]:
        checkpoint = checkpoint_directory / f"Full_{seed}.pt"
        model, candidate, _ = architecture.load_strengthened_checkpoint(
            checkpoint, data["bundle"].input_matrix.shape[1], data["device"]
        )
        predicted = architecture.predict_outputs(model, test, candidate, data)
        for key in accumulated:
            accumulated[key].append(predicted[key])
        del model
        if data["device"].type == "cuda":
            torch.cuda.empty_cache()
    ensemble = {
        key: np.mean(values, axis=0) for key, values in accumulated.items()
    }
    test_frame = data["frame"].iloc[test]
    lengths = np.asarray(data["sequence_index"].lengths[test], dtype=int)
    progress = pd.to_numeric(
        test_frame["task_progress"], errors="coerce"
    ).to_numpy(dtype=float)
    playtime = pd.to_numeric(
        test_frame["playtime_min"], errors="coerce"
    ).to_numpy(dtype=float)
    psychological = pd.to_numeric(
        test_frame["psychological_score"], errors="coerce"
    ).to_numpy(dtype=float)
    strata: list[tuple[str, str, str, np.ndarray]] = [
        ("overall", "all", "All held-out rows", np.ones(len(test), dtype=bool)),
        ("history", "short", "Observed history length <=2", lengths <= 2),
        (
            "history",
            "medium",
            "Observed history length 3--5",
            (lengths >= 3) & (lengths <= 5),
        ),
        ("history", "long", "Observed history length >=6", lengths >= 6),
        (
            "progress",
            "early",
            "Task progress <0.33",
            np.isfinite(progress) & (progress < 0.33),
        ),
        (
            "progress",
            "middle",
            "Task progress 0.33--0.67",
            np.isfinite(progress) & (progress >= 0.33) & (progress < 0.67),
        ),
        (
            "progress",
            "late",
            "Task progress >=0.67",
            np.isfinite(progress) & (progress >= 0.67),
        ),
        (
            "playtime",
            "under_60",
            "Playtime <60 min",
            np.isfinite(playtime) & (playtime < 60.0),
        ),
        (
            "playtime",
            "60_to_120",
            "Playtime 60--120 min",
            np.isfinite(playtime) & (playtime >= 60.0) & (playtime <= 120.0),
        ),
        (
            "playtime",
            "over_120",
            "Playtime >120 min",
            np.isfinite(playtime) & (playtime > 120.0),
        ),
        (
            "psychology",
            "observed",
            "Current psychological report observed",
            np.isfinite(psychological),
        ),
        (
            "psychology",
            "missing",
            "Current psychological report missing",
            ~np.isfinite(psychological),
        ),
    ]
    records: list[dict[str, Any]] = []
    for family, stratum, definition, mask in strata:
        if not mask.any():
            continue
        records.append(
            {
                "family": family,
                "stratum": stratum,
                "definition": definition,
                **subgroup_metrics(data, test, mask, ensemble),
            }
        )
    output = pd.DataFrame(records)
    overall = output[output["family"].eq("overall")].iloc[0]
    output["action_accuracy_gap"] = (
        output["action_accuracy"] - float(overall["action_accuracy"])
    )
    quality_columns: list[str] = []
    for endpoint, metric, direction in [
        ("orientation", "orientation_macro_f1", "higher"),
        ("belief", "belief_rmse", "lower"),
        ("owm", "owm_rmse", "lower"),
        ("governance", "governance_rmse", "lower"),
    ]:
        column = f"{endpoint}_quality_vs_overall"
        quality_columns.append(column)
        if direction == "higher":
            output[column] = output[metric] / max(float(overall[metric]), 1e-12)
        else:
            output[column] = float(overall[metric]) / output[metric].clip(lower=1e-12)
    output["worst_module_quality_vs_overall"] = output[quality_columns].min(axis=1)
    output["worst_module"] = output[quality_columns].idxmin(axis=1).str.replace(
        "_quality_vs_overall", "", regex=False
    )
    support_columns = [
        "orientation_support",
        "belief_support",
        "owm_support",
        "governance_support",
    ]
    eligible = output[
        ~output["family"].eq("overall")
        & output["rows"].ge(100)
        & output[support_columns].min(axis=1).ge(100)
        & output["action_accuracy_gap"].abs().le(0.02)
    ]
    if eligible.empty:
        eligible = output[
            ~output["family"].eq("overall")
            & output["rows"].ge(100)
            & output["action_accuracy_gap"].abs().le(0.03)
        ]
    output["selected_audit_case"] = False
    if not eligible.empty:
        selected_index = eligible.sort_values(
            ["worst_module_quality_vs_overall", "rows"], ascending=[True, False]
        ).index[0]
        output.loc[selected_index, "selected_audit_case"] = True
    output.to_csv(staging / f"{PREFIX}_subgroups.csv", index=False)
    return output


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def run_goal_multiplicity(staging: Path) -> pd.DataFrame:
    source = pd.read_csv(RESULTS / "goal_validation_results.csv")
    controls = source[~source["condition"].eq("semantic_goal_supervised")].copy()
    controls = controls[
        [
            "condition",
            "display_name",
            "goal_minus_control_far_probe_slot_macro_f1",
            "far_probe_seed_difference_std",
            "far_probe_seed_sign_flip_p_value",
        ]
    ]
    controls["holm_adjusted_p_value"] = holm_adjust(
        controls["far_probe_seed_sign_flip_p_value"].to_numpy(dtype=float)
    )
    controls["significant_after_holm_0_05"] = controls[
        "holm_adjusted_p_value"
    ].le(0.05)
    controls["multiplicity_family"] = (
        "Six prespecified semantic-Goal versus capacity-matched-control far-horizon probes"
    )
    controls["exact_two_sided_p_floor"] = 2.0 / (2.0**10)
    controls.to_csv(staging / f"{PREFIX}_goal_multiplicity.csv", index=False)
    return controls


def run_noninferiority_precision(staging: Path) -> pd.DataFrame:
    external = pd.read_csv(RESULTS / "external_baselines_significance.csv")
    selected = external[
        external["reference"].eq("Full IBD-OWM")
        & external["metric"].eq("macro_f1")
    ].copy()
    output = pd.DataFrame(
        {
            "dataset": "PowerWash",
            "comparison": "Full IBD-OWM minus " + selected["external_baseline"],
            "metric": "macro_f1",
            "estimate": selected["hierarchical_delta"],
            "ci95_low": selected["hierarchical_ci_low"],
            "ci95_high": selected["hierarchical_ci_high"],
            "ci95_half_width": (
                selected["hierarchical_ci_high"]
                - selected["hierarchical_ci_low"]
            )
            / 2.0,
            "noninferiority_margin": selected["noninferiority_margin"],
            "noninferior": selected["noninferior_at_1pp"],
        }
    )
    ablation = pd.read_csv(RESULTS / "strengthened_ablation_significance.csv")
    full_vs_d = ablation[
        ablation["previous"].eq("D")
        & ablation["current"].eq("Full IBD-OWM")
        & ablation["metric"].eq("test_macro_f1")
    ].iloc[0]
    output = pd.concat(
        [
            output,
            pd.DataFrame(
                [
                    {
                        "dataset": "PowerWash",
                        "comparison": "Full IBD-OWM minus D",
                        "metric": "macro_f1",
                        "estimate": full_vs_d["hierarchical_delta"],
                        "ci95_low": full_vs_d["hierarchical_ci_low"],
                        "ci95_high": full_vs_d["hierarchical_ci_high"],
                        "ci95_half_width": (
                            full_vs_d["hierarchical_ci_high"]
                            - full_vs_d["hierarchical_ci_low"]
                        )
                        / 2.0,
                        "noninferiority_margin": -0.01,
                        "noninferior": bool(full_vs_d["hierarchical_ci_low"] > -0.01),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    output.to_csv(staging / f"{PREFIX}_noninferiority.csv", index=False)
    return output


def add_panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.13,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
    )


def make_figure(
    single_task: pd.DataFrame,
    continual: pd.DataFrame,
    subgroups: pd.DataFrame,
    oulad: pd.DataFrame,
    staging: Path,
) -> None:
    palette = {
        "neutral": "#7C8797",
        "decision": "#4C78A8",
        "full": "#D45B5B",
        "signal": "#2A9D8F",
        "accent": "#E3A64A",
        "dark": "#2F3542",
    }
    fig, axes = plt.subplots(3, 2, figsize=(7.15, 6.55), constrained_layout=True)

    ablation = pd.read_csv(RESULTS / "strengthened_ablation_results.csv")
    names = ["D", "B+D", "I+B+D", "I+B+D+OWM", "Full IBD-OWM", "HGB"]
    ablation = ablation.set_index("configuration").loc[names].reset_index()
    colors = [palette["decision"]] + [palette["neutral"]] * 3 + [palette["full"], palette["dark"]]
    axes[0, 0].bar(
        np.arange(len(ablation)),
        ablation["test_macro_f1_mean"],
        yerr=ablation["test_macro_f1_std"],
        color=colors,
        width=0.72,
        capsize=2,
    )
    axes[0, 0].set_ylim(0.59, 0.63)
    axes[0, 0].set_ylabel("Test Macro-F1")
    axes[0, 0].set_xticks(np.arange(len(names)), ["D", "B+D", "I+B+D", "+OWM", "Full", "HGB"], rotation=22, ha="right")
    axes[0, 0].set_title("Controlled action prediction (truncated axis)")
    add_panel_label(axes[0, 0], "A")

    hgb = pd.read_csv(RESULTS / "hgb_prior_fairness_results.csv")
    hgb = hgb.set_index("condition_id")
    groups = ["D", "Full"]
    no_prior = [hgb.loc["D_no_hgb", "test_macro_f1_mean"], hgb.loc["Full_no_hgb", "test_macro_f1_mean"]]
    both = [hgb.loc["D_hgb_both", "test_macro_f1_mean"], hgb.loc["Full_hgb_both", "test_macro_f1_mean"]]
    x = np.arange(2)
    axes[0, 1].bar(x - 0.18, no_prior, 0.36, color=palette["neutral"], label="No HGB prior")
    axes[0, 1].bar(x + 0.18, both, 0.36, color=palette["accent"], label="HGB fusion + residual")
    axes[0, 1].set_ylim(0.59, 0.63)
    axes[0, 1].set_xticks(x, groups)
    axes[0, 1].set_ylabel("Test Macro-F1")
    axes[0, 1].set_title("Attribution of the HGB prior (truncated axis)")
    axes[0, 1].legend(fontsize=6.2, loc="upper left")
    add_panel_label(axes[0, 1], "B")

    task_order = ["I", "B", "OWM", "G"]
    retention = single_task.groupby("task")["joint_retention_ratio"].agg(["mean", "std"]).loc[task_order]
    axes[1, 0].bar(
        np.arange(4),
        retention["mean"],
        yerr=retention["std"],
        color=[palette["signal"], palette["decision"], palette["accent"], palette["full"]],
        capsize=2,
        width=0.66,
    )
    axes[1, 0].axhline(1.0, color=palette["dark"], linewidth=0.8, linestyle="--")
    axes[1, 0].set_xticks(np.arange(4), ["Orientation", "Belief", "OWM", "Risk"])
    axes[1, 0].set_ylabel("Joint / single-task quality")
    axes[1, 0].set_title("Same-capacity single-task ceilings")
    add_panel_label(axes[1, 0], "C")

    selected = subgroups[subgroups["selected_audit_case"]]
    if selected.empty:
        selected = subgroups[subgroups["family"].eq("overall")]
    selected = selected.iloc[0]
    audit_values = [
        1.0 + selected["action_accuracy_gap"] / max(subgroups.loc[subgroups["family"].eq("overall"), "action_accuracy"].iloc[0], 1e-12),
        selected["orientation_quality_vs_overall"],
        selected["belief_quality_vs_overall"],
        selected["owm_quality_vs_overall"],
        selected["governance_quality_vs_overall"],
    ]
    axes[1, 1].bar(
        np.arange(5),
        audit_values,
        color=[palette["decision"], palette["signal"], palette["decision"], palette["accent"], palette["full"]],
        width=0.66,
    )
    axes[1, 1].axhline(1.0, color=palette["dark"], linewidth=0.8, linestyle="--")
    axes[1, 1].set_xticks(np.arange(5), ["Action", "Orientation", "Belief", "OWM", "Risk"], rotation=18, ha="right")
    axes[1, 1].set_ylabel("Quality relative to all test rows")
    axes[1, 1].set_title(f"Audit case: {selected['definition']}")
    add_panel_label(axes[1, 1], "D")

    heldout = continual[continual["scope"].eq("heldout_test")].copy()
    endpoint_specs = [
        ("macro_f1", "higher"),
        ("intention_macro_f1", "higher"),
        ("belief_rmse", "lower"),
        ("owm_rmse", "lower"),
        ("governance_rmse", "lower"),
    ]
    quality_rows: list[dict[str, Any]] = []
    for (strategy, seed), group in heldout.groupby(["strategy", "seed"]):
        group = group.sort_values("block")
        baseline = group.iloc[0]
        for _, row in group.iterrows():
            qualities = []
            for metric, direction in endpoint_specs:
                if direction == "higher":
                    qualities.append(row[metric] / max(baseline[metric], 1e-12))
                else:
                    qualities.append(baseline[metric] / max(row[metric], 1e-12))
            quality_rows.append(
                {
                    "strategy": strategy,
                    "seed": seed,
                    "block": row["block"],
                    "functional_retention": float(np.mean(qualities)),
                }
            )
    quality = pd.DataFrame(quality_rows)
    strategy_colors = {"frozen": palette["neutral"], "naive": palette["full"], "replay": palette["signal"]}
    terminal_points: dict[str, tuple[float, float]] = {}
    for strategy in ["frozen", "naive", "replay"]:
        grouped = quality[quality["strategy"].eq(strategy)].groupby("block")["functional_retention"].agg(["mean", "std"])
        axes[2, 0].errorbar(
            grouped.index,
            grouped["mean"],
            yerr=grouped["std"].fillna(0),
            marker="o",
            markersize=3.5,
            linewidth=1.2,
            capsize=2,
            color=strategy_colors[strategy],
            label=strategy.capitalize(),
        )
        last_block = float(grouped.index.max())
        terminal_points[strategy] = (last_block, float(grouped.loc[last_block, "mean"]))
    axes[2, 0].axhline(1.0, color=palette["dark"], linewidth=0.7, linestyle="--")
    axes[2, 0].set_xlim(0.8, 5.75)
    label_offsets = {"frozen": (6, -6), "naive": (6, 0), "replay": (6, 0)}
    for strategy in ["frozen", "naive", "replay"]:
        last_block, last_value = terminal_points[strategy]
        axes[2, 0].annotate(
            strategy.capitalize(),
            xy=(last_block, last_value),
            xytext=label_offsets[strategy],
            textcoords="offset points",
            color=strategy_colors[strategy],
            fontsize=6.4,
            fontweight="bold",
            ha="left",
            va="top" if strategy == "frozen" else "center",
            clip_on=False,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
        )
    axes[2, 0].set_xlabel("Chronological arrival block")
    axes[2, 0].set_ylabel("Five-endpoint retention")
    axes[2, 0].set_title("Sequential supervised updates")
    add_panel_label(axes[2, 0], "E")

    cross_result = pd.read_csv(RESULTS / "cross_dataset_validation_results.csv")
    cross_result = cross_result.set_index("configuration")
    sasrec_ensemble = oulad[oulad["record_type"].eq("ensemble")].iloc[0]
    baselines = pd.read_csv(RESULTS / "cross_dataset_validation_baselines.csv")
    baselines = baselines[baselines["evaluation"].eq("student_disjoint")].set_index("baseline")
    oulad_names = ["D", "Full", "SASRec", "Persistence", "Markov"]
    oulad_values = [
        cross_result.loc["D", "ensemble_macro_f1"],
        cross_result.loc["Full IBD-OWM", "ensemble_macro_f1"],
        sasrec_ensemble["test_macro_f1"],
        baselines.loc["Persistence", "macro_f1"],
        baselines.loc["First-order Markov", "macro_f1"],
    ]
    axes[2, 1].bar(
        np.arange(len(oulad_names)),
        oulad_values,
        color=[palette["decision"], palette["full"], palette["signal"], palette["neutral"], palette["dark"]],
        width=0.68,
    )
    axes[2, 1].set_ylim(0.35, 0.66)
    axes[2, 1].set_xticks(np.arange(len(oulad_names)), oulad_names, rotation=18, ha="right")
    axes[2, 1].set_ylabel("Student-disjoint Macro-F1")
    axes[2, 1].set_title("Independent OULAD fitting")
    add_panel_label(axes[2, 1], "F")

    for axis in axes.flat:
        axis.tick_params(width=0.6, length=3)
        axis.grid(axis="y", color="#D9DEE5", linewidth=0.45, alpha=0.7)
        axis.set_axisbelow(True)
    for extension, kwargs in [
        ("pdf", {}),
        ("svg", {}),
        ("png", {"dpi": 600}),
    ]:
        fig.savefig(
            staging / f"{PREFIX}.{extension}",
            bbox_inches="tight",
            **kwargs,
        )
    plt.close(fig)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_report(
    single_task: pd.DataFrame,
    sensitivity: pd.DataFrame,
    continual: pd.DataFrame,
    subgroups: pd.DataFrame,
    goal: pd.DataFrame,
    oulad: pd.DataFrame,
    noninferiority: pd.DataFrame,
    args: argparse.Namespace,
    elapsed: float,
    staging: Path,
) -> None:
    single_summary = single_task.groupby("task").agg(
        single_task=("single_task_value", "mean"),
        joint_full=("joint_full_value", "mean"),
        retention=("joint_retention_ratio", "mean"),
    )
    sensitivity_summary = sensitivity.groupby("profile").agg(
        macro_f1=("test_macro_f1", "mean"),
        orientation_f1=("test_intention_macro_f1", "mean"),
        belief_rmse=("test_belief_rmse", "mean"),
        owm_rmse=("test_owm_rmse", "mean"),
        risk_rmse=("test_governance_rmse", "mean"),
    )
    selected = subgroups[subgroups["selected_audit_case"]]
    selected_text = (
        selected.iloc[0][
            [
                "definition",
                "rows",
                "action_accuracy_gap",
                "worst_module",
                "worst_module_quality_vs_overall",
            ]
        ].to_dict()
        if not selected.empty
        else {"selection": "No subgroup met the prespecified support and action-parity rules."}
    )
    replay_last = continual[
        continual["scope"].eq("heldout_test")
        & continual["block"].eq(continual["block"].max())
    ].groupby("strategy")[[
        "macro_f1",
        "intention_macro_f1",
        "belief_rmse",
        "owm_rmse",
        "governance_rmse",
        "update_seconds",
    ]].mean()
    sasrec = oulad[oulad["record_type"].eq("ensemble")].iloc[0]
    sasrec_parameter_count = sasrec.get("parameter_count", float("nan"))
    if pd.isna(sasrec_parameter_count):
        sasrec_parameter_count = oulad[
            oulad["record_type"].eq("tuning")
            & oulad["trial"].eq(sasrec["trial"])
        ]["parameter_count"].iloc[0]
    lines = [
        "# Functional diagnostics",
        "",
        "This experiment group addresses reviewer threats that cannot be answered by the staged ablation alone. It does not change the locked cohorts or canonical test labels.",
        "",
        "## Same-capacity single-task ceilings",
        "",
        single_summary.to_markdown(floatfmt=".6f"),
        "",
        "## Multi-task loss sensitivity",
        "",
        sensitivity_summary.to_markdown(floatfmt=".6f"),
        "",
        "The learned-uncertainty profile is a sensitivity analysis, not a replacement for the locked controlled-ablation weights.",
        "",
        "## Worked audit case",
        "",
        f"```json\n{json.dumps(selected_text, indent=2)}\n```",
        "",
        "All candidate strata are retained in the subgroup CSV. The displayed case is selected after fitting by a declared algorithm: at least 100 rows and 100 labels per functional endpoint, absolute action-accuracy deviation no more than 0.02, then minimum worst-endpoint quality relative to the complete test set.",
        "",
        "## Sequential entity arrival",
        "",
        replay_last.to_markdown(floatfmt=".6f"),
        "",
        "Players are ordered by first timestamp, partitioned into chronological arrival blocks, and split by entity into update and probe subsets. Labels for a block become available only for the subsequent supervised update. Frozen, naive, and reservoir-replay updates start from the same initial checkpoint and use no HGB prior, which prevents future-stream information from entering through a refitted tree.",
        "",
        "## OULAD SASRec-style comparator",
        "",
        f"Selected trial={int(sasrec['trial'])}; parameters={int(sasrec_parameter_count)}; ensemble accuracy={sasrec['test_accuracy']:.6f}; ensemble Macro-F1={sasrec['test_macro_f1']:.6f}.",
        "",
        "The comparator is a causal self-attention next-activity model inspired by SASRec and implemented in PyTorch under the same student split, future-free input panel, parameter cap, epoch cap, tuning trials, and evaluation seeds. It is not represented as the authors' official SASRec repository.",
        "",
        "## Multiplicity and precision",
        "",
        goal[["display_name", "goal_minus_control_far_probe_slot_macro_f1", "far_probe_seed_sign_flip_p_value", "holm_adjusted_p_value"]].to_markdown(index=False, floatfmt=".6f"),
        "",
        noninferiority.to_markdown(index=False, floatfmt=".6f"),
        "",
        "With ten paired seeds, the minimum attainable two-sided exact sign-flip p-value is 2/2^10 = 0.001953; values at that floor are reported as exact finite-sample values, not as p<0.001.",
        "",
        "## Figure contract",
        "",
        "- Core conclusion: explicit decomposition is useful only to the extent that jointly trained heads approach same-capacity single-task ceilings, expose failures hidden by aggregate Decision accuracy, and retain their endpoints under sequential updates.",
        "- Evidence chain: controlled action parity; HGB attribution; single-task ceilings; worked subgroup audit; chronological updates; independent OULAD sequence comparator.",
        "- Archetype: six-panel quantitative grid.",
        "- Exports: editable PDF/SVG plus 600-dpi PNG and source CSVs.",
        "- Claim boundaries: no psychological-construct identification, causal intervention effect, universal predictive superiority, or cross-domain zero-shot transfer is inferred.",
        "",
        f"Runtime: {elapsed:.1f} s; smoke={args.smoke}; device={args.device}.",
    ]
    (staging / f"{PREFIX}_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if args.plot_only:
        RESULTS.mkdir(parents=True, exist_ok=True)
        staging = RESULTS / f".{PREFIX}_staging"
        clean_staging(staging)
        required = {
            "single_task": RESULTS / f"{PREFIX}_single_task.csv",
            "continual": RESULTS / f"{PREFIX}_continual.csv",
            "subgroups": RESULTS / f"{PREFIX}_subgroups.csv",
            "oulad": RESULTS / f"{PREFIX}_oulad.csv",
        }
        missing = [path for path in required.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Canonical diagnostic tables are missing: {missing}")
        make_figure(
            pd.read_csv(required["single_task"]),
            pd.read_csv(required["continual"]),
            pd.read_csv(required["subgroups"]),
            pd.read_csv(required["oulad"]),
            staging,
        )
        for extension in ("pdf", "svg", "png"):
            source = staging / f"{PREFIX}.{extension}"
            source.replace(RESULTS / source.name)
        staging.rmdir()
        print(f"[plot-only] {RESULTS / f'{PREFIX}.pdf'}")
        return
    if args.smoke:
        args.epochs = min(args.epochs, 4)
        args.evaluation_interval = 1
        args.patience = 1
        args.single_task_seeds = 1
        args.sensitivity_seeds = 1
        args.continual_seeds = 1
        args.continual_blocks = 3
        args.continual_update_epochs = 1
        args.oulad_seeds = 1
        args.oulad_tuning_trials = 2
        args.bootstrap_repetitions = 100
    RESULTS.mkdir(parents=True, exist_ok=True)
    staging = RESULTS / f".{PREFIX}_staging"
    clean_staging(staging)
    started = time.perf_counter()
    print("[data] loading locked PowerWash cohort", flush=True)
    data = architecture.load_data(powerwash_args(args))
    single_task = run_single_task(data, args, staging)
    sensitivity = run_loss_sensitivity(data, args, staging)
    continual = run_continual(data, args, staging)
    oulad, oulad_predictions = run_oulad_baseline(args, staging)
    classification = run_classification_diagnostics(oulad_predictions, staging)
    subgroups = run_subgroup_audit(data, args, staging)
    goal = run_goal_multiplicity(staging)
    noninferiority = run_noninferiority_precision(staging)
    make_figure(single_task, continual, subgroups, oulad, staging)
    elapsed = time.perf_counter() - started
    write_report(
        single_task,
        sensitivity,
        continual,
        subgroups,
        goal,
        oulad,
        noninferiority,
        args,
        elapsed,
        staging,
    )
    metadata = {
        "canonical": not args.smoke,
        "script": str(Path(__file__).resolve()),
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "device": str(data["device"]),
        "arguments": vars(args),
        "runtime_seconds": elapsed,
        "locked_candidate": asdict(frozen_candidate()),
        "split_sha256": hashlib.sha256(
            data["split"].train.tobytes()
            + data["split"].validation.tobytes()
            + data["split"].test.tobytes()
        ).hexdigest(),
        "result_rows": {
            "single_task": len(single_task),
            "loss_weights": len(sensitivity),
            "continual": len(continual),
            "oulad": len(oulad),
            "classification": len(classification),
            "subgroups": len(subgroups),
            "goal_multiplicity": len(goal),
            "noninferiority": len(noninferiority),
        },
        "claim_boundaries": [
            "The prospective orientation profile is a computational behavior-grounded proxy, not subjective intention.",
            "Governance rollouts are model-based counterfactual simulations, not causal intervention estimates.",
            "OULAD is independently fitted; it is not evidence of zero-shot transfer or universal generalization.",
            "The subgroup audit case is transparently selected after fitting and all candidate strata are disclosed.",
        ],
    }
    (staging / f"{PREFIX}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    publish(staging)
    print(
        f"[complete] functional diagnostics finished in {elapsed:.1f} seconds",
        flush=True,
    )


if __name__ == "__main__":
    main()
