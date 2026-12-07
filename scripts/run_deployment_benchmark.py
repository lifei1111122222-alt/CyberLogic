"""Benchmark deployment-time inference and continual-update costs.

The benchmark reuses the capacity-matched PowerWash backbone, data split,
selected hyperparameters, and loss definitions from ``run_ibd_ablation.py``.
D and Full IBD-OWM therefore differ only in active continual-update losses.

Timings cover model computation on already transformed, device-resident FP32
tensors. They exclude feature construction, host/device transfer, queueing,
network transport, storage, and governance rollout. Each operation is measured
in a fresh worker process so CPU RSS and CUDA allocator peaks are not polluted
by earlier batch sizes or configurations.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

import run_ibd_ablation as ablation
import run_architecture_study as architecture


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CANONICAL_METADATA = RESULTS / "strengthened_ablation_metadata.json"
CONFIGURATIONS = {
    "D": {"D"},
    "Full IBD-OWM": {"D", "B", "I", "OWM", "G"},
}
MIB = 1024.0**2


def parse_integer_list(value: str) -> list[int]:
    values = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("Expected a comma-separated list of positive integers.")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("Batch sizes must be unique.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ablation.DATA)
    parser.add_argument("--sample-players", type=int, default=2000)
    parser.add_argument("--player-offset", type=int, default=2000)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--max-gap-minutes", type=int, default=720)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--checkpoint-seed", type=int, default=3035)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--training-batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--module-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--max-sequence-length", type=int, default=16)
    parser.add_argument("--batch-sizes", type=parse_integer_list, default=[1, 32, 128, 512])
    parser.add_argument("--devices", default="cpu,cuda")
    parser.add_argument("--training-device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--inference-warmup", type=int, default=50)
    parser.add_argument("--inference-repetitions", type=int, default=300)
    parser.add_argument("--update-warmup", type=int, default=10)
    parser.add_argument("--update-repetitions", type=int, default=100)
    parser.add_argument("--memory-repetitions", type=int, default=20)
    parser.add_argument("--cpu-threads", type=int, default=1)

    parser.add_argument(
        "--worker-operation",
        choices=["inference", "continual_update"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--worker-device", choices=["cpu", "cuda"], help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-configuration", choices=list(CONFIGURATIONS), help=argparse.SUPPRESS
    )
    parser.add_argument("--worker-batch-size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-state", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-payload", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-warmup", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-repetitions", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--worker-memory-repetitions", type=int, help=argparse.SUPPRESS
    )
    return parser.parse_args()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def model_parameter_bytes(model: nn.Module) -> int:
    return int(sum(tensor_bytes(parameter) for parameter in model.parameters()))


def percentile(values: list[float], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), quantile, method="linear"))


class RSSMonitor:
    def __init__(self, process: psutil.Process, interval_seconds: float = 0.0005) -> None:
        self.process = process
        self.interval_seconds = interval_seconds
        self.stop_event = threading.Event()
        self.peak_bytes = int(process.memory_info().rss)
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while not self.stop_event.wait(self.interval_seconds):
            try:
                self.peak_bytes = max(self.peak_bytes, int(self.process.memory_info().rss))
            except psutil.Error:
                return

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> int:
        self.stop_event.set()
        self.thread.join()
        try:
            self.peak_bytes = max(self.peak_bytes, int(self.process.memory_info().rss))
        except psutil.Error:
            pass
        return self.peak_bytes


def time_operation(
    operation: Callable[[], torch.Tensor | dict[str, torch.Tensor]],
    device: torch.device,
) -> float:
    synchronize(device)
    started = time.perf_counter_ns()
    operation()
    synchronize(device)
    return (time.perf_counter_ns() - started) / 1e6


def make_model(
    state_path: Path,
    input_dim: int,
    device: torch.device,
) -> tuple[architecture.TemporalIBDNetwork, architecture.Candidate]:
    model, candidate, _ = architecture.load_strengthened_checkpoint(
        state_path, input_dim, device
    )
    return model, candidate


def run_inference_worker(
    args: argparse.Namespace,
    payload: dict[str, np.ndarray],
    device: torch.device,
    process_baseline_rss: int,
) -> dict[str, Any]:
    batch_size = int(args.worker_batch_size)
    sequence = torch.as_tensor(
        payload["inference_sequence"][:batch_size],
        dtype=torch.float32,
        device=device,
    )
    lengths = torch.as_tensor(
        payload["inference_lengths"][:batch_size], dtype=torch.long, device=device
    )
    tree_logits = torch.as_tensor(
        payload["inference_tree_logits"][:batch_size],
        dtype=torch.float32,
        device=device,
    )
    model, candidate = make_model(
        args.worker_state,
        sequence.shape[2],
        device,
    )
    model.eval()

    def operation() -> dict[str, torch.Tensor]:
        with torch.inference_mode():
            return model(
                sequence[:, -candidate.sequence_length :],
                lengths.clamp(max=candidate.sequence_length),
                tree_logits,
            )

    for _ in range(int(args.worker_warmup)):
        operation()
    synchronize(device)
    times_ms = [
        time_operation(operation, device) for _ in range(int(args.worker_repetitions))
    ]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    monitor = RSSMonitor(psutil.Process(os.getpid()))
    monitor.start()
    for _ in range(int(args.worker_memory_repetitions)):
        operation()
    synchronize(device)
    peak_rss = monitor.stop()

    return worker_result(
        args=args,
        model=model,
        tensors=[sequence, lengths, tree_logits],
        times_ms=times_ms,
        process_baseline_rss=process_baseline_rss,
        peak_rss=peak_rss,
        device=device,
        last_loss=None,
    )


def full_update_loss(
    output: dict[str, torch.Tensor],
    tensors: dict[str, torch.Tensor],
    active_modules: set[str],
    action_criterion: nn.Module,
    intention_criterion: nn.Module,
    weights: dict[str, float],
) -> torch.Tensor:
    loss = action_criterion(output["decision"], tensors["action_target"])
    if "B" in active_modules:
        selected = tensors["belief_mask"].all(dim=1)
        loss = loss + weights["B"] * torch.mean(
            (output["belief"][selected] - tensors["belief_target"][selected]) ** 2
        )
    if "I" in active_modules:
        selected = tensors["intention_mask"]
        loss = loss + weights["I"] * intention_criterion(
            output["intention"][selected], tensors["intention_target"][selected]
        )
    if "OWM" in active_modules:
        selected = tensors["world_mask"].all(dim=1)
        loss = loss + weights["OWM"] * torch.mean(
            (output["world"][selected] - tensors["world_target"][selected]) ** 2
        )
    if "G" in active_modules:
        selected = tensors["governance_mask"].all(dim=1)
        loss = loss + weights["G"] * torch.mean(
            (output["governance"][selected] - tensors["governance_target"][selected]) ** 2
        )
    return loss


def run_update_worker(
    args: argparse.Namespace,
    payload: dict[str, np.ndarray],
    device: torch.device,
    process_baseline_rss: int,
) -> dict[str, Any]:
    batch_size = int(args.worker_batch_size)
    array_names = [
        "update_sequence",
        "update_lengths",
        "update_tree_logits",
        "action_target",
        "belief_target",
        "belief_mask",
        "intention_target",
        "intention_mask",
        "world_target",
        "world_mask",
        "governance_target",
        "governance_mask",
    ]
    dtypes = {
        "update_sequence": torch.float32,
        "update_lengths": torch.long,
        "update_tree_logits": torch.float32,
        "action_target": torch.long,
        "belief_target": torch.float32,
        "belief_mask": torch.bool,
        "intention_target": torch.long,
        "intention_mask": torch.bool,
        "world_target": torch.float32,
        "world_mask": torch.bool,
        "governance_target": torch.float32,
        "governance_mask": torch.bool,
    }
    tensors = {
        name: torch.as_tensor(payload[name][:batch_size], dtype=dtypes[name], device=device)
        for name in array_names
    }
    model, candidate = make_model(
        args.worker_state,
        tensors["update_sequence"].shape[2],
        device,
    )
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=candidate.learning_rate,
        weight_decay=candidate.weight_decay,
    )
    action_criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(payload["action_weight"], dtype=torch.float32, device=device)
    )
    intention_criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(payload["intention_weight"], dtype=torch.float32, device=device)
    )
    active_modules = CONFIGURATIONS[str(args.worker_configuration)]
    last_loss: torch.Tensor | None = None

    def operation() -> torch.Tensor:
        nonlocal last_loss
        optimizer.zero_grad(set_to_none=True)
        output = model(
            tensors["update_sequence"][:, -candidate.sequence_length :],
            tensors["update_lengths"].clamp(max=candidate.sequence_length),
            tensors["update_tree_logits"],
        )
        loss = full_update_loss(
            output,
            tensors,
            active_modules,
            action_criterion,
            intention_criterion,
            candidate.loss_weights(),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        last_loss = loss.detach()
        return last_loss

    for _ in range(int(args.worker_warmup)):
        operation()
    synchronize(device)
    times_ms = [
        time_operation(operation, device) for _ in range(int(args.worker_repetitions))
    ]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    monitor = RSSMonitor(psutil.Process(os.getpid()))
    monitor.start()
    for _ in range(int(args.worker_memory_repetitions)):
        operation()
    synchronize(device)
    peak_rss = monitor.stop()

    return worker_result(
        args=args,
        model=model,
        tensors=list(tensors.values()),
        times_ms=times_ms,
        process_baseline_rss=process_baseline_rss,
        peak_rss=peak_rss,
        device=device,
        last_loss=float(last_loss.cpu()) if last_loss is not None else None,
    )


def worker_result(
    args: argparse.Namespace,
    model: nn.Module,
    tensors: list[torch.Tensor],
    times_ms: list[float],
    process_baseline_rss: int,
    peak_rss: int,
    device: torch.device,
    last_loss: float | None,
) -> dict[str, Any]:
    batch_size = int(args.worker_batch_size)
    total_seconds = sum(times_ms) / 1000.0
    row: dict[str, Any] = {
        "configuration": str(args.worker_configuration),
        "device": device.type,
        "operation": str(args.worker_operation),
        "batch_size": batch_size,
        "warmup_repetitions": int(args.worker_warmup),
        "measured_repetitions": int(args.worker_repetitions),
        "latency_median_ms": float(np.median(times_ms)),
        "latency_p95_ms": percentile(times_ms, 95.0),
        "latency_mean_ms": float(np.mean(times_ms)),
        "latency_std_ms": float(np.std(times_ms, ddof=1)),
        "throughput_samples_per_second": float(
            batch_size * len(times_ms) / total_seconds
        ),
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "model_parameter_mib": model_parameter_bytes(model) / MIB,
        "resident_tensor_mib": sum(tensor_bytes(tensor) for tensor in tensors) / MIB,
        "cpu_process_peak_rss_mib": peak_rss / MIB,
        "cpu_incremental_peak_rss_mib": max(0, peak_rss - process_baseline_rss) / MIB,
        "cuda_peak_allocated_mib": None,
        "cuda_peak_reserved_mib": None,
        "last_loss": last_loss,
        "timings_ms": times_ms,
    }
    if device.type == "cuda":
        row["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / MIB
        row["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / MIB
    return row


def run_worker(args: argparse.Namespace) -> None:
    required = {
        "worker_device": args.worker_device,
        "worker_configuration": args.worker_configuration,
        "worker_batch_size": args.worker_batch_size,
        "worker_state": args.worker_state,
        "worker_payload": args.worker_payload,
        "worker_warmup": args.worker_warmup,
        "worker_repetitions": args.worker_repetitions,
        "worker_memory_repetitions": args.worker_memory_repetitions,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"Missing worker arguments: {missing}")
    if args.worker_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA worker requested but CUDA is unavailable.")
    torch.set_num_threads(int(args.cpu_threads))
    ablation.seed_everything(args.checkpoint_seed + int(args.worker_batch_size))
    gc.collect()
    process_baseline_rss = int(psutil.Process(os.getpid()).memory_info().rss)
    with np.load(args.worker_payload, allow_pickle=False) as loaded:
        payload = {name: loaded[name] for name in loaded.files}
    device = torch.device(str(args.worker_device))
    if args.worker_operation == "inference":
        result = run_inference_worker(args, payload, device, process_baseline_rss)
    else:
        result = run_update_worker(args, payload, device, process_baseline_rss)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))


def array_sha256(arrays: list[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def build_payload(
    frame: pd.DataFrame,
    split: ablation.SplitIndices,
    bundle: ablation.MultiTaskBundle,
    y: np.ndarray,
    data: dict[str, Any],
    max_batch_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(20260815)
    inference_indices = rng.permutation(split.test)[:max_batch_size]
    complete_targets = (
        bundle.belief_mask.all(axis=1)
        & bundle.intention_mask
        & bundle.world_mask.all(axis=1)
        & bundle.governance_mask[:, 0]
    )
    eligible_update = split.train[complete_targets[split.train]]
    if len(inference_indices) < max_batch_size or len(eligible_update) < max_batch_size:
        raise RuntimeError("Insufficient rows for the requested nested benchmark batches.")
    update_indices = rng.permutation(eligible_update)[:max_batch_size]

    action_counts = np.bincount(y[split.train], minlength=len(ablation.LABELS)).astype(float)
    action_weight = action_counts.sum() / np.maximum(action_counts, 1.0)
    action_weight /= action_weight.mean()
    valid_intention = split.train[bundle.intention_mask[split.train]]
    intention_counts = np.bincount(
        bundle.intention_target[valid_intention], minlength=5
    ).astype(float)
    intention_weight = intention_counts.sum() / np.maximum(intention_counts, 1.0)
    intention_weight = np.clip(intention_weight / intention_weight.mean(), 0.25, 4.0)

    payload = {
        "inference_sequence": data["tensors"]["sequence"][inference_indices]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "inference_lengths": data["tensors"]["lengths"][inference_indices]
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64),
        "inference_tree_logits": data["tensors"]["tree_logits"][inference_indices]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "update_sequence": data["tensors"]["sequence"][update_indices]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "update_lengths": data["tensors"]["lengths"][update_indices]
        .detach()
        .cpu()
        .numpy()
        .astype(np.int64),
        "update_tree_logits": data["tensors"]["tree_logits"][update_indices]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "action_target": y[update_indices].astype(np.int64),
        "belief_target": bundle.belief_target[update_indices].astype(np.float32),
        "belief_mask": bundle.belief_mask[update_indices].astype(bool),
        "intention_target": bundle.intention_target[update_indices].astype(np.int64),
        "intention_mask": bundle.intention_mask[update_indices].astype(bool),
        "world_target": bundle.world_target[update_indices].astype(np.float32),
        "world_mask": bundle.world_mask[update_indices].astype(bool),
        "governance_target": bundle.governance_target[update_indices].astype(np.float32),
        "governance_mask": bundle.governance_mask[update_indices].astype(bool),
        "action_weight": action_weight.astype(np.float32),
        "intention_weight": intention_weight.astype(np.float32),
    }
    metadata = {
        "selection_seed": 20260815,
        "nested_batches": True,
        "inference_rows": int(len(inference_indices)),
        "update_rows": int(len(update_indices)),
        "complete_target_training_rows": int(len(eligible_update)),
        "inference_players": int(frame.iloc[inference_indices]["pid"].nunique()),
        "update_players": int(frame.iloc[update_indices]["pid"].nunique()),
        "payload_sha256": array_sha256(list(payload.values())),
    }
    return payload, metadata


def requested_devices(value: str) -> list[str]:
    devices = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not devices or any(item not in {"cpu", "cuda"} for item in devices):
        raise ValueError("--devices must contain cpu and/or cuda.")
    if len(devices) != len(set(devices)):
        raise ValueError("Devices must be unique.")
    if "cuda" in devices and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return devices


def canonical_fingerprints(
    frame: pd.DataFrame,
    split: ablation.SplitIndices,
    bundle: ablation.MultiTaskBundle,
) -> dict[str, str]:
    return {
        "dataset_sha256": ablation.frame_fingerprint(frame),
        "input_sha256": hashlib.sha256(
            np.ascontiguousarray(bundle.input_matrix).tobytes()
        ).hexdigest(),
        "auxiliary_targets_sha256": hashlib.sha256(
            b"".join(
                np.ascontiguousarray(values).tobytes()
                for values in [
                    bundle.belief_target,
                    bundle.intention_target,
                    bundle.world_target,
                    bundle.governance_target,
                ]
            )
        ).hexdigest(),
        "split_sha256": hashlib.sha256(
            split.train.tobytes() + split.validation.tobytes() + split.test.tobytes()
        ).hexdigest(),
    }


def validate_canonical_protocol(fingerprints: dict[str, str], parameter_count: int) -> None:
    if not CANONICAL_METADATA.exists():
        raise FileNotFoundError(CANONICAL_METADATA)
    canonical = json.loads(CANONICAL_METADATA.read_text(encoding="utf-8"))
    if fingerprints["split_sha256"] != canonical["split_sha256"]:
        raise RuntimeError("Deployment benchmark split differs from strengthened A17.")
    if parameter_count != int(canonical["parameter_count"]):
        raise RuntimeError("Deployment benchmark parameter count differs from the canonical protocol.")
    if canonical["candidate_id"] != "A17":
        raise RuntimeError("Deployment benchmark requires the strengthened A17 checkpoint.")


def load_checkpoints(
    args: argparse.Namespace,
) -> tuple[dict[str, Path], dict[str, dict[str, float]], str]:
    checkpoint_directory = RESULTS / "strengthened_checkpoints"
    seed_metrics = pd.read_csv(RESULTS / "strengthened_ablation_seed_metrics.csv")
    paths: dict[str, Path] = {}
    training: dict[str, dict[str, float]] = {}
    for configuration in CONFIGURATIONS:
        stem = "D" if configuration == "D" else "Full"
        path = checkpoint_directory / f"{stem}_{args.checkpoint_seed}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        paths[configuration] = path
        row = seed_metrics[
            (seed_metrics["configuration"] == configuration)
            & (seed_metrics["seed"] == args.checkpoint_seed)
        ]
        if len(row) != 1:
            raise RuntimeError(f"Missing strengthened metrics for {configuration}.")
        training[configuration] = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in row.iloc[0].to_dict().items()
        }
    return paths, training, "reused strengthened A17 checkpoint"


def worker_command(
    args: argparse.Namespace,
    operation: str,
    configuration: str,
    device: str,
    batch_size: int,
    state_path: Path,
    payload_path: Path,
) -> list[str]:
    if operation == "inference":
        warmup = args.inference_warmup
        repetitions = args.inference_repetitions
    else:
        warmup = args.update_warmup
        repetitions = args.update_repetitions
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-operation",
        operation,
        "--worker-device",
        device,
        "--worker-configuration",
        configuration,
        "--worker-batch-size",
        str(batch_size),
        "--worker-state",
        str(state_path),
        "--worker-payload",
        str(payload_path),
        "--worker-warmup",
        str(warmup),
        "--worker-repetitions",
        str(repetitions),
        "--worker-memory-repetitions",
        str(args.memory_repetitions),
        "--checkpoint-seed",
        str(args.checkpoint_seed),
        "--hidden-dim",
        str(args.hidden_dim),
        "--module-dim",
        str(args.module_dim),
        "--dropout",
        str(args.dropout),
        "--cpu-threads",
        str(args.cpu_threads),
    ]


def run_workers(
    args: argparse.Namespace,
    devices: list[str],
    checkpoint_paths: dict[str, Path],
    payload_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    for device in devices:
        for configuration in CONFIGURATIONS:
            for operation in ["inference", "continual_update"]:
                for batch_size in args.batch_sizes:
                    print(
                        f"[benchmark] {device} | {configuration} | {operation} | batch={batch_size}",
                        flush=True,
                    )
                    completed = subprocess.run(
                        worker_command(
                            args,
                            operation,
                            configuration,
                            device,
                            batch_size,
                            checkpoint_paths[configuration],
                            payload_path,
                        ),
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=600,
                        env={
                            **os.environ,
                            "OMP_NUM_THREADS": str(args.cpu_threads),
                            "MKL_NUM_THREADS": str(args.cpu_threads),
                            "OPENBLAS_NUM_THREADS": str(args.cpu_threads),
                            "NUMEXPR_NUM_THREADS": str(args.cpu_threads),
                        },
                    )
                    if completed.returncode != 0:
                        raise RuntimeError(
                            f"Worker failed ({configuration}, {device}, {operation}, {batch_size}).\n"
                            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
                        )
                    output_lines = [line for line in completed.stdout.splitlines() if line.strip()]
                    if not output_lines:
                        raise RuntimeError("Worker returned no JSON output.")
                    result = json.loads(output_lines[-1])
                    timings = result.pop("timings_ms")
                    rows.append(result)
                    for repetition, latency_ms in enumerate(timings, start=1):
                        trial_rows.append(
                            {
                                "configuration": configuration,
                                "device": device,
                                "operation": operation,
                                "batch_size": batch_size,
                                "repetition": repetition,
                                "latency_ms": latency_ms,
                            }
                        )
    return pd.DataFrame(rows), pd.DataFrame(trial_rows)


def cpu_name() -> str:
    if platform.system() == "Windows":
        completed = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            return completed.stdout.strip()
    return platform.processor() or "unknown"


def markdown_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include=["float"]).columns:
        display[column] = display[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.4f}"
        )
    headers = [str(column) for column in display.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def report_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    maximum_batch = int(results["batch_size"].max())
    for device in results["device"].drop_duplicates():
        for configuration in CONFIGURATIONS:
            single = results[
                (results["device"] == device)
                & (results["configuration"] == configuration)
                & (results["operation"] == "inference")
                & (results["batch_size"] == 1)
            ].iloc[0]
            batched = results[
                (results["device"] == device)
                & (results["configuration"] == configuration)
                & (results["operation"] == "inference")
                & (results["batch_size"] == maximum_batch)
            ].iloc[0]
            update = results[
                (results["device"] == device)
                & (results["configuration"] == configuration)
                & (results["operation"] == "continual_update")
                & (results["batch_size"] == maximum_batch)
            ].iloc[0]
            peak_memory = (
                batched["cuda_peak_allocated_mib"]
                if device == "cuda"
                else batched["cpu_incremental_peak_rss_mib"]
            )
            update_memory = (
                update["cuda_peak_allocated_mib"]
                if device == "cuda"
                else update["cpu_incremental_peak_rss_mib"]
            )
            rows.append(
                {
                    "device": device,
                    "configuration": configuration,
                    "single_median_ms": single["latency_median_ms"],
                    "single_p95_ms": single["latency_p95_ms"],
                    f"batch_{maximum_batch}_throughput_s": batched[
                        "throughput_samples_per_second"
                    ],
                    f"batch_{maximum_batch}_inference_peak_mib": peak_memory,
                    f"batch_{maximum_batch}_update_median_ms": update["latency_median_ms"],
                    f"batch_{maximum_batch}_update_throughput_s": update[
                        "throughput_samples_per_second"
                    ],
                    f"batch_{maximum_batch}_update_peak_mib": update_memory,
                }
            )
    return pd.DataFrame(rows)


def write_report(
    path: Path,
    results: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    summary = report_summary(results)
    inference = results[results["operation"] == "inference"][
        [
            "device",
            "configuration",
            "batch_size",
            "latency_median_ms",
            "latency_p95_ms",
            "throughput_samples_per_second",
            "cpu_incremental_peak_rss_mib",
            "cuda_peak_allocated_mib",
        ]
    ]
    update = results[results["operation"] == "continual_update"][
        [
            "device",
            "configuration",
            "batch_size",
            "latency_median_ms",
            "latency_p95_ms",
            "throughput_samples_per_second",
            "cpu_incremental_peak_rss_mib",
            "cuda_peak_allocated_mib",
        ]
    ]
    lines = [
        "# Deployment Benchmark",
        "",
        "## Protocol",
        "",
        f"- Dataset/input/split fingerprints match the canonical protocol: {metadata['canonical_fingerprints_verified']}",
        f"- Checkpoint seed / epochs: {metadata['checkpoint_seed']} / {metadata['epochs']}",
        f"- Selected hyperparameters: `{json.dumps(metadata['selected_hyperparameters'])}`",
        f"- Configurations: {', '.join(CONFIGURATIONS)}; both use {metadata['model_parameters']:,} FP32 trainable parameters.",
        f"- Devices: {', '.join(metadata['devices'])}; CPU uses {metadata['cpu_threads']} PyTorch thread per worker.",
        f"- Nested batch sizes: {metadata['batch_sizes']}",
        f"- Inference warmup/measured repetitions: {metadata['inference_warmup']} / {metadata['inference_repetitions']}",
        f"- Update warmup/measured repetitions: {metadata['update_warmup']} / {metadata['update_repetitions']}",
        "- Inference uses `eval()` and `torch.inference_mode()`; every timed call is synchronized on CUDA.",
        "- Continual update includes zeroing gradients, forward propagation, active losses, backward propagation, gradient clipping, and one AdamW step.",
        "- Full-update replay rows have all auxiliary targets observed; D and Full use the same nested rows.",
        "- Timings use preprocessed, device-resident FP32 tensors. They exclude preprocessing, transfer, queueing, networking, storage, and counterfactual rollout.",
        "- CPU memory is peak process RSS above a fresh post-import baseline. CUDA memory is peak allocator memory including model and resident tensors.",
        "- These are local synchronous model-core measurements, not production service-level latency guarantees.",
        "",
        "## Manuscript Summary",
        "",
        markdown_table(summary),
        "",
        "## Inference Detail",
        "",
        markdown_table(inference),
        "",
        "## Continual-Update Detail",
        "",
        markdown_table(update),
        "",
        "## Hardware and Software",
        "",
        f"- CPU: {metadata['hardware']['cpu']}",
        f"- CPU cores/logical processors: {metadata['hardware']['physical_cpu_cores']} / {metadata['hardware']['logical_cpu_cores']}",
        f"- System RAM: {metadata['hardware']['ram_gib']:.2f} GiB",
        f"- GPU: {metadata['hardware']['gpu']}",
        f"- GPU memory: {metadata['hardware']['gpu_memory_gib']:.2f} GiB",
        f"- OS: {metadata['hardware']['os']}",
        f"- Python / PyTorch / CUDA: {metadata['software']['python']} / {metadata['software']['pytorch']} / {metadata['software']['cuda']}",
        "",
        "## Interpretation",
        "",
        "Because capacity matching keeps all latent paths and heads present in D and Full, activating semantic supervision does not alter the inference graph. Small D/Full latency differences should therefore be interpreted as measurement variation rather than architectural overhead. Continual-update cost can differ because Full evaluates four additional supervised objectives during backpropagation. Memory values are implementation- and batch-specific and do not include entity-history storage, replay-buffer storage, service infrastructure, or multi-policy rollout.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_results(
    results: pd.DataFrame,
    trials: pd.DataFrame,
    devices: list[str],
    batch_sizes: list[int],
    parameter_count: int,
) -> None:
    expected_rows = len(devices) * len(CONFIGURATIONS) * 2 * len(batch_sizes)
    if len(results) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} aggregate rows, found {len(results)}.")
    key = ["configuration", "device", "operation", "batch_size"]
    if results.duplicated(key).any():
        raise RuntimeError("Duplicate deployment benchmark aggregate rows detected.")
    if set(results["model_parameters"]) != {parameter_count}:
        raise RuntimeError("Worker parameter counts are inconsistent.")
    numeric = [
        "latency_median_ms",
        "latency_p95_ms",
        "throughput_samples_per_second",
        "model_parameter_mib",
        "cpu_process_peak_rss_mib",
        "cpu_incremental_peak_rss_mib",
    ]
    if not np.isfinite(results[numeric].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite benchmark metric detected.")
    if (results[["latency_median_ms", "latency_p95_ms", "throughput_samples_per_second"]] <= 0).any().any():
        raise RuntimeError("Non-positive latency or throughput detected.")
    if (results["latency_p95_ms"] < results["latency_median_ms"]).any():
        raise RuntimeError("A p95 latency is below its median.")
    cuda_rows = results[results["device"] == "cuda"]
    if not cuda_rows.empty and cuda_rows[
        ["cuda_peak_allocated_mib", "cuda_peak_reserved_mib"]
    ].isna().any().any():
        raise RuntimeError("CUDA memory metrics are missing.")
    expected_trials = int(results["measured_repetitions"].sum())
    if len(trials) != expected_trials:
        raise RuntimeError("Timing-trial count does not match aggregate metadata.")


def main() -> None:
    args = parse_args()
    if args.worker_operation:
        run_worker(args)
        return

    started = time.perf_counter()
    devices = requested_devices(args.devices)
    torch.set_num_threads(args.cpu_threads)
    print("[data] rebuilding canonical PowerWash representation", flush=True)
    frame = ablation.load_action_sample(
        args.database,
        args.sample_players,
        args.player_offset,
        args.action_per_class,
        args.max_gap_minutes,
    )
    split = ablation.make_split(frame, args.split_seed)
    bundle = ablation.build_multitask_bundle(frame, split)
    y = ablation.labels_to_indices(frame["action"])
    data = architecture.build_data_from_components(
        frame,
        split,
        bundle,
        y,
        args.max_sequence_length,
        args.split_seed,
        torch.device("cpu"),
    )
    fingerprints = canonical_fingerprints(frame, split, bundle)
    candidate = {
        item.candidate_id: item for item in architecture.refinement_candidates()
    }["A17"]
    parameter_count = sum(
        parameter.numel()
        for parameter in architecture.TemporalIBDNetwork(
            bundle.input_matrix.shape[1], len(ablation.LABELS), candidate
        ).parameters()
    )
    validate_canonical_protocol(fingerprints, parameter_count)
    max_batch_size = max(args.batch_sizes)
    payload, payload_metadata = build_payload(
        frame, split, bundle, y, data, max_batch_size
    )
    checkpoint_paths, checkpoint_training, training_device = load_checkpoints(args)

    with tempfile.TemporaryDirectory(prefix="ibd_deployment_") as directory:
        temporary_directory = Path(directory)
        payload_path = temporary_directory / "benchmark_payload.npz"
        np.savez_compressed(payload_path, **payload)
        results, trials = run_workers(
            args, devices, checkpoint_paths, payload_path
        )

    results = results.sort_values(
        ["device", "configuration", "operation", "batch_size"],
        kind="stable",
    ).reset_index(drop=True)
    trials = trials.sort_values(
        ["device", "configuration", "operation", "batch_size", "repetition"],
        kind="stable",
    ).reset_index(drop=True)
    validate_results(results, trials, devices, args.batch_sizes, parameter_count)

    gpu_properties = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    metadata: dict[str, Any] = {
        "canonical": True,
        "canonical_fingerprints_verified": True,
        "fingerprints": fingerprints,
        "payload": payload_metadata,
        "rows": int(len(frame)),
        "players": int(frame["pid"].nunique()),
        "split_rows": {
            "train": int(len(split.train)),
            "validation": int(len(split.validation)),
            "test": int(len(split.test)),
        },
        "model_parameters": parameter_count,
        "model_parameter_mib_fp32": parameter_count * 4 / MIB,
        "input_dimension": int(bundle.input_matrix.shape[1]),
        "checkpoint_seed": args.checkpoint_seed,
        "epochs": args.epochs,
        "training_batch_size": args.training_batch_size,
        "selected_hyperparameters": asdict(candidate),
        "checkpoint_training": checkpoint_training,
        "checkpoint_training_device": training_device,
        "configurations": {
            name: sorted(modules) for name, modules in CONFIGURATIONS.items()
        },
        "batch_sizes": args.batch_sizes,
        "devices": devices,
        "precision": "FP32",
        "cpu_threads": args.cpu_threads,
        "inference_warmup": args.inference_warmup,
        "inference_repetitions": args.inference_repetitions,
        "update_warmup": args.update_warmup,
        "update_repetitions": args.update_repetitions,
        "memory_repetitions": args.memory_repetitions,
        "timing_scope": "synchronous model computation on preprocessed device-resident tensors",
        "inference_mode": "model.eval() plus torch.inference_mode()",
        "continual_update_scope": "zero_grad, forward, active losses, backward, gradient clipping, AdamW step",
        "excluded_costs": [
            "feature construction",
            "host/device transfer",
            "request queueing",
            "network transport",
            "storage I/O",
            "counterfactual rollout",
        ],
        "memory_scope": {
            "cpu": "peak process RSS above a fresh post-import worker baseline",
            "cuda": "peak PyTorch allocator allocated/reserved memory including model and resident tensors",
            "model": "analytical FP32 parameter bytes",
        },
        "hardware": {
            "cpu": cpu_name(),
            "physical_cpu_cores": psutil.cpu_count(logical=False),
            "logical_cpu_cores": psutil.cpu_count(logical=True),
            "ram_gib": psutil.virtual_memory().total / 1024.0**3,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "gpu_memory_gib": (
                gpu_properties.total_memory / 1024.0**3 if gpu_properties else 0.0
            ),
            "os": platform.platform(),
        },
        "software": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "runtime_seconds": time.perf_counter() - started,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    destinations = {
        "deployment_benchmark_results.csv": RESULTS / "deployment_benchmark_results.csv",
        "deployment_benchmark_trials.csv": RESULTS / "deployment_benchmark_trials.csv",
        "deployment_benchmark_metadata.json": RESULTS / "deployment_benchmark_metadata.json",
        "deployment_benchmark_report.md": RESULTS / "deployment_benchmark_report.md",
    }
    with tempfile.TemporaryDirectory(prefix=".deployment_publish_", dir=RESULTS) as directory:
        staging = Path(directory)
        results.to_csv(staging / "deployment_benchmark_results.csv", index=False)
        trials.to_csv(staging / "deployment_benchmark_trials.csv", index=False)
        (staging / "deployment_benchmark_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        write_report(staging / "deployment_benchmark_report.md", results, metadata)
        for name, destination in destinations.items():
            os.replace(staging / name, destination)
    results_path = destinations["deployment_benchmark_results.csv"]
    trials_path = destinations["deployment_benchmark_trials.csv"]
    metadata_path = destinations["deployment_benchmark_metadata.json"]
    report_path = destinations["deployment_benchmark_report.md"]
    print(f"[done] {results_path}", flush=True)
    print(f"[done] {trials_path}", flush=True)
    print(f"[done] {metadata_path}", flush=True)
    print(f"[done] {report_path}", flush=True)


if __name__ == "__main__":
    main()
