"""Run leakage-safe, fixed-budget external baselines for PowerWash.

The script reuses the locked cohort, observable representation, player split,
evaluation seeds, and perturbation masks from the canonical IBD-OWM protocol.
Neural baselines are capped at the trainable-parameter count of the strengthened
A17 IBD backbone. Every external model receives the same validation-trial and
80-epoch/boosting-round budget before ten paired final-seed evaluations.

Sequence models receive up to eight current-or-past observable rows. No future
quantity is an inference input. The RSSM-style baseline may predict the next
observable row as an auxiliary training target, but that row is never supplied
to the model at inference time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import joblib
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCRIPTS = ROOT / "scripts"
ITRANSFORMER_ROOT = ROOT / "external" / "official_baselines" / "iTransformer"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ITRANSFORMER_ROOT))

import run_ibd_ablation as ibd  # noqa: E402
import run_unified_protocol as unified  # noqa: E402
from model.iTransformer import Model as OfficialITransformer  # noqa: E402


LOCKED_FINGERPRINTS = {
    key: unified.EXPECTED_FINGERPRINTS[key]
    for key in ("dataset_sha256", "input_sha256", "split_sha256")
}
REFERENCE_MODELS = ["D", "Full IBD-OWM"]
EXTERNAL_MODELS = ["HGB", "GRU", "LSTM", "Transformer", "iTransformer", "RSSM"]
MODEL_ORDER = REFERENCE_MODELS + EXTERNAL_MODELS
MODEL_FAMILIES = {
    "D": "IBD-OWM reference",
    "Full IBD-OWM": "IBD-OWM reference",
    "HGB": "gradient-boosted trees",
    "GRU": "recurrent neural network",
    "LSTM": "recurrent neural network",
    "Transformer": "attention sequence model",
    "iTransformer": "inverted attention sequence model",
    "RSSM": "latent-state world model",
}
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
PRIMARY_METRICS = ["accuracy", "macro_f1"]
ALL_METRICS = [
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
TORCH_TRIALS = [
    {"learning_rate": 2e-4, "weight_decay": 1e-4, "dropout": 0.10},
    {"learning_rate": 3e-4, "weight_decay": 1e-4, "dropout": 0.10},
    {"learning_rate": 5e-4, "weight_decay": 1e-4, "dropout": 0.10},
    {"learning_rate": 7e-4, "weight_decay": 1e-4, "dropout": 0.10},
    {"learning_rate": 1.0e-3, "weight_decay": 1e-4, "dropout": 0.15},
    {"learning_rate": 1.5e-3, "weight_decay": 1e-5, "dropout": 0.20},
    {"learning_rate": 3e-4, "weight_decay": 1e-5, "dropout": 0.15},
    {"learning_rate": 5e-4, "weight_decay": 1e-5, "dropout": 0.15},
    {"learning_rate": 7e-4, "weight_decay": 1e-5, "dropout": 0.15},
    {"learning_rate": 1.0e-3, "weight_decay": 1e-5, "dropout": 0.15},
    {"learning_rate": 2e-4, "weight_decay": 5e-4, "dropout": 0.20},
    {"learning_rate": 3e-4, "weight_decay": 5e-4, "dropout": 0.20},
    {"learning_rate": 5e-4, "weight_decay": 5e-4, "dropout": 0.20},
    {"learning_rate": 7e-4, "weight_decay": 5e-4, "dropout": 0.20},
    {"learning_rate": 3e-4, "weight_decay": 0.0, "dropout": 0.25},
    {"learning_rate": 7e-4, "weight_decay": 0.0, "dropout": 0.25},
]
HGB_TRIALS = [
    {
        "learning_rate": 0.04,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 8,
        "l2_regularization": 0.10,
    },
    {
        "learning_rate": 0.06,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 12,
        "l2_regularization": 0.10,
    },
    {
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 16,
        "l2_regularization": 0.05,
    },
    {
        "learning_rate": 0.10,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 20,
        "l2_regularization": 0.10,
    },
    {"learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 8, "l2_regularization": 0.0},
    {"learning_rate": 0.04, "max_leaf_nodes": 63, "min_samples_leaf": 12, "l2_regularization": 0.05},
    {"learning_rate": 0.05, "max_leaf_nodes": 63, "min_samples_leaf": 16, "l2_regularization": 0.20},
    {"learning_rate": 0.06, "max_leaf_nodes": 127, "min_samples_leaf": 20, "l2_regularization": 0.10},
    {"learning_rate": 0.07, "max_leaf_nodes": 31, "min_samples_leaf": 24, "l2_regularization": 0.50},
    {"learning_rate": 0.08, "max_leaf_nodes": 63, "min_samples_leaf": 24, "l2_regularization": 0.20},
    {"learning_rate": 0.09, "max_leaf_nodes": 127, "min_samples_leaf": 32, "l2_regularization": 0.50},
    {"learning_rate": 0.10, "max_leaf_nodes": 31, "min_samples_leaf": 32, "l2_regularization": 1.00},
    {"learning_rate": 0.12, "max_leaf_nodes": 63, "min_samples_leaf": 40, "l2_regularization": 1.00},
    {"learning_rate": 0.04, "max_leaf_nodes": 127, "min_samples_leaf": 12, "l2_regularization": 0.0},
    {"learning_rate": 0.06, "max_leaf_nodes": 63, "min_samples_leaf": 8, "l2_regularization": 0.0},
    {"learning_rate": 0.08, "max_leaf_nodes": 127, "min_samples_leaf": 16, "l2_regularization": 0.05},
]
RSSM_AUXILIARY_TRIALS = [
    {"world_weight": 0.02, "kl_weight": 0.001},
    {"world_weight": 0.05, "kl_weight": 0.002},
    {"world_weight": 0.10, "kl_weight": 0.005},
    {"world_weight": 0.05, "kl_weight": 0.010},
] * 4
OUTPUT_NAMES = [
    "external_baselines_results.csv",
    "external_baselines_seed_metrics.csv",
    "external_baselines_trials.csv",
    "external_baselines_significance.csv",
    "external_baselines_robustness.csv",
    "external_baselines_robustness_seed_metrics.csv",
    "external_baselines_protocol_audit.csv",
    "external_baselines_figure_data.csv",
    "external_baselines_predictions.parquet",
    "external_baselines_metadata.json",
    "external_baselines_report.md",
    "external_baselines_SOURCE.md",
    "external_baselines.pdf",
    "external_baselines.svg",
    "external_baselines.png",
]


@dataclass(frozen=True)
class SequenceIndex:
    contexts: np.ndarray
    lengths: np.ndarray
    next_rows: np.ndarray
    next_mask: np.ndarray
    fingerprint: str


@dataclass(frozen=True)
class ArchitectureSpec:
    name: str
    parameters: dict[str, int]
    trainable_parameters: int


@dataclass
class TrainingResult:
    model: nn.Module
    best_epoch: int
    validation_macro_f1: float
    validation_log_loss: float
    training_seconds: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ibd.DATA)
    parser.add_argument("--sample-players", type=int, default=2000)
    parser.add_argument("--player-offset", type=int, default=2000)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--max-gap-minutes", type=int, default=720)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--boosting-rounds", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--tuning-trials", type=int, default=16)
    parser.add_argument("--evaluation-seeds", type=int, default=10)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--models", nargs="+", choices=EXTERNAL_MODELS, default=EXTERNAL_MODELS)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def canonicalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.smoke:
        args.epochs = min(args.epochs, 2)
        args.boosting_rounds = min(args.boosting_rounds, 4)
        args.tuning_trials = 1
        args.evaluation_seeds = 1
        args.bootstrap_repetitions = min(args.bootstrap_repetitions, 100)
    if args.seq_len < 2:
        raise ValueError("Sequence length must be at least two.")
    if not 1 <= args.tuning_trials <= len(TORCH_TRIALS):
        raise ValueError(
            f"The fixed protocol supports one to {len(TORCH_TRIALS)} tuning trials."
        )
    if args.evaluation_seeds < 1:
        raise ValueError("At least one evaluation seed is required.")
    args.models = [name for name in EXTERNAL_MODELS if name in args.models]
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def git_commit(path: Path) -> str:
    if not (path / ".git").exists():
        record = path / "UPSTREAM_COMMIT"
        commit = record.read_text(encoding="ascii").strip() if record.is_file() else ""
        if len(commit) == 40 and all(char in "0123456789abcdef" for char in commit):
            return commit
        return ""
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def make_sequence_index(frame: pd.DataFrame, seq_len: int) -> SequenceIndex:
    working = frame[["pid", "time", "source_event_key", "next_time"]].copy()
    working["_row"] = np.arange(len(frame), dtype=np.int64)
    working["time"] = pd.to_datetime(working["time"])
    working["next_time"] = pd.to_datetime(working["next_time"])
    working = working.sort_values(
        ["pid", "time", "source_event_key", "next_time", "_row"], kind="mergesort"
    )
    contexts = np.empty((len(frame), seq_len), dtype=np.int32)
    lengths = np.empty(len(frame), dtype=np.int16)
    next_rows = np.arange(len(frame), dtype=np.int32)
    next_mask = np.zeros(len(frame), dtype=bool)
    for _, group in working.groupby("pid", sort=False):
        rows = group["_row"].to_numpy(dtype=np.int32)
        times = group["time"].to_numpy(dtype="datetime64[ns]")
        if len(times) > 1 and np.any(times[1:] <= times[:-1]):
            raise AssertionError("Player chronology is not strictly increasing.")
        for local_index, row in enumerate(rows):
            start = max(0, local_index - seq_len + 1)
            history = rows[start : local_index + 1]
            pad = np.full(seq_len - len(history), history[0], dtype=np.int32)
            contexts[row] = np.concatenate([pad, history])
            lengths[row] = len(history)
            if local_index + 1 < len(rows):
                next_rows[row] = rows[local_index + 1]
                next_mask[row] = True
    frame_times = pd.to_datetime(frame["time"]).to_numpy(dtype="datetime64[ns]")
    context_times = frame_times[contexts]
    if np.any(context_times > frame_times[:, None]):
        raise AssertionError("A future row entered a sequence context.")
    frame_players = frame["pid"].astype(str).to_numpy(dtype=object)
    if np.any(frame_players[contexts] != frame_players[:, None]):
        raise AssertionError("A sequence context crossed player boundaries.")
    if np.any(frame_times[next_rows[next_mask]] <= frame_times[next_mask]):
        raise AssertionError("RSSM auxiliary targets are not strictly future observations.")
    fingerprint = array_sha256(contexts, lengths, next_rows, next_mask.astype(np.uint8))
    return SequenceIndex(contexts, lengths, next_rows, next_mask, fingerprint)


def assert_split_sequence_isolation(
    split: ibd.SplitIndices, sequence_index: SequenceIndex
) -> None:
    for name, rows in [
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ]:
        allowed = np.zeros(len(sequence_index.contexts), dtype=bool)
        allowed[rows] = True
        if not allowed[sequence_index.contexts[rows]].all():
            raise AssertionError(f"{name} sequence context crossed entity splits.")
        valid_next = rows[sequence_index.next_mask[rows]]
        if len(valid_next) and not allowed[sequence_index.next_rows[valid_next]].all():
            raise AssertionError(f"{name} RSSM target crossed entity splits.")


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


class RecurrentClassifier(nn.Module):
    def __init__(
        self, kind: str, input_dim: int, hidden_dim: int, classes: int, dropout: float
    ) -> None:
        super().__init__()
        recurrent = nn.GRU if kind == "GRU" else nn.LSTM
        self.input_norm = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)
        self.recurrent = recurrent(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, classes))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        output, _ = self.recurrent(self.input_norm(x))
        return {"logits": self.head(self.dropout(output[:, -1]))}


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        d_model: int,
        d_ff: int,
        layers: int,
        classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.projection = nn.Linear(input_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(d_model, classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self.projection(self.input_norm(x)) + self.position[:, : x.shape[1]]
        encoded = self.encoder(encoded)
        return {"logits": self.head(encoded[:, -1])}


class ITransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        d_model: int,
        d_ff: int,
        layers: int,
        classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        config = SimpleNamespace(
            seq_len=seq_len,
            pred_len=1,
            output_attention=False,
            use_norm=True,
            d_model=d_model,
            embed="timeF",
            freq="h",
            dropout=dropout,
            class_strategy="projection",
            factor=1,
            n_heads=4,
            d_ff=d_ff,
            e_layers=layers,
            activation="gelu",
        )
        self.backbone = OfficialITransformer(config)
        self.head = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, classes))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        forecast = self.backbone(x, None, None, None)[:, -1]
        return {"logits": self.head(forecast)}


class RSSMClassifier(nn.Module):
    """Compact stochastic recurrent state-space classifier."""

    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        hidden_dim: int,
        latent_dim: int,
        classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.prior = nn.Linear(hidden_dim, 2 * latent_dim)
        self.posterior = nn.Linear(hidden_dim + embed_dim, 2 * latent_dim)
        self.transition = nn.GRUCell(latent_dim, hidden_dim)
        state_dim = hidden_dim + latent_dim
        self.action_head = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, classes),
        )
        self.next_observation_head = nn.Sequential(
            nn.LayerNorm(state_dim), nn.Linear(state_dim, input_dim)
        )

    @staticmethod
    def gaussian_kl(
        posterior_mean: torch.Tensor,
        posterior_log_variance: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_log_variance: torch.Tensor,
    ) -> torch.Tensor:
        return 0.5 * torch.sum(
            prior_log_variance
            - posterior_log_variance
            + (
                torch.exp(posterior_log_variance)
                + (posterior_mean - prior_mean).square()
            )
            / torch.exp(prior_log_variance)
            - 1.0,
            dim=1,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = torch.zeros(
            x.shape[0], self.hidden_dim, dtype=x.dtype, device=x.device
        )
        kl_terms: list[torch.Tensor] = []
        latent: torch.Tensor | None = None
        for step in range(x.shape[1]):
            embedding = self.encoder(x[:, step])
            prior_mean, prior_log_variance = self.prior(hidden).chunk(2, dim=1)
            posterior_mean, posterior_log_variance = self.posterior(
                torch.cat([hidden, embedding], dim=1)
            ).chunk(2, dim=1)
            prior_log_variance = prior_log_variance.clamp(-6.0, 3.0)
            posterior_log_variance = posterior_log_variance.clamp(-6.0, 3.0)
            if self.training:
                noise = torch.randn_like(posterior_mean)
                latent = posterior_mean + noise * torch.exp(0.5 * posterior_log_variance)
            else:
                latent = posterior_mean
            kl_terms.append(
                self.gaussian_kl(
                    posterior_mean,
                    posterior_log_variance,
                    prior_mean,
                    prior_log_variance,
                )
            )
            hidden = self.transition(latent, hidden)
        if latent is None:
            raise RuntimeError("RSSM received an empty sequence.")
        state = torch.cat([hidden, latent], dim=1)
        return {
            "logits": self.action_head(state),
            "next_observation": self.next_observation_head(state),
            "kl": torch.stack(kl_terms, dim=1).mean(dim=1),
        }


def instantiate_model(
    name: str,
    input_dim: int,
    seq_len: int,
    architecture: dict[str, int],
    dropout: float,
) -> nn.Module:
    if name in {"GRU", "LSTM"}:
        return RecurrentClassifier(
            name, input_dim, architecture["hidden_dim"], len(ibd.LABELS), dropout
        )
    if name == "Transformer":
        return TransformerClassifier(
            input_dim,
            seq_len,
            architecture["d_model"],
            architecture["d_ff"],
            architecture["layers"],
            len(ibd.LABELS),
            dropout,
        )
    if name == "iTransformer":
        return ITransformerClassifier(
            input_dim,
            seq_len,
            architecture["d_model"],
            architecture["d_ff"],
            architecture["layers"],
            len(ibd.LABELS),
            dropout,
        )
    if name == "RSSM":
        return RSSMClassifier(
            input_dim,
            architecture["embed_dim"],
            architecture["hidden_dim"],
            architecture["latent_dim"],
            len(ibd.LABELS),
            dropout,
        )
    raise KeyError(name)


def select_architecture(
    name: str, input_dim: int, seq_len: int, parameter_cap: int
) -> ArchitectureSpec:
    candidates: list[dict[str, int]] = []
    if name in {"GRU", "LSTM"}:
        candidates = [{"hidden_dim": width} for width in range(32, 513, 4)]
    elif name in {"Transformer", "iTransformer"}:
        candidates = [
            {
                "d_model": width,
                "d_ff": int(math.ceil(2.5 * width / 8.0) * 8),
                "layers": 2,
            }
            for width in range(32, 257, 4)
        ]
    elif name == "RSSM":
        candidates = [
            {
                "hidden_dim": width,
                "embed_dim": max(32, int(math.ceil(0.58 * width / 4.0) * 4)),
                "latent_dim": max(12, int(math.ceil(0.22 * width / 4.0) * 4)),
            }
            for width in range(56, 385, 4)
        ]
    else:
        raise KeyError(name)
    accepted: list[tuple[int, dict[str, int]]] = []
    for candidate in candidates:
        model = instantiate_model(name, input_dim, seq_len, candidate, 0.10)
        parameters = count_parameters(model)
        if parameters <= parameter_cap:
            accepted.append((parameters, candidate))
        del model
    if not accepted:
        raise RuntimeError(f"No {name} architecture fits the parameter cap.")
    parameters, candidate = max(accepted, key=lambda item: item[0])
    return ArchitectureSpec(name, candidate, parameters)


def class_weights(y: np.ndarray, rows: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y[rows], minlength=len(ibd.LABELS)).astype(float)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def predict_torch(
    model: nn.Module,
    sequences: torch.Tensor | np.ndarray,
    rows: np.ndarray | None,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    if rows is None:
        count = len(sequences)
        row_array = np.arange(count, dtype=np.int64)
    else:
        row_array = np.asarray(rows, dtype=np.int64)
    probabilities: list[np.ndarray] = []
    for start in range(0, len(row_array), batch_size):
        selected = row_array[start : start + batch_size]
        if isinstance(sequences, np.ndarray):
            batch = torch.from_numpy(sequences[selected]).to(device)
        else:
            batch = sequences[
                torch.as_tensor(selected, dtype=torch.long, device=sequences.device)
            ]
        output = model(batch)
        probabilities.append(torch.softmax(output["logits"], dim=1).cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def train_torch_model(
    name: str,
    architecture: ArchitectureSpec,
    sequences: torch.Tensor,
    next_observations: torch.Tensor,
    next_mask: torch.Tensor,
    y: np.ndarray,
    split: ibd.SplitIndices,
    seed: int,
    hyperparameters: dict[str, float],
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> TrainingResult:
    seed_everything(seed)
    model = instantiate_model(
        name,
        sequences.shape[2],
        sequences.shape[1],
        architecture.parameters,
        float(hyperparameters["dropout"]),
    ).to(device)
    if count_parameters(model) != architecture.trainable_parameters:
        raise AssertionError(f"{name} parameter count changed across trials.")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(hyperparameters["learning_rate"]),
        weight_decay=float(hyperparameters["weight_decay"]),
    )
    y_tensor = torch.tensor(y, dtype=torch.long, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y, split.train, device))
    train_rows = torch.tensor(split.train, dtype=torch.long, device=device)
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_macro_f1 = -np.inf
    best_log_loss = np.inf
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = train_rows[
            torch.randperm(len(train_rows), generator=generator, device=device)
        ]
        for start in range(0, len(permutation), batch_size):
            batch = permutation[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(sequences[batch])
            loss = criterion(output["logits"], y_tensor[batch])
            if name == "RSSM":
                valid = next_mask[batch]
                if valid.any():
                    world_loss = nn.functional.smooth_l1_loss(
                        output["next_observation"][valid], next_observations[batch][valid]
                    )
                    loss = loss + float(hyperparameters["world_weight"]) * world_loss
                loss = loss + float(hyperparameters["kl_weight"]) * output["kl"].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        validation_probability = predict_torch(
            model, sequences, split.validation, batch_size, device
        )
        validation_prediction = validation_probability.argmax(axis=1)
        validation_macro_f1 = float(
            f1_score(
                y[split.validation],
                validation_prediction,
                labels=np.arange(len(ibd.LABELS)),
                average="macro",
                zero_division=0,
            )
        )
        validation_log_loss = float(
            log_loss(
                y[split.validation],
                validation_probability,
                labels=np.arange(len(ibd.LABELS)),
            )
        )
        if validation_macro_f1 > best_macro_f1 + 1e-12 or (
            math.isclose(validation_macro_f1, best_macro_f1, abs_tol=1e-12)
            and validation_log_loss < best_log_loss
        ):
            best_epoch = epoch
            best_macro_f1 = validation_macro_f1
            best_log_loss = validation_log_loss
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError(f"{name} training produced no checkpoint.")
    model.load_state_dict(best_state)
    return TrainingResult(
        model=model,
        best_epoch=best_epoch,
        validation_macro_f1=best_macro_f1,
        validation_log_loss=best_log_loss,
        training_seconds=time.perf_counter() - started,
    )


def hgb_model(
    hyperparameters: dict[str, float], epochs: int, seed: int
) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=float(hyperparameters["learning_rate"]),
        max_iter=epochs,
        max_leaf_nodes=int(hyperparameters["max_leaf_nodes"]),
        min_samples_leaf=int(hyperparameters["min_samples_leaf"]),
        l2_regularization=float(hyperparameters["l2_regularization"]),
        class_weight="balanced",
        early_stopping=False,
        random_state=seed,
    )


def hgb_tree_nodes(model: HistGradientBoostingClassifier) -> int:
    predictors = getattr(model, "_predictors", [])
    return int(
        sum(len(predictor.nodes) for stage in predictors for predictor in stage)
    )


def probability_metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = normalize_probability(probability)
    prediction = probability.argmax(axis=1)
    one_hot = np.eye(len(ibd.LABELS), dtype=float)[truth]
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
        "weighted_f1": float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(len(ibd.LABELS)),
                average="weighted",
                zero_division=0,
            )
        ),
        "log_loss": float(log_loss(truth, probability, labels=np.arange(len(ibd.LABELS)))),
        "brier_score": float(np.mean(np.sum((probability - one_hot) ** 2, axis=1))),
        "expected_calibration_error": ibd.expected_calibration_error(truth, probability),
        "js_distribution_divergence": ibd.distribution_js(truth, prediction),
    }


def full_test_metrics(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    y: np.ndarray,
    probability: np.ndarray,
) -> dict[str, float]:
    return ibd.evaluate_probability(frame, split, y, normalize_probability(probability))


def validation_metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = normalize_probability(probability)
    prediction = probability.argmax(axis=1)
    return {
        "validation_accuracy": float(accuracy_score(truth, prediction)),
        "validation_macro_f1": float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(len(ibd.LABELS)),
                average="macro",
                zero_division=0,
            )
        ),
        "validation_log_loss": float(
            log_loss(truth, probability, labels=np.arange(len(ibd.LABELS)))
        ),
    }


def normalize_probability(probability: np.ndarray) -> np.ndarray:
    output = np.asarray(probability, dtype=np.float64)
    output = np.clip(output, 1e-12, 1.0)
    denominator = output.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(denominator)) or np.any(denominator <= 0):
        raise ValueError("Invalid class-probability rows.")
    return output / denominator


def load_reference_probabilities(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    y: np.ndarray,
    seeds: list[int],
) -> tuple[dict[str, list[np.ndarray]], pd.DataFrame]:
    path = RESULTS / "strengthened_ablation_predictions.parquet"
    columns = [
        "configuration",
        "seed",
        "row_index",
        *[f"probability_{label}" for label in ibd.LABELS],
    ]
    source = pd.read_parquet(path, columns=columns)
    source = source[
        source["configuration"].isin(REFERENCE_MODELS)
        & source["seed"].isin(seeds)
    ]
    probabilities: dict[str, list[np.ndarray]] = {}
    rows: list[dict[str, Any]] = []
    strengthened_metrics = pd.read_csv(
        RESULTS / "strengthened_ablation_seed_metrics.csv"
    )
    for name in REFERENCE_MODELS:
        model_probabilities: list[np.ndarray] = []
        for seed in seeds:
            selected = source[(source["configuration"] == name) & (source["seed"] == seed)]
            if set(selected["row_index"].astype(int)) != set(split.test.astype(int)):
                raise AssertionError(f"Locked {name} predictions do not match the test rows.")
            selected = selected.set_index("row_index").loc[split.test].reset_index()
            probability = selected[
                [f"probability_{label}" for label in ibd.LABELS]
            ].to_numpy(dtype=np.float64)
            model_probabilities.append(normalize_probability(probability))
            metric_row = strengthened_metrics[
                (strengthened_metrics["configuration"] == name)
                & (strengthened_metrics["seed"] == seed)
            ].iloc[0]
            metrics = full_test_metrics(frame, split, y, probability)
            rows.append(
                {
                    "model": name,
                    "family": MODEL_FAMILIES[name],
                    "seed": seed,
                    "source": "strengthened A17 controlled protocol",
                    "best_epoch": metric_row["best_epoch"],
                    "validation_macro_f1": metric_row["validation_macro_f1"],
                    "validation_log_loss": metric_row["validation_log_loss"],
                    "training_seconds": metric_row["training_seconds"],
                    **metrics,
                }
            )
        probabilities[name] = model_probabilities
    return probabilities, pd.DataFrame(rows)


def align_reference_probability_order(
    probabilities: dict[str, list[np.ndarray]], split: ibd.SplitIndices
) -> dict[str, list[np.ndarray]]:
    order = np.argsort(split.test)
    inverse = np.argsort(order)
    return {
        model: [probability[inverse] for probability in values]
        for model, values in probabilities.items()
    }


def make_prediction_frame(
    model: str,
    seed: int,
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    truth: np.ndarray,
    probability: np.ndarray,
) -> pd.DataFrame:
    test_frame = frame.iloc[split.test]
    output = pd.DataFrame(
        {
            "model": model,
            "seed": seed,
            "row_index": split.test.astype(np.int32),
            "pid": test_frame["pid"].astype(str).to_numpy(),
            "time": pd.to_datetime(test_frame["time"]).to_numpy(),
            "truth": truth.astype(np.int8),
            "prediction": probability.argmax(axis=1).astype(np.int8),
        }
    )
    for label_index, label in enumerate(ibd.LABELS):
        output[f"probability_{label}"] = probability[:, label_index].astype(np.float32)
    return output


def robustness_inputs(
    bundle: ibd.MultiTaskBundle,
    split: ibd.SplitIndices,
    sequence_index: SequenceIndex,
    split_seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    current_conditions, metadata = unified.build_robustness_conditions(
        bundle, split, split_seed
    )
    sequence_conditions: dict[str, np.ndarray] = {}
    for condition in CONDITION_ORDER:
        matrix = bundle.input_matrix.copy()
        matrix[split.test] = current_conditions[condition]
        condition_sequence = matrix[
            sequence_index.contexts[split.test]
        ].astype(np.float32)
        if condition == "history_removed":
            condition_sequence = np.repeat(
                current_conditions[condition][:, None, :],
                condition_sequence.shape[1],
                axis=1,
            ).astype(np.float32)
        sequence_conditions[condition] = condition_sequence
    return current_conditions, sequence_conditions, metadata


def strengthened_reference_robustness(
    bundle: ibd.MultiTaskBundle,
    split: ibd.SplitIndices,
    sequence_index: SequenceIndex,
    current_conditions: dict[str, np.ndarray],
    sequence_conditions: dict[str, np.ndarray],
    truth: np.ndarray,
    seeds: list[int],
    clean_probabilities: dict[str, list[np.ndarray]],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Re-evaluate the saved A17 references under every fixed perturbation."""

    import run_architecture_study as strengthened

    checkpoint_directory = RESULTS / "strengthened_checkpoints"
    tree_model = joblib.load(checkpoint_directory / "tree_prior.joblib")
    base_lengths = sequence_index.lengths[split.test]
    rows: list[dict[str, Any]] = []
    for model_name in REFERENCE_MODELS:
        checkpoint_stem = "D" if model_name == "D" else "Full"
        for seed_index, seed in enumerate(seeds):
            model, candidate, metadata = strengthened.load_strengthened_checkpoint(
                checkpoint_directory / f"{checkpoint_stem}_{seed}.pt",
                bundle.input_matrix.shape[1],
                device,
            )
            if metadata["configuration"] != model_name:
                raise AssertionError("Strengthened checkpoint label mismatch.")
            for condition_order, condition in enumerate(CONDITION_ORDER):
                lengths = (
                    np.ones_like(base_lengths)
                    if condition == "history_removed"
                    else base_lengths
                )
                tree_probability = tree_model.predict_proba(
                    current_conditions[condition]
                )
                tree_logits = strengthened.probability_to_centered_logits(
                    tree_probability
                )
                condition_probability = strengthened.predict_arrays(
                    model,
                    sequence_conditions[condition],
                    lengths,
                    tree_logits,
                    candidate,
                    device,
                )["decision"]
                if condition == "clean":
                    discrepancy = float(
                        np.max(
                            np.abs(
                                condition_probability
                                - clean_probabilities[model_name][seed_index]
                            )
                        )
                    )
                    if discrepancy > 5e-4:
                        raise AssertionError(
                            f"Checkpoint/prediction mismatch for {model_name} seed "
                            f"{seed}: {discrepancy}"
                        )
                rows.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "condition_order": condition_order,
                        "condition": condition,
                        **probability_metrics(truth, condition_probability),
                    }
                )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return rows


def summarize_results(
    seed_metrics: pd.DataFrame,
    probabilities: dict[str, list[np.ndarray]],
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    y: np.ndarray,
    protocol_rows: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    protocol = protocol_rows.set_index("model")
    for order, name in enumerate(MODEL_ORDER, start=1):
        selected = seed_metrics[seed_metrics["model"] == name].sort_values("seed")
        ensemble = np.mean(probabilities[name], axis=0)
        ensemble_metrics = full_test_metrics(frame, split, y, ensemble)
        row: dict[str, Any] = {
            "order": order,
            "model": name,
            "family": MODEL_FAMILIES[name],
            "implementation": protocol.loc[name, "implementation"],
            "history_steps": protocol.loc[name, "history_steps"],
            "trainable_parameters": protocol.loc[name, "trainable_parameters"],
            "capacity_utilization": protocol.loc[name, "capacity_utilization"],
            "tuning_trials": protocol.loc[name, "tuning_trials"],
            "epochs_or_rounds": protocol.loc[name, "epochs_or_rounds"],
            "evaluation_seeds": len(selected),
            "selected_trial": protocol.loc[name, "selected_trial"],
            "architecture": protocol.loc[name, "architecture"],
        }
        for metric in ALL_METRICS:
            values = selected[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
            row[f"ensemble_{metric}"] = ensemble_metrics[metric]
        row["best_epoch_mean"] = float(selected["best_epoch"].mean())
        row["training_seconds_mean"] = float(selected["training_seconds"].mean())
        rows.append(row)
    result = pd.DataFrame(rows)
    for metric in PRIMARY_METRICS:
        result[f"{metric}_rank"] = result[f"{metric}_mean"].rank(
            ascending=False, method="min"
        )
    for reference in REFERENCE_MODELS:
        reference_row = result[result["model"] == reference].iloc[0]
        safe_name = "D" if reference == "D" else "Full"
        for metric in PRIMARY_METRICS:
            result[f"delta_{metric}_vs_{safe_name}"] = (
                result[f"{metric}_mean"] - reference_row[f"{metric}_mean"]
            )
    return result


def build_significance(
    seed_metrics: pd.DataFrame,
    probabilities: dict[str, list[np.ndarray]],
    truth: np.ndarray,
    players: np.ndarray,
    repetitions: int,
    split_seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for reference_index, reference in enumerate(REFERENCE_MODELS):
        reference_rows = (
            seed_metrics[seed_metrics["model"] == reference]
            .set_index("seed")
            .sort_index()
        )
        reference_ensemble = np.mean(probabilities[reference], axis=0)
        for baseline_index, baseline in enumerate(EXTERNAL_MODELS):
            baseline_rows = (
                seed_metrics[seed_metrics["model"] == baseline]
                .set_index("seed")
                .sort_index()
            )
            if not reference_rows.index.equals(baseline_rows.index):
                raise AssertionError(f"Seed pairing failed for {reference} and {baseline}.")
            baseline_ensemble = np.mean(probabilities[baseline], axis=0)
            for metric_index, metric in enumerate(PRIMARY_METRICS):
                differences = (
                    reference_rows[metric].to_numpy(dtype=float)
                    - baseline_rows[metric].to_numpy(dtype=float)
                )
                seed_statistics = unified.paired_seed_statistics(differences)
                hierarchical = unified.paired_seed_player_bootstrap(
                    truth,
                    probabilities[baseline],
                    probabilities[reference],
                    players,
                    metric,
                    repetitions,
                    split_seed
                    + 20_000
                    + 2_000 * reference_index
                    + 101 * baseline_index
                    + metric_index,
                )
                player_bootstrap = unified.clustered_player_bootstrap(
                    truth,
                    baseline_ensemble.argmax(axis=1),
                    reference_ensemble.argmax(axis=1),
                    players,
                    metric,
                    repetitions,
                    split_seed
                    + 30_000
                    + 2_000 * reference_index
                    + 101 * baseline_index
                    + metric_index,
                )
                rows.append(
                    {
                        "reference": reference,
                        "external_baseline": baseline,
                        "metric": metric,
                        "delta_definition": f"{reference} minus {baseline}",
                        "n_seeds": len(differences),
                        **seed_statistics,
                        **hierarchical,
                        **player_bootstrap,
                        "noninferiority_margin": -0.01,
                        "noninferior_at_1pp": hierarchical["hierarchical_ci_low"] > -0.01,
                    }
                )
    table = pd.DataFrame(rows)
    for reference in REFERENCE_MODELS:
        for metric in PRIMARY_METRICS:
            selected = (table["reference"] == reference) & (table["metric"] == metric)
            table.loc[selected, "hierarchical_p_value_holm"] = unified.holm_adjust(
                table.loc[selected, "hierarchical_p_value"]
            ).to_numpy()
    table["superiority_significant"] = (
        (table["hierarchical_p_value_holm"] < 0.05)
        & (table["hierarchical_ci_low"] > 0)
    )
    table["inferiority_significant"] = (
        (table["hierarchical_p_value_holm"] < 0.05)
        & (table["hierarchical_ci_high"] < 0)
    )
    return table


def summarize_robustness(seed_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        model_rows = seed_rows[seed_rows["model"] == model]
        clean = model_rows[model_rows["condition"] == "clean"].set_index("seed")
        for condition_order, condition in enumerate(CONDITION_ORDER):
            selected = model_rows[model_rows["condition"] == condition].set_index("seed")
            if not clean.index.equals(selected.index):
                raise AssertionError(f"Robustness seed pairing failed for {model}, {condition}.")
            for metric in ["accuracy", "macro_f1", "log_loss"]:
                values = selected[metric].to_numpy(dtype=float)
                clean_values = clean[metric].to_numpy(dtype=float)
                rows.append(
                    {
                        "model": model,
                        "family": MODEL_FAMILIES[model],
                        "condition_order": condition_order,
                        "condition": condition,
                        "metric": metric,
                        "n_seeds": len(values),
                        "value_mean": float(np.mean(values)),
                        "value_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                        "clean_mean": float(np.mean(clean_values)),
                        "change_from_clean_mean": float(np.mean(values - clean_values)),
                    }
                )
    return pd.DataFrame(rows)


def protocol_audit_rows(
    args: argparse.Namespace,
    parameter_cap: int,
    architectures: dict[str, ArchitectureSpec],
    selected_trials: dict[str, int],
    tree_nodes: int,
) -> pd.DataFrame:
    implementations = {
        "D": "A17 PyTorch temporal backbone; Decision supervision only",
        "Full IBD-OWM": "A17 PyTorch temporal backbone; I/B/D/OWM/G supervision",
        "HGB": "sklearn HistGradientBoostingClassifier",
        "GRU": "torch.nn.GRU with classification head",
        "LSTM": "torch.nn.LSTM with classification head",
        "Transformer": "torch.nn.TransformerEncoder with classification head",
        "iTransformer": "official THUML iTransformer core with classification head",
        "RSSM": "PyTorch stochastic recurrent state-space model with next-observation head",
    }
    rows: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        if model in REFERENCE_MODELS:
            parameters: float | int = parameter_cap
            architecture = "A17 residual-TCN-biGRU with OOF HGB residual prior"
            history_steps = 8
            utilization = 1.0
            selected_trial = "A17 (frozen)"
        elif model == "HGB":
            parameters = np.nan
            architecture = json.dumps(
                {"fitted_tree_nodes": tree_nodes, "capacity_measure": "tree nodes"},
                sort_keys=True,
            )
            history_steps = 1
            utilization = np.nan
            selected_trial = selected_trials[model]
        else:
            spec = architectures[model]
            parameters = spec.trainable_parameters
            architecture = json.dumps(spec.parameters, sort_keys=True)
            history_steps = args.seq_len
            utilization = spec.trainable_parameters / parameter_cap
            selected_trial = selected_trials[model]
        rows.append(
            {
                "model": model,
                "family": MODEL_FAMILIES[model],
                "implementation": implementations[model],
                "dataset_sha256": LOCKED_FINGERPRINTS["dataset_sha256"],
                "input_sha256": LOCKED_FINGERPRINTS["input_sha256"],
                "split_sha256": LOCKED_FINGERPRINTS["split_sha256"],
                "future_input_features": 0,
                "entity_disjoint_split": True,
                "strictly_nonfuture_sequence_context": True,
                "history_steps": history_steps,
                "trainable_parameters": parameters,
                "neural_parameter_cap": parameter_cap,
                "capacity_utilization": utilization,
                "architecture": architecture,
                "tuning_trials": args.tuning_trials,
                "epochs_or_rounds": (
                    args.boosting_rounds if model == "HGB" else args.epochs
                ),
                "evaluation_seeds": args.evaluation_seeds,
                "selected_trial": selected_trial,
                "validation_selection": "maximum Macro-F1; log-loss tie-break",
                "batch_size": args.batch_size if model != "HGB" else np.nan,
            }
        )
    return pd.DataFrame(rows)


def figure_source_data(
    results: pd.DataFrame,
    significance: pd.DataFrame,
    robustness: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in results.iterrows():
        for metric in PRIMARY_METRICS:
            standard_error = row[f"{metric}_std"] / math.sqrt(row["evaluation_seeds"])
            rows.append(
                {
                    "panel": "performance",
                    "model": row["model"],
                    "family": row["family"],
                    "metric": metric,
                    "value": row[f"{metric}_mean"],
                    "ci_low": row[f"{metric}_mean"] - 1.96 * standard_error,
                    "ci_high": row[f"{metric}_mean"] + 1.96 * standard_error,
                    "condition": "clean",
                    "reference": "",
                }
            )
    selected_significance = significance[significance["metric"] == "accuracy"]
    for _, row in selected_significance.iterrows():
        rows.append(
            {
                "panel": "paired_delta",
                "model": row["external_baseline"],
                "family": MODEL_FAMILIES[row["external_baseline"]],
                "metric": "accuracy",
                "value": row["hierarchical_delta"],
                "ci_low": row["hierarchical_ci_low"],
                "ci_high": row["hierarchical_ci_high"],
                "condition": "clean",
                "reference": row["reference"],
            }
        )
    stress_conditions = [
        "channel_missing_20pct",
        "numeric_noise_0.20sd",
        "history_removed",
    ]
    selected_robustness = robustness[
        (robustness["metric"] == "accuracy")
        & robustness["condition"].isin(stress_conditions)
    ]
    for _, row in selected_robustness.iterrows():
        rows.append(
            {
                "panel": "robustness",
                "model": row["model"],
                "family": row["family"],
                "metric": "accuracy change",
                "value": row["change_from_clean_mean"],
                "ci_low": np.nan,
                "ci_high": np.nan,
                "condition": row["condition"],
                "reference": "",
            }
        )
    return pd.DataFrame(rows)


def plot_results(source: pd.DataFrame, output: Path) -> None:
    """Render a quantitative-grid manuscript candidate in Python/matplotlib."""

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    colors = {
        "D": "#4C78A8",
        "Full IBD-OWM": "#D1495B",
        "HGB": "#666666",
        "GRU": "#72A0C1",
        "LSTM": "#3E7C9E",
        "Transformer": "#4C956C",
        "iTransformer": "#78B7A4",
        "RSSM": "#D6A84B",
    }
    fig = plt.figure(figsize=(7.20, 4.35), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.05, 0.95])
    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])

    performance = source[source["panel"] == "performance"]
    x_positions = np.arange(len(MODEL_ORDER))
    offsets = {"accuracy": -0.13, "macro_f1": 0.13}
    markers = {"accuracy": "o", "macro_f1": "s"}
    for metric in PRIMARY_METRICS:
        selected = performance[performance["metric"] == metric].set_index("model")
        values = np.array([selected.loc[model, "value"] for model in MODEL_ORDER])
        lower = np.array([selected.loc[model, "ci_low"] for model in MODEL_ORDER])
        upper = np.array([selected.loc[model, "ci_high"] for model in MODEL_ORDER])
        for index, model in enumerate(MODEL_ORDER):
            ax_a.errorbar(
                index + offsets[metric],
                values[index],
                yerr=[[values[index] - lower[index]], [upper[index] - values[index]]],
                fmt=markers[metric],
                ms=4.0,
                color=colors[model],
                markerfacecolor=colors[model] if metric == "accuracy" else "white",
                markeredgewidth=0.9,
                capsize=2,
                linewidth=0.9,
            )
    ax_a.set_xticks(x_positions, MODEL_ORDER, rotation=18, ha="right")
    ax_a.set_ylabel("Held-out player score")
    ax_a.set_title("A  External competitiveness under one locked protocol", loc="left", fontweight="bold")
    ax_a.grid(axis="y", color="#E6E6E6", linewidth=0.6)
    ax_a.plot([], [], "o", color="#333333", label="Accuracy")
    ax_a.plot([], [], "s", markerfacecolor="white", color="#333333", label="Macro-F1")
    ax_a.legend(ncol=2, loc="lower left")

    paired = source[(source["panel"] == "paired_delta") & (source["metric"] == "accuracy")]
    baseline_y = np.arange(len(EXTERNAL_MODELS))
    for reference, offset, marker in [("D", -0.11, "o"), ("Full IBD-OWM", 0.11, "s")]:
        selected = paired[paired["reference"] == reference].set_index("model")
        values = np.array([selected.loc[model, "value"] for model in EXTERNAL_MODELS])
        lower = np.array([selected.loc[model, "ci_low"] for model in EXTERNAL_MODELS])
        upper = np.array([selected.loc[model, "ci_high"] for model in EXTERNAL_MODELS])
        ax_b.errorbar(
            values,
            baseline_y + offset,
            xerr=[values - lower, upper - values],
            fmt=marker,
            ms=3.8,
            color=colors[reference],
            capsize=2,
            linewidth=0.9,
            label=reference,
        )
    ax_b.axvspan(-0.01, 0.01, color="#EFEFEF", zorder=0)
    ax_b.axvline(0, color="#333333", linewidth=0.7)
    ax_b.set_yticks(baseline_y, EXTERNAL_MODELS)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Accuracy difference (IBD reference minus baseline)")
    ax_b.set_title("B  Paired seed-player bootstrap", loc="left", fontweight="bold")
    ax_b.grid(axis="x", color="#E6E6E6", linewidth=0.6)
    ax_b.legend(loc="upper right")

    robustness = source[source["panel"] == "robustness"]
    condition_labels = {
        "channel_missing_20pct": "20% missing",
        "numeric_noise_0.20sd": "0.20 SD noise",
        "history_removed": "History removed",
    }
    conditions = list(condition_labels)
    matrix = np.array(
        [
            [
                robustness[
                    (robustness["model"] == model)
                    & (robustness["condition"] == condition)
                ]["value"].iloc[0]
                for condition in conditions
            ]
            for model in MODEL_ORDER
        ]
    )
    limit = max(0.01, float(np.nanmax(np.abs(matrix))))
    image = ax_c.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax_c.set_xticks(np.arange(len(conditions)), [condition_labels[c] for c in conditions], rotation=20, ha="right")
    ax_c.set_yticks(np.arange(len(MODEL_ORDER)), MODEL_ORDER)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            ax_c.text(
                column,
                row,
                f"{value:+.3f}",
                ha="center",
                va="center",
                fontsize=5.8,
                color="white" if abs(value) > 0.55 * limit else "#222222",
            )
    ax_c.set_title("C  Accuracy change under stress", loc="left", fontweight="bold")
    colorbar = fig.colorbar(image, ax=ax_c, fraction=0.04, pad=0.03)
    colorbar.set_label("Change from clean")

    for suffix in ["pdf", "svg", "png"]:
        fig.savefig(
            output.with_suffix(f".{suffix}"),
            dpi=600 if suffix == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    selected = frame[columns].copy()
    for column in selected.select_dtypes(include=[np.number]).columns:
        selected[column] = selected[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.{digits}f}"
        )
    return selected.to_markdown(index=False)


def write_report(
    path: Path,
    args: argparse.Namespace,
    results: pd.DataFrame,
    significance: pd.DataFrame,
    robustness: pd.DataFrame,
    audit: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    ranking = results.sort_values(["accuracy_rank", "macro_f1_rank", "model"])
    best = ranking.iloc[0]
    accuracy_inference = significance[significance["metric"] == "accuracy"]
    noninferiority_counts = {
        reference: int(
            accuracy_inference[
                accuracy_inference["reference"] == reference
            ]["noninferior_at_1pp"].sum()
        )
        for reference in REFERENCE_MODELS
    }
    result_lookup = results.set_index("model")
    hgb_advantage_d = (
        result_lookup.loc["HGB", "accuracy_mean"]
        - result_lookup.loc["D", "accuracy_mean"]
    )
    hgb_advantage_full = (
        result_lookup.loc["HGB", "accuracy_mean"]
        - result_lookup.loc["Full IBD-OWM", "accuracy_mean"]
    )
    robustness_lookup = robustness[
        robustness["metric"] == "accuracy"
    ].set_index(["model", "condition"])
    stress_conditions = [
        "channel_missing_20pct",
        "numeric_noise_0.20sd",
        "history_removed",
    ]
    stress_labels = ["20% channel missingness", "0.20-SD numeric noise", "history removal"]
    hgb_stress = [
        robustness_lookup.loc[("HGB", condition), "change_from_clean_mean"]
        for condition in stress_conditions
    ]
    full_stress = [
        robustness_lookup.loc[("Full IBD-OWM", condition), "change_from_clean_mean"]
        for condition in stress_conditions
    ]
    lines = [
        "# Fixed-Budget External Baseline Validation",
        "",
        "## Protocol",
        "",
        (
            f"All methods use the locked {metadata['rows']:,}-row PowerWash cohort, "
            f"the same {metadata['split_players']['train']}/{metadata['split_players']['validation']}/"
            f"{metadata['split_players']['test']} player-disjoint split, {args.tuning_trials} validation trials, "
            f"an {args.epochs}-epoch neural cap ({args.boosting_rounds} HGB rounds), "
            f"and {args.evaluation_seeds} paired final seeds."
        ),
        (
            f"Neural baselines are capped at {metadata['parameter_cap']:,} trainable parameters. "
            f"Sequence models use at most {args.seq_len} current-or-past rows; all sequence contexts "
            "were audited against row time and entity split."
        ),
        "",
        "## Clean Test Results",
        "",
        markdown_table(
            ranking,
            [
                "model",
                "family",
                "trainable_parameters",
                "accuracy_mean",
                "accuracy_std",
                "macro_f1_mean",
                "macro_f1_std",
                "log_loss_mean",
                "accuracy_rank",
            ],
        ),
        "",
        (
            f"The highest mean accuracy is {best['model']} at {best['accuracy_mean']:.4f} "
            f"(Macro-F1 {best['macro_f1_mean']:.4f}). Rankings describe this locked test scene only."
        ),
        "",
        "## Competitiveness Conclusion",
        "",
        (
            f"At a prespecified 1-percentage-point margin, Full IBD-OWM is non-inferior "
            f"to {noninferiority_counts['Full IBD-OWM']} of 6 external baselines for accuracy; "
            f"D is non-inferior to {noninferiority_counts['D']} of 6. Superiority, parity, and "
            "inferiority are determined by the Holm-corrected paired intervals below rather "
            "than by rank alone."
        ),
        (
            f"The clean HGB-minus-D and HGB-minus-Full mean differences are "
            f"{hgb_advantage_d:+.4f} and {hgb_advantage_full:+.4f}, respectively. The experiment "
            "is interpreted as a bounded competitiveness test, not a claim of universal "
            "predictive superiority."
        ),
        "",
        "The fixed stress tests further qualify the clean-data ranking:",
        "",
        pd.DataFrame(
            {
                "stress condition": stress_labels,
                "HGB accuracy change": hgb_stress,
                "Full accuracy change": full_stress,
            }
        ).to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Paired Inference",
        "",
        "Positive deltas favor the IBD reference. The primary interval jointly resamples training seeds and held-out players; p-values are Holm corrected within reference and metric.",
        "",
        markdown_table(
            significance,
            [
                "reference",
                "external_baseline",
                "metric",
                "hierarchical_delta",
                "hierarchical_ci_low",
                "hierarchical_ci_high",
                "hierarchical_p_value_holm",
                "noninferior_at_1pp",
            ],
        ),
        "",
        "## Fairness Audit",
        "",
        markdown_table(
            audit,
            [
                "model",
                "history_steps",
                "trainable_parameters",
                "capacity_utilization",
                "tuning_trials",
                "epochs_or_rounds",
                "evaluation_seeds",
                "future_input_features",
                "selected_trial",
            ],
        ),
        "",
        "## Interpretation Limits",
        "",
        "- HGB capacity is reported in fitted tree nodes because tree complexity is not directly commensurable with neural trainable parameters.",
        "- Every neural method receives up to eight current-or-past observable rows; D/Full additionally use a training-player-only OOF HGB residual prior, which is an explicit part of A17.",
        "- RSSM next-observation prediction is training-only auxiliary supervision; no future observation is available at validation or test inference.",
        "- These results test external competitiveness on one player-disjoint PowerWash scene and do not establish universal CPSS generalization.",
        "",
        "## Reproducibility",
        "",
        f"- Dataset SHA-256: `{LOCKED_FINGERPRINTS['dataset_sha256']}`",
        f"- Observable-input SHA-256: `{LOCKED_FINGERPRINTS['input_sha256']}`",
        f"- Split SHA-256: `{LOCKED_FINGERPRINTS['split_sha256']}`",
        f"- Sequence-index SHA-256: `{metadata['sequence_sha256']}`",
        f"- Official iTransformer commit: `{metadata['itransformer_commit']}`",
        f"- Runtime: {metadata['runtime_seconds'] / 60.0:.1f} min on {metadata['device']}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_source_manifest(path: Path, metadata: dict[str, Any]) -> None:
    lines = [
        "# External Baseline Source Manifest",
        "",
        "## Implementations",
        "",
        "- HGB: scikit-learn `HistGradientBoostingClassifier`.",
        "- GRU/LSTM: official `torch.nn.GRU` and `torch.nn.LSTM` modules.",
        "- Transformer: official `torch.nn.TransformerEncoder` module.",
        (
            "- iTransformer: official THUML repository, "
            f"commit `{metadata['itransformer_commit']}`, with a task-specific classification head."
        ),
        "- RSSM: compact PyTorch implementation of a stochastic recurrent state-space model with a training-only next-observation head.",
        "",
        "## Primary Sources",
        "",
        "- https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html",
        "- https://pytorch.org/docs/stable/nn.html",
        "- https://github.com/thuml/iTransformer",
        "- https://arxiv.org/abs/2310.06625",
        "- https://arxiv.org/abs/1811.04551",
        "",
        "## Output Traceability",
        "",
        f"- `external_baselines_trials.csv`: all {metadata['tuning_trials']} validation trials per external method.",
        "- `external_baselines_seed_metrics.csv`: ten paired final-seed clean metrics.",
        "- `external_baselines_predictions.parquet`: row-level clean probabilities for D, Full, and all external methods.",
        "- `external_baselines_significance.csv`: paired seed/player inference with Holm correction.",
        "- `external_baselines_robustness*.csv`: the same fixed perturbation masks used by the unified IBD protocol.",
        "- `external_baselines_figure_data.csv`: exact source rows for the PDF/SVG/PNG figure.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def publish(staging: Path) -> None:
    for name in OUTPUT_NAMES:
        source = staging / name
        if not source.exists():
            raise FileNotFoundError(f"Missing staged output: {source}")
    for name in OUTPUT_NAMES:
        destination = RESULTS / name
        if destination.exists():
            destination.unlink()
        shutil.move(str(staging / name), str(destination))
    staging.rmdir()


def run(args: argparse.Namespace) -> None:
    args = canonicalize_args(args)
    started = time.perf_counter()
    device = ibd.select_device(args.device)
    import run_architecture_study as strengthened
    staging = RESULTS / (
        ".external_baselines_smoke" if args.smoke else ".external_baselines_staging"
    )
    if staging.resolve().parent != RESULTS.resolve():
        raise AssertionError("Staging directory escaped results.")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    print(f"[device] {device}", flush=True)
    print("[data] rebuilding locked PowerWash cohort", flush=True)
    frame = ibd.prepare_frame(
        ibd.load_action_sample(
            args.database,
            args.sample_players,
            args.player_offset,
            args.action_per_class,
            args.max_gap_minutes,
        )
    )
    split = ibd.make_split(frame, args.split_seed)
    bundle = ibd.build_multitask_bundle(frame, split)
    fingerprints = {
        "dataset_sha256": ibd.frame_fingerprint(frame),
        "input_sha256": hashlib.sha256(
            np.ascontiguousarray(bundle.input_matrix).tobytes()
        ).hexdigest(),
        "split_sha256": hashlib.sha256(
            split.train.tobytes() + split.validation.tobytes() + split.test.tobytes()
        ).hexdigest(),
    }
    if not args.smoke and fingerprints != LOCKED_FINGERPRINTS:
        raise AssertionError(
            f"Locked protocol fingerprint mismatch: {fingerprints} != {LOCKED_FINGERPRINTS}"
        )
    y = ibd.labels_to_indices(frame["action"])
    truth = y[split.test]
    players = frame.iloc[split.test]["pid"].astype(str).to_numpy(dtype=object)
    sequence_index = make_sequence_index(frame, args.seq_len)
    assert_split_sequence_isolation(split, sequence_index)
    sequence_matrix = bundle.input_matrix[sequence_index.contexts].astype(np.float32)
    next_observation_matrix = bundle.input_matrix[sequence_index.next_rows].astype(np.float32)
    current_conditions, sequence_conditions, perturbation_metadata = robustness_inputs(
        bundle, split, sequence_index, args.split_seed
    )
    strengthened_candidate = {
        candidate.candidate_id: candidate
        for candidate in strengthened.refinement_candidates()
    }["A17"]
    parameter_cap = sum(
        parameter.numel()
        for parameter in strengthened.TemporalIBDNetwork(
            bundle.input_matrix.shape[1], len(ibd.LABELS), strengthened_candidate
        ).parameters()
    )
    architectures = {
        name: select_architecture(
            name, bundle.input_matrix.shape[1], args.seq_len, parameter_cap
        )
        for name in args.models
        if name != "HGB"
    }
    print(
        f"[protocol] rows={len(frame)} players={frame['pid'].nunique()} "
        f"input={bundle.input_matrix.shape[1]} sequence={args.seq_len} cap={parameter_cap}",
        flush=True,
    )
    for name, architecture in architectures.items():
        print(
            f"[capacity] {name} params={architecture.trainable_parameters} "
            f"architecture={architecture.parameters}",
            flush=True,
        )
    seeds = [
        args.split_seed + 1009 * (index + 1) for index in range(args.evaluation_seeds)
    ]
    reference_probabilities, reference_seed_metrics = load_reference_probabilities(
        frame, split, y, seeds
    )
    probabilities: dict[str, list[np.ndarray]] = dict(reference_probabilities)
    seed_metric_rows = reference_seed_metrics.to_dict("records")
    trial_rows: list[dict[str, Any]] = []
    robustness_seed_rows = strengthened_reference_robustness(
        bundle,
        split,
        sequence_index,
        current_conditions,
        sequence_conditions,
        truth,
        seeds,
        reference_probabilities,
        device,
    )
    prediction_frames: list[pd.DataFrame] = []
    for model in REFERENCE_MODELS:
        for seed, probability in zip(seeds, probabilities[model], strict=True):
            prediction_frames.append(
                make_prediction_frame(model, seed, frame, split, truth, probability)
            )

    selected_trials: dict[str, int] = {}
    selected_hyperparameters: dict[str, dict[str, float]] = {}
    fitted_tree_nodes = 0
    sequence_tensor = torch.from_numpy(sequence_matrix).to(device)
    next_observation_tensor = torch.from_numpy(next_observation_matrix).to(device)
    next_mask_tensor = torch.from_numpy(sequence_index.next_mask).to(device)

    for model_name in args.models:
        print(f"[tune] {model_name}", flush=True)
        candidate_rows: list[dict[str, Any]] = []
        if model_name == "HGB":
            grid: list[dict[str, float]] = HGB_TRIALS[: args.tuning_trials]
            for trial, hyperparameters in enumerate(grid, start=1):
                started_trial = time.perf_counter()
                model = hgb_model(
                    hyperparameters, args.boosting_rounds, args.split_seed
                )
                model.fit(bundle.input_matrix[split.train], y[split.train])
                validation_probability = model.predict_proba(
                    bundle.input_matrix[split.validation]
                )
                row = {
                    "model": model_name,
                    "trial": trial,
                    "seed": args.split_seed,
                    "trainable_parameters": np.nan,
                    "tree_nodes": hgb_tree_nodes(model),
                    "best_epoch": args.boosting_rounds,
                    "training_seconds": time.perf_counter() - started_trial,
                    **hyperparameters,
                    **validation_metrics(y[split.validation], validation_probability),
                }
                candidate_rows.append(row)
                trial_rows.append(row)
        else:
            grid = []
            for trial_index, base in enumerate(
                TORCH_TRIALS[: args.tuning_trials], start=1
            ):
                hyperparameters = dict(base)
                if model_name == "RSSM":
                    hyperparameters.update(RSSM_AUXILIARY_TRIALS[trial_index - 1])
                grid.append(hyperparameters)
                training = train_torch_model(
                    model_name,
                    architectures[model_name],
                    sequence_tensor,
                    next_observation_tensor,
                    next_mask_tensor,
                    y,
                    split,
                    args.split_seed,
                    hyperparameters,
                    args.epochs,
                    args.batch_size,
                    device,
                )
                row = {
                    "model": model_name,
                    "trial": trial_index,
                    "seed": args.split_seed,
                    "trainable_parameters": architectures[model_name].trainable_parameters,
                    "tree_nodes": np.nan,
                    "best_epoch": training.best_epoch,
                    "training_seconds": training.training_seconds,
                    **hyperparameters,
                    "validation_accuracy": np.nan,
                    "validation_macro_f1": training.validation_macro_f1,
                    "validation_log_loss": training.validation_log_loss,
                }
                candidate_rows.append(row)
                trial_rows.append(row)
                del training.model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        best = sorted(
            candidate_rows,
            key=lambda row: (
                -float(row["validation_macro_f1"]),
                float(row["validation_log_loss"]),
                int(row["trial"]),
            ),
        )[0]
        selected_trial = int(best["trial"])
        selected_trials[model_name] = selected_trial
        selected_hyperparameters[model_name] = dict(grid[selected_trial - 1])
        print(
            f"[select] {model_name} trial={selected_trial} "
            f"val_f1={best['validation_macro_f1']:.4f}",
            flush=True,
        )

        model_probabilities: list[np.ndarray] = []
        selected_parameters = selected_hyperparameters[model_name]
        for seed in seeds:
            print(f"[final] {model_name} seed={seed}", flush=True)
            if model_name == "HGB":
                run_started = time.perf_counter()
                fitted = hgb_model(
                    selected_parameters, args.boosting_rounds, seed
                )
                fitted.fit(bundle.input_matrix[split.train], y[split.train])
                training_seconds = time.perf_counter() - run_started
                validation_probability = fitted.predict_proba(
                    bundle.input_matrix[split.validation]
                )
                probability = fitted.predict_proba(bundle.input_matrix[split.test])
                fitted_tree_nodes = hgb_tree_nodes(fitted)
                best_epoch = args.boosting_rounds
                validation = validation_metrics(
                    y[split.validation], validation_probability
                )
                for condition_order, condition in enumerate(CONDITION_ORDER):
                    condition_probability = fitted.predict_proba(
                        current_conditions[condition]
                    )
                    robustness_seed_rows.append(
                        {
                            "model": model_name,
                            "seed": seed,
                            "condition_order": condition_order,
                            "condition": condition,
                            **probability_metrics(truth, condition_probability),
                        }
                    )
            else:
                training = train_torch_model(
                    model_name,
                    architectures[model_name],
                    sequence_tensor,
                    next_observation_tensor,
                    next_mask_tensor,
                    y,
                    split,
                    seed,
                    selected_parameters,
                    args.epochs,
                    args.batch_size,
                    device,
                )
                fitted = training.model
                probability = predict_torch(
                    fitted, sequence_tensor, split.test, args.batch_size, device
                )
                training_seconds = training.training_seconds
                best_epoch = training.best_epoch
                validation = {
                    "validation_accuracy": np.nan,
                    "validation_macro_f1": training.validation_macro_f1,
                    "validation_log_loss": training.validation_log_loss,
                }
                for condition_order, condition in enumerate(CONDITION_ORDER):
                    condition_probability = predict_torch(
                        fitted,
                        sequence_conditions[condition],
                        None,
                        args.batch_size,
                        device,
                    )
                    robustness_seed_rows.append(
                        {
                            "model": model_name,
                            "seed": seed,
                            "condition_order": condition_order,
                            "condition": condition,
                            **probability_metrics(truth, condition_probability),
                        }
                    )
            metrics = full_test_metrics(frame, split, y, probability)
            seed_metric_rows.append(
                {
                    "model": model_name,
                    "family": MODEL_FAMILIES[model_name],
                    "seed": seed,
                    "source": "fixed-budget external protocol",
                    "best_epoch": best_epoch,
                    "training_seconds": training_seconds,
                    **validation,
                    **metrics,
                }
            )
            model_probabilities.append(probability.astype(np.float64))
            prediction_frames.append(
                make_prediction_frame(model_name, seed, frame, split, truth, probability)
            )
            del fitted
            if model_name != "HGB":
                del training
            if device.type == "cuda":
                torch.cuda.empty_cache()
        probabilities[model_name] = model_probabilities

    if args.smoke and set(args.models) != set(EXTERNAL_MODELS):
        print(f"[smoke] completed subset {args.models}; outputs retained in {staging}")
        pd.DataFrame(trial_rows).to_csv(
            staging / "external_baselines_trials.csv", index=False
        )
        pd.DataFrame(seed_metric_rows).to_csv(
            staging / "external_baselines_seed_metrics.csv", index=False
        )
        return
    missing_models = set(EXTERNAL_MODELS) - set(probabilities)
    if missing_models:
        raise AssertionError(f"Formal output is missing models: {sorted(missing_models)}")

    protocol = protocol_audit_rows(
        args, parameter_cap, architectures, selected_trials, fitted_tree_nodes
    )
    seed_metrics = pd.DataFrame(seed_metric_rows)
    results = summarize_results(
        seed_metrics, probabilities, frame, split, y, protocol
    )
    significance = build_significance(
        seed_metrics,
        probabilities,
        truth,
        players,
        args.bootstrap_repetitions,
        args.split_seed,
    )
    robustness_seed_metrics = pd.DataFrame(robustness_seed_rows)
    robustness = summarize_robustness(robustness_seed_metrics)
    figure_data = figure_source_data(results, significance, robustness)
    prediction_frame = pd.concat(prediction_frames, ignore_index=True)
    if prediction_frame.duplicated(["model", "seed", "row_index"]).any():
        raise AssertionError("Duplicate row-level predictions detected.")
    metadata = {
        "canonical": not args.smoke,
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
        "fingerprints": fingerprints,
        "sequence_sha256": sequence_index.fingerprint,
        "sequence_length": args.seq_len,
        "sequence_padding": "left edge replication; current row is final token",
        "parameter_cap": parameter_cap,
        "architectures": {
            name: {
                "parameters": architecture.parameters,
                "trainable_parameters": architecture.trainable_parameters,
            }
            for name, architecture in architectures.items()
        },
        "selected_trials": selected_trials,
        "selected_hyperparameters": selected_hyperparameters,
        "evaluation_seeds": seeds,
        "tuning_trials": args.tuning_trials,
        "epochs_or_rounds": args.epochs,
        "boosting_rounds": args.boosting_rounds,
        "batch_size": args.batch_size,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "perturbations": perturbation_metadata,
        "itransformer_commit": git_commit(ITRANSFORMER_ROOT),
        "device": str(device),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "sklearn": __import__("sklearn").__version__,
        "runtime_seconds": time.perf_counter() - started,
    }

    results.to_csv(staging / "external_baselines_results.csv", index=False)
    seed_metrics.to_csv(staging / "external_baselines_seed_metrics.csv", index=False)
    pd.DataFrame(trial_rows).to_csv(
        staging / "external_baselines_trials.csv", index=False
    )
    significance.to_csv(staging / "external_baselines_significance.csv", index=False)
    robustness.to_csv(staging / "external_baselines_robustness.csv", index=False)
    robustness_seed_metrics.to_csv(
        staging / "external_baselines_robustness_seed_metrics.csv", index=False
    )
    protocol.to_csv(staging / "external_baselines_protocol_audit.csv", index=False)
    figure_data.to_csv(staging / "external_baselines_figure_data.csv", index=False)
    prediction_frame.to_parquet(
        staging / "external_baselines_predictions.parquet",
        index=False,
        compression="zstd",
    )
    (staging / "external_baselines_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(
        staging / "external_baselines_report.md",
        args,
        results,
        significance,
        robustness,
        protocol,
        metadata,
    )
    write_source_manifest(staging / "external_baselines_SOURCE.md", metadata)
    plot_results(figure_data, staging / "external_baselines")
    if args.smoke:
        print(f"[smoke] complete; outputs retained in {staging}", flush=True)
    else:
        publish(staging)
        print(
            f"[done] external baselines published in {RESULTS} "
            f"after {metadata['runtime_seconds'] / 60.0:.1f} min",
            flush=True,
        )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
