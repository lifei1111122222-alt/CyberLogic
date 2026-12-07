"""Validation-only search for a stronger temporal IBD-OWM architecture.

The architecture split is deliberately different from the previously observed
canonical test split. Search and confirmation use train/validation players
only. The lockbox test rows are not evaluated in this phase.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
sys.path.insert(0, str(SCRIPTS))

import run_external_baselines as external  # noqa: E402
import run_ibd_ablation as ibd  # noqa: E402


TASKS = ("D", "I", "B", "OWM", "G")
OUTPUTS = (
    "architecture_study_search.csv",
    "architecture_study_confirmation.csv",
    "architecture_study_selection.csv",
    "architecture_study_tree_baseline.csv",
    "architecture_study_metadata.json",
    "architecture_study_report.md",
)
REFINEMENT_OUTPUTS = (
    "architecture_study_refinement.csv",
    "architecture_study_paired_confirmation.csv",
    "architecture_study_refinement_selection.csv",
    "architecture_study_refinement_metadata.json",
    "architecture_study_refinement_report.md",
)
FINAL_OUTPUTS = (
    "architecture_study_final.csv",
    "architecture_study_final_significance.csv",
    "architecture_study_final_predictions.parquet",
    "architecture_study_final_metadata.json",
    "architecture_study_final_report.md",
)
REPLICATION_OUTPUTS = (
    "architecture_study_replication.csv",
    "architecture_study_replication_significance.csv",
    "architecture_study_replication_predictions.parquet",
    "architecture_study_replication_metadata.json",
    "architecture_study_replication_report.md",
)


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    sequence_length: int
    model_dim: int
    residual_blocks: int
    gru_layers: int
    module_dim: int
    dropout: float
    learning_rate: float
    weight_decay: float
    batch_size: int
    label_smoothing: float
    use_tree_prior: bool
    weight_I: float
    weight_B: float
    weight_OWM: float
    weight_G: float
    detach_latent_input: bool = False
    auxiliary_decay: bool = False
    use_semantic_feedback: bool = False
    # "both" is the canonical A17 path. The other modes support the HGB
    # fairness audit without changing the network capacity.
    tree_prior_mode: str = "both"

    def loss_weights(self) -> dict[str, float]:
        return {
            "D": 1.0,
            "I": self.weight_I,
            "B": self.weight_B,
            "OWM": self.weight_OWM,
            "G": self.weight_G,
        }


def candidates() -> list[Candidate]:
    decision = (0.20, 0.025, 0.030, 0.005)
    moderate = (0.12, 0.030, 0.080, 0.040)
    balanced = (0.12, 0.015, 0.200, 0.200)
    rows = [
        ("A01", 8, 96, 2, 1, 48, 0.10, 5e-4, 1e-4, 256, 0.02, False, decision),
        ("A02", 8, 96, 2, 1, 48, 0.10, 5e-4, 1e-4, 256, 0.02, True, decision),
        ("A03", 12, 128, 2, 1, 64, 0.12, 4e-4, 1e-4, 256, 0.02, True, decision),
        ("A04", 16, 128, 3, 2, 64, 0.15, 3e-4, 1e-4, 256, 0.03, True, decision),
        ("A05", 16, 128, 3, 2, 64, 0.15, 3e-4, 1e-4, 256, 0.03, False, decision),
        ("A06", 12, 160, 3, 2, 80, 0.15, 3e-4, 1e-4, 256, 0.02, True, decision),
        ("A07", 16, 160, 3, 2, 80, 0.18, 2e-4, 1e-4, 256, 0.03, True, moderate),
        ("A08", 8, 128, 2, 1, 64, 0.20, 7e-4, 1e-5, 512, 0.00, True, moderate),
        ("A09", 12, 128, 2, 2, 64, 0.20, 5e-4, 1e-5, 512, 0.02, True, balanced),
        ("A10", 16, 192, 3, 2, 96, 0.20, 2e-4, 1e-4, 256, 0.03, True, moderate),
        ("A11", 8, 160, 2, 1, 64, 0.10, 4e-4, 1e-5, 256, 0.02, False, moderate),
        ("A12", 16, 96, 3, 2, 48, 0.12, 4e-4, 1e-4, 256, 0.02, True, balanced),
    ]
    result = [
        Candidate(
            candidate_id=row[0],
            sequence_length=row[1],
            model_dim=row[2],
            residual_blocks=row[3],
            gru_layers=row[4],
            module_dim=row[5],
            dropout=row[6],
            learning_rate=row[7],
            weight_decay=row[8],
            batch_size=row[9],
            label_smoothing=row[10],
            use_tree_prior=row[11],
            weight_I=row[12][0],
            weight_B=row[12][1],
            weight_OWM=row[12][2],
            weight_G=row[12][3],
        )
        for row in rows
    ]
    lookup = {candidate.candidate_id: candidate for candidate in result}
    result.extend(
        [
            replace(
                lookup["A02"],
                candidate_id="A13",
                detach_latent_input=True,
            ),
            replace(
                lookup["A02"],
                candidate_id="A14",
                weight_I=0.08,
                weight_B=0.01,
                weight_OWM=0.01,
                weight_G=0.001,
                detach_latent_input=True,
                auxiliary_decay=True,
            ),
            replace(
                lookup["A03"],
                candidate_id="A15",
                weight_I=0.10,
                weight_B=0.015,
                weight_OWM=0.02,
                weight_G=0.002,
                detach_latent_input=True,
            ),
            replace(
                lookup["A03"],
                candidate_id="A16",
                detach_latent_input=True,
                auxiliary_decay=True,
            ),
        ]
    )
    return result


def refinement_candidates() -> list[Candidate]:
    lookup = {candidate.candidate_id: candidate for candidate in candidates()}
    return [
        replace(
            lookup["A02"], candidate_id="A17", use_semantic_feedback=True
        ),
        replace(
            lookup["A04"], candidate_id="A18", use_semantic_feedback=True
        ),
        replace(
            lookup["A07"], candidate_id="A19", use_semantic_feedback=True
        ),
        replace(
            lookup["A14"], candidate_id="A20", use_semantic_feedback=True
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ibd.DATA)
    parser.add_argument("--sample-players", type=int, default=2000)
    parser.add_argument("--player-offset", type=int, default=2000)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--max-gap-minutes", type=int, default=720)
    parser.add_argument("--split-seed", type=int, default=424242)
    parser.add_argument("--max-sequence-length", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--evaluation-interval", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--confirm-candidates", type=int, default=3)
    parser.add_argument("--confirm-seeds", type=int, default=3)
    parser.add_argument("--refine-seeds", type=int, default=5)
    parser.add_argument("--refine-candidates", type=int, default=3)
    parser.add_argument("--final-seeds", type=int, default=10)
    parser.add_argument("--bootstrap-repetitions", type=int, default=5000)
    parser.add_argument("--candidate-limit", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--phase",
        choices=["search", "refine", "final", "replicate", "report"],
        default="search",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 3 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(3 * width, width),
            nn.Dropout(dropout),
        )
        self.scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.block(x)


class TemporalConvBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(
            width,
            width,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )
        self.gate = nn.Conv1d(width, width, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        normalized = self.norm(x).transpose(1, 2)
        value = torch.tanh(self.conv(normalized))
        gate = torch.sigmoid(self.gate(normalized))
        update = self.dropout((value * gate).transpose(1, 2))
        return residual + self.scale * update


class TemporalIBDNetwork(nn.Module):
    def __init__(self, input_dim: int, classes: int, candidate: Candidate) -> None:
        super().__init__()
        width = candidate.model_dim
        module_dim = candidate.module_dim
        self.use_tree_prior = candidate.use_tree_prior
        self.tree_prior_mode = candidate.tree_prior_mode
        if self.tree_prior_mode not in {"none", "fusion", "late", "both"}:
            raise ValueError(f"Unknown tree prior mode: {self.tree_prior_mode}")
        if not self.use_tree_prior and self.tree_prior_mode != "none":
            self.tree_prior_mode = "none"
        self.detach_latent_input = candidate.detach_latent_input
        self.use_semantic_feedback = candidate.use_semantic_feedback
        self.input_norm = nn.LayerNorm(input_dim)
        self.token_projection = nn.Linear(input_dim, width)
        self.current_blocks = nn.ModuleList(
            [ResidualBlock(width, candidate.dropout) for _ in range(candidate.residual_blocks)]
        )
        self.temporal_blocks = nn.ModuleList(
            [
                TemporalConvBlock(width, 1, candidate.dropout),
                TemporalConvBlock(width, 2, candidate.dropout),
                TemporalConvBlock(width, 4, candidate.dropout),
            ]
        )
        self.recurrent = nn.GRU(
            width,
            width // 2,
            num_layers=candidate.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=candidate.dropout if candidate.gru_layers > 1 else 0.0,
        )
        self.query = nn.Linear(width, width)
        self.tree_embedding = nn.Linear(len(ibd.LABELS), width)
        self.tree_gate = nn.Linear(2 * width, width)
        self.fusion = nn.Sequential(
            nn.LayerNorm(4 * width),
            nn.Linear(4 * width, 2 * width),
            nn.GELU(),
            nn.Dropout(candidate.dropout),
            nn.Linear(2 * width, width),
        )
        self.shared_blocks = nn.ModuleList(
            [ResidualBlock(width, candidate.dropout) for _ in range(candidate.residual_blocks)]
        )
        self.intention_branch = nn.Sequential(
            nn.Linear(width, module_dim), nn.GELU(), nn.Dropout(candidate.dropout)
        )
        self.belief_branch = nn.Sequential(
            nn.Linear(width + module_dim, module_dim),
            nn.GELU(),
            nn.Dropout(candidate.dropout),
        )
        self.world_branch = nn.Sequential(
            nn.Linear(width + 2 * module_dim, module_dim),
            nn.GELU(),
            nn.Dropout(candidate.dropout),
        )
        self.governance_branch = nn.Sequential(
            nn.Linear(width + 3 * module_dim, module_dim),
            nn.GELU(),
            nn.Dropout(candidate.dropout),
        )
        self.intention_head = nn.Linear(module_dim, 5)
        self.belief_head = nn.Linear(module_dim, 2)
        self.world_head = nn.Linear(module_dim, 7)
        self.governance_head = nn.Linear(module_dim, 1)
        self.latent_projection = nn.Sequential(
            nn.LayerNorm(4 * module_dim),
            nn.Linear(4 * module_dim, width),
            nn.GELU(),
        )
        self.latent_gate = nn.Linear(2 * width, width)
        self.semantic_projection = nn.Sequential(
            nn.LayerNorm(15),
            nn.Linear(15, width),
            nn.GELU(),
        )
        self.semantic_gate = nn.Linear(2 * width, width)
        self.decision_block = ResidualBlock(width, candidate.dropout)
        self.decision_head = nn.Linear(width, classes)
        # Keep prior and no-prior controls identical at initialization; the
        # fairness experiment should isolate HGB information, not init scale.
        nn.init.normal_(self.decision_head.weight, std=0.005)
        nn.init.zeros_(self.decision_head.bias)

    @staticmethod
    def valid_mask(lengths: torch.Tensor, steps: int) -> torch.Tensor:
        effective = lengths.clamp(min=1, max=steps)
        positions = torch.arange(steps, device=lengths.device)[None, :]
        return positions >= (steps - effective[:, None])

    def forward(
        self,
        sequence: torch.Tensor,
        lengths: torch.Tensor,
        tree_logits: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        normalized = self.input_norm(sequence)
        tokens = self.token_projection(normalized)
        current = tokens[:, -1]
        for block in self.current_blocks:
            current = block(current)
        temporal = tokens
        for block in self.temporal_blocks:
            temporal = block(temporal)
        temporal, _ = self.recurrent(temporal)
        mask = self.valid_mask(lengths, temporal.shape[1])
        query = self.query(current)
        scores = torch.sum(temporal * query[:, None, :], dim=2) / math.sqrt(
            temporal.shape[2]
        )
        scores = scores.masked_fill(~mask, -1e4)
        attention = torch.softmax(scores, dim=1)
        pooled = torch.sum(attention[:, :, None] * temporal, dim=1)
        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1)
        mean = torch.sum(temporal * mask[:, :, None], dim=1) / denominator
        first_index = temporal.shape[1] - lengths.clamp(min=1, max=temporal.shape[1])
        first = temporal[
            torch.arange(temporal.shape[0], device=temporal.device), first_index
        ]
        delta = temporal[:, -1] - first
        shared = self.fusion(torch.cat([current, pooled, mean, delta], dim=1))
        use_tree_fusion = self.use_tree_prior and self.tree_prior_mode in {
            "fusion",
            "both",
        }
        if use_tree_fusion:
            tree = self.tree_embedding(tree_logits)
            shared = shared + torch.sigmoid(
                self.tree_gate(torch.cat([shared, tree], dim=1))
            ) * tree
        for block in self.shared_blocks:
            shared = block(shared)
        latent_source = shared.detach() if self.detach_latent_input else shared
        intention = self.intention_branch(latent_source)
        belief = self.belief_branch(torch.cat([latent_source, intention], dim=1))
        world = self.world_branch(torch.cat([latent_source, intention, belief], dim=1))
        governance = self.governance_branch(
            torch.cat([latent_source, intention, belief, world], dim=1)
        )
        latent = self.latent_projection(
            torch.cat([intention, belief, world, governance], dim=1)
        )
        intention_output = self.intention_head(intention)
        belief_output = self.belief_head(belief)
        world_output = self.world_head(world)
        governance_output = self.governance_head(governance)
        decision_state = shared + torch.sigmoid(
            self.latent_gate(torch.cat([shared, latent], dim=1))
        ) * latent
        if self.use_semantic_feedback:
            semantic = self.semantic_projection(
                torch.cat(
                    [
                        torch.softmax(intention_output, dim=1),
                        belief_output,
                        world_output,
                        governance_output,
                    ],
                    dim=1,
                )
            )
            decision_state = decision_state + torch.sigmoid(
                self.semantic_gate(torch.cat([shared, semantic], dim=1))
            ) * semantic
        neural_logits = self.decision_head(self.decision_block(decision_state))
        use_tree_late = self.use_tree_prior and self.tree_prior_mode in {
            "late",
            "both",
        }
        decision = neural_logits + tree_logits if use_tree_late else neural_logits
        return {
            "decision": decision,
            "intention": intention_output,
            "belief": belief_output,
            "world": world_output,
            "governance": governance_output,
            "shared_state": shared,
            "intention_state": intention,
        }


def clean_outputs(phase: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    names = {
        "search": OUTPUTS,
        "refine": REFINEMENT_OUTPUTS,
        "final": FINAL_OUTPUTS,
        "replicate": REPLICATION_OUTPUTS,
    }[phase]
    for name in names:
        path = RESULTS / name
        if path.exists():
            path.unlink()


def seed_everything(seed: int) -> None:
    ibd.seed_everything(seed)


def array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def build_tree_prior(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    matrix: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, float], HistGradientBoostingClassifier]:
    probabilities = np.zeros((len(frame), len(ibd.LABELS)), dtype=np.float64)
    train_rows = np.asarray(split.train, dtype=np.int64)
    groups = frame.iloc[train_rows]["pid"].astype(str).to_numpy()
    splitter = GroupKFold(n_splits=5)
    started = time.perf_counter()

    def make_model(model_seed: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.06,
            max_iter=100,
            max_leaf_nodes=31,
            min_samples_leaf=16,
            l2_regularization=0.10,
            class_weight="balanced",
            early_stopping=False,
            random_state=model_seed,
        )

    for fold, (fit_relative, holdout_relative) in enumerate(
        splitter.split(train_rows, y[train_rows], groups=groups)
    ):
        fit_rows = train_rows[fit_relative]
        holdout_rows = train_rows[holdout_relative]
        model = make_model(seed + fold)
        model.fit(matrix[fit_rows], y[fit_rows])
        probabilities[holdout_rows] = model.predict_proba(matrix[holdout_rows])
    final_model = make_model(seed + 100)
    final_model.fit(matrix[train_rows], y[train_rows])
    probabilities[split.validation] = final_model.predict_proba(matrix[split.validation])
    probabilities[split.test] = final_model.predict_proba(matrix[split.test])
    if np.any(probabilities[train_rows].sum(axis=1) <= 0):
        raise RuntimeError("Tree OOF predictions are incomplete.")
    probabilities = np.clip(probabilities, 1e-7, 1.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    logits = np.log(probabilities)
    logits -= logits.mean(axis=1, keepdims=True)
    validation_prediction = probabilities[split.validation].argmax(axis=1)
    metrics = {
        "validation_accuracy": float(
            accuracy_score(y[split.validation], validation_prediction)
        ),
        "validation_macro_f1": float(
            f1_score(
                y[split.validation],
                validation_prediction,
                average="macro",
                zero_division=0,
            )
        ),
        "validation_log_loss": float(
            log_loss(
                y[split.validation],
                probabilities[split.validation],
                labels=np.arange(len(ibd.LABELS)),
            )
        ),
        "training_seconds": time.perf_counter() - started,
    }
    return logits.astype(np.float32), metrics, final_model


def build_data_from_components(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    bundle: ibd.MultiTaskBundle,
    y: np.ndarray,
    max_sequence_length: int,
    split_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Build one leakage-audited A17 tensor bundle from domain components."""

    sequence_index = external.make_sequence_index(frame, max_sequence_length)
    external.assert_split_sequence_isolation(split, sequence_index)
    sequence = bundle.input_matrix[sequence_index.contexts].astype(np.float32)
    tree_logits, tree_metrics, tree_model = build_tree_prior(
        frame, split, bundle.input_matrix, y, split_seed
    )
    tensors = {
        "sequence": torch.as_tensor(sequence, dtype=torch.float32, device=device),
        "lengths": torch.as_tensor(
            sequence_index.lengths, dtype=torch.long, device=device
        ),
        "tree_logits": torch.as_tensor(tree_logits, dtype=torch.float32, device=device),
        "y": torch.as_tensor(y, dtype=torch.long, device=device),
        "belief": torch.as_tensor(bundle.belief_target, dtype=torch.float32, device=device),
        "belief_mask": torch.as_tensor(bundle.belief_mask, dtype=torch.bool, device=device),
        "intention": torch.as_tensor(bundle.intention_target, dtype=torch.long, device=device),
        "intention_mask": torch.as_tensor(bundle.intention_mask, dtype=torch.bool, device=device),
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
    intention_rows = split.train[bundle.intention_mask[split.train]]
    intention_counts = np.bincount(
        bundle.intention_target[intention_rows], minlength=5
    ).astype(float)
    intention_weights = intention_counts.sum() / np.maximum(intention_counts, 1.0)
    intention_weights = np.clip(intention_weights / intention_weights.mean(), 0.25, 4.0)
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
            intention_weights, dtype=torch.float32, device=device
        ),
        "tree_metrics": tree_metrics,
        "tree_model": tree_model,
        "device": device,
    }


def replace_multitask_bundle(
    data: dict[str, Any], bundle: ibd.MultiTaskBundle
) -> dict[str, Any]:
    """Reuse observable sequence/tree inputs while replacing supervised targets."""

    replaced = dict(data)
    replaced["bundle"] = bundle
    tensors = dict(data["tensors"])
    device = data["device"]
    tensors.update(
        {
            "belief": torch.as_tensor(
                bundle.belief_target, dtype=torch.float32, device=device
            ),
            "belief_mask": torch.as_tensor(
                bundle.belief_mask, dtype=torch.bool, device=device
            ),
            "intention": torch.as_tensor(
                bundle.intention_target, dtype=torch.long, device=device
            ),
            "intention_mask": torch.as_tensor(
                bundle.intention_mask, dtype=torch.bool, device=device
            ),
            "world": torch.as_tensor(
                bundle.world_target, dtype=torch.float32, device=device
            ),
            "world_mask": torch.as_tensor(
                bundle.world_mask, dtype=torch.bool, device=device
            ),
            "governance": torch.as_tensor(
                bundle.governance_target, dtype=torch.float32, device=device
            ),
            "governance_mask": torch.as_tensor(
                bundle.governance_mask, dtype=torch.bool, device=device
            ),
        }
    )
    replaced["tensors"] = tensors
    intention_rows = data["split"].train[
        bundle.intention_mask[data["split"].train]
    ]
    intention_counts = np.bincount(
        bundle.intention_target[intention_rows], minlength=5
    ).astype(float)
    intention_weights = intention_counts.sum() / np.maximum(intention_counts, 1.0)
    intention_weights = np.clip(
        intention_weights / intention_weights.mean(), 0.25, 4.0
    )
    replaced["intention_weights"] = torch.as_tensor(
        intention_weights, dtype=torch.float32, device=device
    )
    return replaced


def load_data(args: argparse.Namespace) -> dict[str, Any]:
    device = ibd.select_device(args.device)
    frame = ibd.load_action_sample(
        args.database,
        args.sample_players,
        args.player_offset,
        args.action_per_class,
        args.max_gap_minutes,
    )
    split = ibd.make_split(frame, args.split_seed)
    bundle = ibd.build_multitask_bundle(frame, split)
    y = ibd.labels_to_indices(frame["action"])
    return build_data_from_components(
        frame,
        split,
        bundle,
        y,
        args.max_sequence_length,
        args.split_seed,
        device,
    )


def batch_losses(
    output: dict[str, torch.Tensor],
    batch: torch.Tensor,
    data: dict[str, Any],
    action_criterion: nn.Module,
    intention_criterion: nn.Module,
) -> dict[str, torch.Tensor]:
    tensors = data["tensors"]
    losses = {"D": action_criterion(output["decision"], tensors["y"][batch])}
    selected = tensors["intention_mask"][batch]
    losses["I"] = (
        intention_criterion(
            output["intention"][selected], tensors["intention"][batch][selected]
        )
        if selected.any()
        else output["intention"].sum() * 0.0
    )
    selected = tensors["belief_mask"][batch].all(dim=1)
    losses["B"] = (
        torch.mean((output["belief"][selected] - tensors["belief"][batch][selected]) ** 2)
        if selected.any()
        else output["belief"].sum() * 0.0
    )
    selected = tensors["world_mask"][batch].all(dim=1)
    losses["OWM"] = (
        torch.mean((output["world"][selected] - tensors["world"][batch][selected]) ** 2)
        if selected.any()
        else output["world"].sum() * 0.0
    )
    selected = tensors["governance_mask"][batch].all(dim=1)
    losses["G"] = (
        torch.mean(
            (output["governance"][selected] - tensors["governance"][batch][selected]) ** 2
        )
        if selected.any()
        else output["governance"].sum() * 0.0
    )
    return losses


@torch.no_grad()
def evaluate(
    model: TemporalIBDNetwork,
    indices: np.ndarray,
    candidate: Candidate,
    data: dict[str, Any],
) -> dict[str, float]:
    model.eval()
    tensors = data["tensors"]
    probabilities: list[np.ndarray] = []
    intentions: list[np.ndarray] = []
    beliefs: list[np.ndarray] = []
    worlds: list[np.ndarray] = []
    governances: list[np.ndarray] = []
    evaluation_batch = max(512, candidate.batch_size)
    for start in range(0, len(indices), evaluation_batch):
        selected_np = indices[start : start + evaluation_batch]
        selected = torch.as_tensor(
            selected_np, dtype=torch.long, device=data["device"]
        )
        sequence = tensors["sequence"][selected, -candidate.sequence_length :]
        lengths = tensors["lengths"][selected].clamp(max=candidate.sequence_length)
        output = model(sequence, lengths, tensors["tree_logits"][selected])
        probabilities.append(torch.softmax(output["decision"], dim=1).cpu().numpy())
        intentions.append(torch.softmax(output["intention"], dim=1).cpu().numpy())
        beliefs.append(output["belief"].cpu().numpy())
        worlds.append(output["world"].cpu().numpy())
        governances.append(output["governance"].cpu().numpy())
    probability = np.concatenate(probabilities)
    intention = np.concatenate(intentions)
    belief = np.concatenate(beliefs)
    world = np.concatenate(worlds)
    governance = np.concatenate(governances)
    truth = data["y"][indices]
    prediction = probability.argmax(axis=1)
    bundle = data["bundle"]
    intention_mask = bundle.intention_mask[indices]
    belief_mask = bundle.belief_mask[indices]
    world_mask = bundle.world_mask[indices]
    governance_mask = bundle.governance_mask[indices]
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(
            f1_score(truth, prediction, average="macro", zero_division=0)
        ),
        "log_loss": float(
            log_loss(truth, probability, labels=np.arange(len(ibd.LABELS)))
        ),
        "intention_macro_f1": float(
            f1_score(
                bundle.intention_target[indices][intention_mask],
                intention[intention_mask].argmax(axis=1),
                labels=np.arange(5),
                average="macro",
                zero_division=0,
            )
        ),
        "belief_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        belief[belief_mask]
                        - bundle.belief_target[indices][belief_mask]
                    )
                    ** 2
                )
            )
        ),
        "owm_rmse": float(
            np.sqrt(
                np.mean(
                    (world[world_mask] - bundle.world_target[indices][world_mask]) ** 2
                )
            )
        ),
        "governance_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        governance[governance_mask]
                        - bundle.governance_target[indices][governance_mask]
                    )
                    ** 2
                )
            )
        ),
    }


@torch.no_grad()
def predict_outputs(
    model: TemporalIBDNetwork,
    indices: np.ndarray,
    candidate: Candidate,
    data: dict[str, Any],
) -> dict[str, np.ndarray]:
    model.eval()
    tensors = data["tensors"]
    collected: dict[str, list[np.ndarray]] = {
        "decision": [],
        "intention": [],
        "belief": [],
        "world": [],
        "governance": [],
        "shared_state": [],
        "intention_state": [],
    }
    evaluation_batch = max(512, candidate.batch_size)
    for start in range(0, len(indices), evaluation_batch):
        selected = torch.as_tensor(
            indices[start : start + evaluation_batch],
            dtype=torch.long,
            device=data["device"],
        )
        output = model(
            tensors["sequence"][selected, -candidate.sequence_length :],
            tensors["lengths"][selected].clamp(max=candidate.sequence_length),
            tensors["tree_logits"][selected],
        )
        collected["decision"].append(
            torch.softmax(output["decision"], dim=1).cpu().numpy()
        )
        collected["intention"].append(
            torch.softmax(output["intention"], dim=1).cpu().numpy()
        )
        for key in (
            "belief",
            "world",
            "governance",
            "shared_state",
            "intention_state",
        ):
            collected[key].append(output[key].cpu().numpy())
    return {key: np.concatenate(values) for key, values in collected.items()}


@torch.no_grad()
def predict_arrays(
    model: TemporalIBDNetwork,
    sequence: np.ndarray,
    lengths: np.ndarray,
    tree_logits: np.ndarray,
    candidate: Candidate,
    device: torch.device,
    batch_size: int | None = None,
) -> dict[str, np.ndarray]:
    """Run A17 on explicitly supplied current-or-past observable arrays."""

    model.eval()
    collected: dict[str, list[np.ndarray]] = {
        "decision": [],
        "intention": [],
        "belief": [],
        "world": [],
        "governance": [],
        "shared_state": [],
        "intention_state": [],
    }
    evaluation_batch = batch_size or max(512, candidate.batch_size)
    for start in range(0, len(sequence), evaluation_batch):
        stop = min(len(sequence), start + evaluation_batch)
        sequence_tensor = torch.as_tensor(
            sequence[start:stop, -candidate.sequence_length :],
            dtype=torch.float32,
            device=device,
        )
        length_tensor = torch.as_tensor(
            lengths[start:stop], dtype=torch.long, device=device
        ).clamp(max=candidate.sequence_length)
        tree_tensor = torch.as_tensor(
            tree_logits[start:stop], dtype=torch.float32, device=device
        )
        output = model(sequence_tensor, length_tensor, tree_tensor)
        collected["decision"].append(
            torch.softmax(output["decision"], dim=1).cpu().numpy()
        )
        collected["intention"].append(
            torch.softmax(output["intention"], dim=1).cpu().numpy()
        )
        for key in (
            "belief",
            "world",
            "governance",
            "shared_state",
            "intention_state",
        ):
            collected[key].append(output[key].cpu().numpy())
    return {key: np.concatenate(values) for key, values in collected.items()}


def probability_to_centered_logits(probability: np.ndarray) -> np.ndarray:
    probability = np.asarray(probability, dtype=np.float64)
    probability = np.clip(probability, 1e-7, 1.0)
    probability /= probability.sum(axis=1, keepdims=True)
    logits = np.log(probability)
    logits -= logits.mean(axis=1, keepdims=True)
    return logits.astype(np.float32)


def load_strengthened_checkpoint(
    path: Path, input_dim: int, device: torch.device
) -> tuple[TemporalIBDNetwork, Candidate, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    candidate = Candidate(**payload["candidate"])
    model = TemporalIBDNetwork(input_dim, len(ibd.LABELS), candidate)
    model.load_state_dict(payload["state_dict"])
    model = model.to(device)
    model.eval()
    metadata = {
        key: value for key, value in payload.items() if key != "state_dict"
    }
    return model, candidate, metadata


def predict_decision(
    model: TemporalIBDNetwork,
    indices: np.ndarray,
    candidate: Candidate,
    data: dict[str, Any],
) -> np.ndarray:
    return predict_outputs(model, indices, candidate, data)["decision"]


def decision_metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    probability = np.asarray(probability, dtype=np.float64)
    probability = np.clip(probability, 1e-12, 1.0)
    probability /= probability.sum(axis=1, keepdims=True)
    prediction = probability.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(
            f1_score(truth, prediction, average="macro", zero_division=0)
        ),
        "log_loss": float(
            log_loss(truth, probability, labels=np.arange(len(ibd.LABELS)))
        ),
    }


def train_one(
    data: dict[str, Any],
    candidate: Candidate,
    active_modules: set[str],
    seed: int,
    epochs: int,
    evaluation_interval: int,
    patience: int,
) -> tuple[TemporalIBDNetwork, dict[str, float]]:
    seed_everything(seed)
    model = TemporalIBDNetwork(
        data["bundle"].input_matrix.shape[1], len(ibd.LABELS), candidate
    ).to(data["device"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=candidate.learning_rate,
        weight_decay=candidate.weight_decay,
    )
    warmup_epochs = min(5, max(1, epochs // 10))

    def learning_rate_scale(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_scale)
    action_criterion = nn.CrossEntropyLoss(
        weight=data["action_weights"], label_smoothing=candidate.label_smoothing
    )
    intention_criterion = nn.CrossEntropyLoss(weight=data["intention_weights"])
    train_rows = torch.as_tensor(
        data["split"].train, dtype=torch.long, device=data["device"]
    )
    generator = torch.Generator(device=data["device"].type)
    generator.manual_seed(seed)
    weights = candidate.loss_weights()
    best_state: dict[str, torch.Tensor] | None = None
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
            sequence = data["tensors"]["sequence"][
                batch, -candidate.sequence_length :
            ]
            lengths = data["tensors"]["lengths"][batch].clamp(
                max=candidate.sequence_length
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(
                sequence, lengths, data["tensors"]["tree_logits"][batch]
            )
            losses = batch_losses(
                output, batch, data, action_criterion, intention_criterion
            )
            auxiliary_factor = 1.0
            if candidate.auxiliary_decay:
                progress = (epoch - 1) / max(1, epochs - 1)
                auxiliary_factor = 0.10 + 0.90 * 0.5 * (
                    1.0 + math.cos(math.pi * progress)
                )
            loss = losses["D"]
            for task in active_modules - {"D"}:
                loss = loss + losses[task] * weights[task] * auxiliary_factor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        if epoch != epochs and epoch % max(1, evaluation_interval) != 0:
            continue
        validation = evaluate(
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
            best_metrics = validation
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None or best_metrics is None:
        raise RuntimeError("No validation checkpoint was produced.")
    model.load_state_dict(best_state)
    result = dict(best_metrics)
    result.update(
        {
            "best_epoch": float(best_epoch),
            "epochs_run": float(epoch),
            "training_seconds": time.perf_counter() - started,
            "parameter_count": float(
                sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                )
            ),
        }
    )
    return model, result


def run_row(
    model_name: str,
    record_type: str,
    candidate: Candidate,
    seed: int,
    metrics: dict[str, float],
) -> dict[str, Any]:
    return {
        "model": model_name,
        "record_type": record_type,
        "seed": seed,
        **asdict(candidate),
        **{f"validation_{key}": value for key, value in metrics.items()},
    }


def rank_candidates(frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    subset = frame[frame["model"] == model_name]
    summary = subset.groupby("candidate_id", as_index=False).agg(
        validation_macro_f1_mean=("validation_macro_f1", "mean"),
        validation_macro_f1_std=("validation_macro_f1", "std"),
        validation_accuracy_mean=("validation_accuracy", "mean"),
        validation_log_loss_mean=("validation_log_loss", "mean"),
        validation_intention_macro_f1_mean=(
            "validation_intention_macro_f1",
            "mean",
        ),
        validation_belief_rmse_mean=("validation_belief_rmse", "mean"),
        validation_owm_rmse_mean=("validation_owm_rmse", "mean"),
        validation_governance_rmse_mean=("validation_governance_rmse", "mean"),
        parameter_count=("validation_parameter_count", "first"),
        training_seconds_mean=("validation_training_seconds", "mean"),
    )
    return summary.sort_values(
        ["validation_macro_f1_mean", "validation_log_loss_mean"],
        ascending=[False, True],
    )


def run_search(
    args: argparse.Namespace, data: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    search_rows: list[dict[str, Any]] = []
    candidate_list = candidates()
    if args.candidate_limit > 0:
        candidate_list = candidate_list[: args.candidate_limit]
    search_seed = args.split_seed + 1009
    for model_name, modules in (("D", {"D"}), ("Full", set(TASKS))):
        for candidate in candidate_list:
            print(
                f"[search] model={model_name} candidate={candidate.candidate_id}",
                flush=True,
            )
            model, metrics = train_one(
                data,
                candidate,
                modules,
                search_seed,
                args.epochs,
                args.evaluation_interval,
                args.patience,
            )
            search_rows.append(
                run_row(model_name, "search", candidate, search_seed, metrics)
            )
            del model
            if data["device"].type == "cuda":
                torch.cuda.empty_cache()
    search = pd.DataFrame(search_rows)
    selected_ids: dict[str, list[str]] = {}
    for model_name in ("D", "Full"):
        ranked = rank_candidates(search, model_name)
        selected_ids[model_name] = list(
            ranked.head(args.confirm_candidates)["candidate_id"]
        )
    lookup = {candidate.candidate_id: candidate for candidate in candidate_list}
    confirmation_rows: list[dict[str, Any]] = []
    confirmation_seeds = [
        args.split_seed + 10000 + 1009 * (index + 1)
        for index in range(args.confirm_seeds)
    ]
    for model_name, modules in (("D", {"D"}), ("Full", set(TASKS))):
        for candidate_id in selected_ids[model_name]:
            candidate = lookup[candidate_id]
            for seed in confirmation_seeds:
                print(
                    f"[confirm] model={model_name} candidate={candidate_id} seed={seed}",
                    flush=True,
                )
                model, metrics = train_one(
                    data,
                    candidate,
                    modules,
                    seed,
                    args.epochs,
                    args.evaluation_interval,
                    args.patience,
                )
                confirmation_rows.append(
                    run_row(model_name, "confirmation", candidate, seed, metrics)
                )
                del model
                if data["device"].type == "cuda":
                    torch.cuda.empty_cache()
    confirmation = pd.DataFrame(confirmation_rows)
    selection_rows: list[dict[str, Any]] = []
    for model_name in ("D", "Full"):
        ranked = rank_candidates(confirmation, model_name)
        chosen = ranked.iloc[0].to_dict()
        candidate = lookup[str(chosen["candidate_id"])]
        selection_rows.append(
            {
                "model": model_name,
                **chosen,
                **{
                    key: value
                    for key, value in asdict(candidate).items()
                    if key != "candidate_id"
                },
                "selection_source": "multi-seed validation only",
            }
        )
    return search, confirmation, pd.DataFrame(selection_rows)


def paired_refinement_summary(
    confirmation: pd.DataFrame, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for candidate_id in sorted(confirmation["candidate_id"].unique()):
        subset = confirmation[confirmation["candidate_id"] == candidate_id]
        decision = subset[subset["model"] == "D"].set_index("seed")
        full = subset[subset["model"] == "Full"].set_index("seed")
        shared_seeds = decision.index.intersection(full.index)
        differences = (
            full.loc[shared_seeds, "validation_macro_f1"].to_numpy(dtype=float)
            - decision.loc[shared_seeds, "validation_macro_f1"].to_numpy(dtype=float)
        )
        samples = rng.choice(
            differences, size=(10000, len(differences)), replace=True
        ).mean(axis=1)
        lower, upper = np.quantile(samples, [0.025, 0.975])
        rows.append(
            {
                "candidate_id": candidate_id,
                "paired_seeds": len(shared_seeds),
                "D_validation_macro_f1_mean": float(
                    decision.loc[shared_seeds, "validation_macro_f1"].mean()
                ),
                "D_validation_macro_f1_std": float(
                    decision.loc[shared_seeds, "validation_macro_f1"].std(ddof=1)
                ),
                "Full_validation_macro_f1_mean": float(
                    full.loc[shared_seeds, "validation_macro_f1"].mean()
                ),
                "Full_validation_macro_f1_std": float(
                    full.loc[shared_seeds, "validation_macro_f1"].std(ddof=1)
                ),
                "Full_minus_D_mean": float(np.mean(differences)),
                "Full_minus_D_std": float(np.std(differences, ddof=1)),
                "Full_minus_D_ci95_low": float(lower),
                "Full_minus_D_ci95_high": float(upper),
                "Full_intention_macro_f1_mean": float(
                    full.loc[shared_seeds, "validation_intention_macro_f1"].mean()
                ),
                "Full_belief_rmse_mean": float(
                    full.loc[shared_seeds, "validation_belief_rmse"].mean()
                ),
                "Full_owm_rmse_mean": float(
                    full.loc[shared_seeds, "validation_owm_rmse"].mean()
                ),
                "Full_governance_rmse_mean": float(
                    full.loc[shared_seeds, "validation_governance_rmse"].mean()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["Full_validation_macro_f1_mean", "Full_minus_D_mean"],
        ascending=[False, False],
    )


def choose_refinement_candidate(summary: pd.DataFrame) -> pd.DataFrame:
    eligible = summary[summary["Full_minus_D_ci95_low"] > 0].copy()
    source = eligible if not eligible.empty else summary.copy()
    selected = source.sort_values(
        ["Full_validation_macro_f1_mean", "Full_minus_D_mean"],
        ascending=[False, False],
    ).iloc[[0]].copy()
    selected["selection_source"] = (
        "paired validation; positive Full-D CI required; lockbox unopened"
        if not eligible.empty
        else "paired validation fallback; no positive Full-D CI; lockbox unopened"
    )
    return selected


def run_refinement(
    args: argparse.Namespace, data: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base_lookup = {candidate.candidate_id: candidate for candidate in candidates()}
    refinement = refinement_candidates()
    candidate_list = [
        base_lookup["A02"],
        base_lookup["A04"],
        base_lookup["A07"],
        *refinement,
    ]
    lookup = {candidate.candidate_id: candidate for candidate in candidate_list}
    search_seed = args.split_seed + 2009
    search_rows: list[dict[str, Any]] = []
    for model_name, modules in (("D", {"D"}), ("Full", set(TASKS))):
        for candidate in candidate_list:
            print(
                f"[refine-search] model={model_name} candidate={candidate.candidate_id}",
                flush=True,
            )
            model, metrics = train_one(
                data,
                candidate,
                modules,
                search_seed,
                args.epochs,
                args.evaluation_interval,
                args.patience,
            )
            search_rows.append(
                run_row(model_name, "refinement_search", candidate, search_seed, metrics)
            )
            del model
            if data["device"].type == "cuda":
                torch.cuda.empty_cache()
    search = pd.DataFrame(search_rows)
    full_ranked = search[search["model"] == "Full"].sort_values(
        ["validation_macro_f1", "validation_log_loss"], ascending=[False, True]
    )
    selected_ids = list(
        dict.fromkeys(
            [
                *full_ranked.head(args.refine_candidates)["candidate_id"].tolist(),
                "A07",
            ]
        )
    )
    paired_rows: list[dict[str, Any]] = []
    seeds = [
        args.split_seed + 30000 + 1009 * (index + 1)
        for index in range(args.refine_seeds)
    ]
    for candidate_id in selected_ids:
        candidate = lookup[candidate_id]
        for model_name, modules in (("D", {"D"}), ("Full", set(TASKS))):
            for run_seed in seeds:
                print(
                    f"[refine-confirm] candidate={candidate_id} model={model_name} "
                    f"seed={run_seed}",
                    flush=True,
                )
                model, metrics = train_one(
                    data,
                    candidate,
                    modules,
                    run_seed,
                    args.epochs,
                    args.evaluation_interval,
                    args.patience,
                )
                paired_rows.append(
                    run_row(
                        model_name,
                        "paired_confirmation",
                        candidate,
                        run_seed,
                        metrics,
                    )
                )
                del model
                if data["device"].type == "cuda":
                    torch.cuda.empty_cache()
    paired = pd.DataFrame(paired_rows)
    summary = paired_refinement_summary(paired, args.split_seed + 50000)
    selected = choose_refinement_candidate(summary)
    return search, paired, selected


def write_refinement_report(
    args: argparse.Namespace,
    data: dict[str, Any],
    search: pd.DataFrame,
    paired: pd.DataFrame,
    selection: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    summary = paired_refinement_summary(paired, args.split_seed + 50000)
    search_view = search[
        [
            "model",
            "candidate_id",
            "use_semantic_feedback",
            "detach_latent_input",
            "auxiliary_decay",
            "validation_macro_f1",
            "validation_accuracy",
            "validation_log_loss",
            "validation_intention_macro_f1",
            "validation_parameter_count",
        ]
    ].sort_values(["model", "validation_macro_f1"], ascending=[True, False])
    lines = [
        "# Temporal IBD Architecture Refinement",
        "",
        "This is a validation-only paired comparison. Lockbox labels remain unopened.",
        "",
        "## Protocol",
        "",
        f"- Split fingerprint: {metadata['split_sha256']}.",
        f"- Paired confirmation seeds: {args.refine_seeds}.",
        f"- HGB validation Macro-F1: {data['tree_metrics']['validation_macro_f1']:.4f}.",
        "- Semantic-feedback candidates feed predicted I/B/OWM/G outputs through a gated "
        "Decision residual.",
        "",
        "## Paired Confirmation",
        "",
        summary.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Frozen Candidate",
        "",
        selection.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Refinement Search",
        "",
        search_view.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Test Access",
        "",
        "Lockbox metrics are absent. The selected candidate is frozen before final testing.",
    ]
    (RESULTS / "architecture_study_refinement_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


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


def run_final(
    args: argparse.Namespace, data: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frozen = pd.read_csv(RESULTS / "architecture_study_refinement_selection.csv")
    if len(frozen) != 1:
        raise RuntimeError("Exactly one frozen refinement candidate is required.")
    candidate_id = str(frozen.iloc[0]["candidate_id"])
    lookup = {
        candidate.candidate_id: candidate
        for candidate in [*candidates(), *refinement_candidates()]
    }
    if candidate_id not in lookup:
        raise KeyError(f"Unknown frozen candidate: {candidate_id}")
    candidate = lookup[candidate_id]
    seeds = [
        args.split_seed + 70000 + 1009 * (index + 1)
        for index in range(args.final_seeds)
    ]
    final_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    test = np.asarray(data["split"].test, dtype=np.int64)
    truth = data["y"][test]
    test_frame = data["frame"].iloc[test]
    for model_name, modules in (("D", {"D"}), ("Full", set(TASKS))):
        for run_seed in seeds:
            print(f"[final] model={model_name} seed={run_seed}", flush=True)
            model, validation = train_one(
                data,
                candidate,
                modules,
                run_seed,
                args.epochs,
                args.evaluation_interval,
                args.patience,
            )
            probability = predict_decision(model, test, candidate, data)
            test_metrics = evaluate(model, test, candidate, data)
            final_rows.append(
                {
                    "model": model_name,
                    "seed": run_seed,
                    **asdict(candidate),
                    **{f"validation_{key}": value for key, value in validation.items()},
                    **{f"test_{key}": value for key, value in test_metrics.items()},
                }
            )
            prediction = pd.DataFrame(
                {
                    "model": model_name,
                    "seed": run_seed,
                    "row_index": test,
                    "pid": test_frame["pid"].astype(str).to_numpy(),
                    "truth": truth,
                }
            )
            for class_index, label in enumerate(ibd.LABELS):
                prediction[f"probability_{label}"] = probability[:, class_index]
            prediction_rows.append(prediction)
            del model
            if data["device"].type == "cuda":
                torch.cuda.empty_cache()
    tree_logits = data["tensors"]["tree_logits"][test].detach().cpu().numpy()
    tree_probability = np.exp(tree_logits - tree_logits.max(axis=1, keepdims=True))
    tree_probability /= tree_probability.sum(axis=1, keepdims=True)
    tree_metrics = decision_metrics(truth, tree_probability)
    final_rows.append(
        {
            "model": "HGB",
            "seed": -1,
            **asdict(candidate),
            **{f"validation_{key}": value for key, value in data["tree_metrics"].items()},
            **{f"test_{key}": value for key, value in tree_metrics.items()},
        }
    )
    tree_prediction = pd.DataFrame(
        {
            "model": "HGB",
            "seed": -1,
            "row_index": test,
            "pid": test_frame["pid"].astype(str).to_numpy(),
            "truth": truth,
        }
    )
    for class_index, label in enumerate(ibd.LABELS):
        tree_prediction[f"probability_{label}"] = tree_probability[:, class_index]
    prediction_rows.append(tree_prediction)
    final = pd.DataFrame(final_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    significance = final_significance(
        final, predictions, args.bootstrap_repetitions, args.split_seed + 90000
    )
    return final, predictions, significance


def final_significance(
    final: pd.DataFrame,
    predictions: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    decision = final[final["model"] == "D"].set_index("seed")
    full = final[final["model"] == "Full"].set_index("seed")
    shared_seeds = decision.index.intersection(full.index)
    rng = np.random.default_rng(seed)
    for metric, direction in (
        ("test_macro_f1", "higher"),
        ("test_accuracy", "higher"),
        ("test_log_loss", "lower"),
    ):
        if direction == "higher":
            differences = (
                full.loc[shared_seeds, metric].to_numpy(dtype=float)
                - decision.loc[shared_seeds, metric].to_numpy(dtype=float)
            )
        else:
            differences = (
                decision.loc[shared_seeds, metric].to_numpy(dtype=float)
                - full.loc[shared_seeds, metric].to_numpy(dtype=float)
            )
        samples = rng.choice(
            differences, size=(repetitions, len(differences)), replace=True
        ).mean(axis=1)
        lower, upper = np.quantile(samples, [0.025, 0.975])
        rows.append(
            {
                "comparison": "Full - D",
                "analysis_level": "paired_training_seed",
                "metric": metric,
                "direction": direction,
                "n": len(differences),
                "directed_difference": float(np.mean(differences)),
                "ci95_low": float(lower),
                "ci95_high": float(upper),
                "p_value": exact_sign_flip_p_value(differences),
            }
        )
    probability_columns = [f"probability_{label}" for label in ibd.LABELS]
    ensembles: dict[str, pd.DataFrame] = {}
    for model_name in ("D", "Full", "HGB"):
        subset = predictions[predictions["model"] == model_name]
        ensembles[model_name] = subset.groupby(
            ["row_index", "pid", "truth"], as_index=False
        )[probability_columns].mean()
    reference = ensembles["Full"].sort_values("row_index")
    truth = reference["truth"].to_numpy(dtype=int)
    players = reference["pid"].astype(str).to_numpy()
    unique_players = np.unique(players)
    player_rows = {
        player: np.flatnonzero(players == player) for player in unique_players
    }
    full_probability = reference[probability_columns].to_numpy(dtype=float)
    for baseline_name in ("D", "HGB"):
        baseline = ensembles[baseline_name].sort_values("row_index")
        if not np.array_equal(
            reference["row_index"].to_numpy(), baseline["row_index"].to_numpy()
        ):
            raise AssertionError("Prediction rows are misaligned.")
        baseline_probability = baseline[probability_columns].to_numpy(dtype=float)
        observed = (
            decision_metrics(truth, full_probability)["macro_f1"]
            - decision_metrics(truth, baseline_probability)["macro_f1"]
        )
        bootstrap = np.empty(repetitions, dtype=float)
        for repetition in range(repetitions):
            sampled_players = rng.choice(
                unique_players, size=len(unique_players), replace=True
            )
            sampled_rows = np.concatenate(
                [player_rows[player] for player in sampled_players]
            )
            bootstrap[repetition] = (
                decision_metrics(
                    truth[sampled_rows], full_probability[sampled_rows]
                )["macro_f1"]
                - decision_metrics(
                    truth[sampled_rows], baseline_probability[sampled_rows]
                )["macro_f1"]
            )
        lower, upper = np.quantile(bootstrap, [0.025, 0.975])
        tail = min(int(np.sum(bootstrap <= 0)), int(np.sum(bootstrap >= 0)))
        rows.append(
            {
                "comparison": f"Full - {baseline_name}",
                "analysis_level": "player_clustered_ensemble",
                "metric": "macro_f1",
                "direction": "higher",
                "n": len(unique_players),
                "directed_difference": float(observed),
                "ci95_low": float(lower),
                "ci95_high": float(upper),
                "p_value": min(
                    1.0, 2.0 * (tail + 1) / (repetitions + 1)
                ),
            }
        )
    return pd.DataFrame(rows)


def write_final_report(
    args: argparse.Namespace,
    final: pd.DataFrame,
    significance: pd.DataFrame,
    metadata: dict[str, Any],
    output: Path,
) -> None:
    neural = final[final["model"].isin(["D", "Full"])]
    summary = neural.groupby("model", as_index=False).agg(
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        test_accuracy_mean=("test_accuracy", "mean"),
        test_accuracy_std=("test_accuracy", "std"),
        test_log_loss_mean=("test_log_loss", "mean"),
        test_intention_macro_f1_mean=("test_intention_macro_f1", "mean"),
        test_belief_rmse_mean=("test_belief_rmse", "mean"),
        test_owm_rmse_mean=("test_owm_rmse", "mean"),
        test_governance_rmse_mean=("test_governance_rmse", "mean"),
    )
    hgb = final[final["model"] == "HGB"][
        ["model", "test_macro_f1", "test_accuracy", "test_log_loss"]
    ]
    primary = significance[
        (significance["analysis_level"] == "player_clustered_ensemble")
        & significance["comparison"].isin(["Full - D", "Full - HGB"])
    ]
    advantage = bool(
        len(primary) == 2
        and (primary["directed_difference"] > 0).all()
        and (primary["ci95_low"] > 0).all()
    )
    lines = [
        "# Temporal IBD Lockbox Evaluation",
        "",
        f"Predictive advantage criterion satisfied: **{advantage}**.",
        "",
        "## Protocol",
        "",
        f"- Frozen candidate: {metadata['candidate_id']}.",
        f"- Lockbox players / rows: {metadata['lockbox_players']} / {metadata['lockbox_rows']}.",
        f"- Shared neural seeds: {args.final_seeds}; bootstrap repetitions: "
        f"{args.bootstrap_repetitions}.",
        "- The candidate and all hyperparameters were frozen before lockbox evaluation.",
        "",
        "## Neural Results",
        "",
        summary.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## HGB Baseline",
        "",
        hgb.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Significance",
        "",
        significance.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Interpretation",
        "",
        "A positive result requires Full to exceed both the same-backbone D model and HGB "
        "with player-clustered confidence intervals above zero. Otherwise no predictive "
        "advantage is claimed.",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(
    args: argparse.Namespace,
    data: dict[str, Any],
    search: pd.DataFrame,
    confirmation: pd.DataFrame,
    selection: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    search_summary = pd.concat(
        [
            rank_candidates(search, model_name).assign(model=model_name)
            for model_name in ("D", "Full")
        ],
        ignore_index=True,
    )
    confirmation_summary = pd.concat(
        [
            rank_candidates(confirmation, model_name).assign(model=model_name)
            for model_name in ("D", "Full")
        ],
        ignore_index=True,
    )
    lines = [
        "# Temporal IBD Architecture Search",
        "",
        "This report contains validation-only architecture selection. The lockbox test "
        "labels were not evaluated.",
        "",
        "## Protocol",
        "",
        f"- Split seed: {args.split_seed}; split fingerprint: {metadata['split_sha256']}.",
        f"- Rows: train={len(data['split'].train)}, validation={len(data['split'].validation)}, "
        f"lockbox={len(data['split'].test)}.",
        f"- Players: train={metadata['split_players']['train']}, "
        f"validation={metadata['split_players']['validation']}, "
        f"lockbox={metadata['split_players']['test']}.",
        f"- Search candidates per model: {search['candidate_id'].nunique()}; "
        f"confirmation seeds: {args.confirm_seeds}.",
        f"- HGB validation Macro-F1: {data['tree_metrics']['validation_macro_f1']:.4f}.",
        "- D and Full use the same candidate architectures; only Full activates I/B/OWM/G losses.",
        "- Tree-prior candidates use group-out-of-fold HGB logits for training rows.",
        "",
        "## Selected Candidates",
        "",
        selection.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Confirmation Ranking",
        "",
        confirmation_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Single-Seed Search",
        "",
        search_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Test Access",
        "",
        "Lockbox metrics are intentionally absent. Final testing is permitted only after "
        "a candidate is frozen from the confirmation table.",
    ]
    (RESULTS / "architecture_study_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if args.smoke and args.phase in {"final", "replicate"}:
        raise ValueError("Smoke mode cannot open the lockbox.")
    if args.smoke:
        args.epochs = min(args.epochs, 4)
        args.evaluation_interval = 2
        args.patience = 2
        args.confirm_candidates = 1
        args.confirm_seeds = 1
        args.candidate_limit = 2
        args.refine_candidates = 1
        args.refine_seeds = 1
    started = time.perf_counter()
    data = load_data(args)
    print(
        f"[data] rows={len(data['frame'])} train={len(data['split'].train)} "
        f"validation={len(data['split'].validation)} lockbox={len(data['split'].test)}",
        flush=True,
    )
    if args.phase == "report":
        refinement = pd.read_csv(RESULTS / "architecture_study_refinement.csv")
        paired = pd.read_csv(
            RESULTS / "architecture_study_paired_confirmation.csv"
        )
        summary = paired_refinement_summary(paired, args.split_seed + 50000)
        selection = choose_refinement_candidate(summary)
        selection.to_csv(
            RESULTS / "architecture_study_refinement_selection.csv", index=False
        )
        metadata = json.loads(
            (RESULTS / "architecture_study_refinement_metadata.json").read_text(
                encoding="utf-8"
            )
        )
        args.refine_seeds = int(metadata["refine_seeds"])
        write_refinement_report(
            args, data, refinement, paired, selection, metadata
        )
        print("[done] refinement report refreshed", flush=True)
        return
    clean_outputs(args.phase)
    if args.phase in {"final", "replicate"}:
        prefix = (
            "architecture_study_final"
            if args.phase == "final"
            else "architecture_study_replication"
        )
        final, predictions, significance = run_final(args, data)
        final.to_csv(RESULTS / f"{prefix}.csv", index=False)
        significance.to_csv(
            RESULTS / f"{prefix}_significance.csv", index=False
        )
        predictions.to_parquet(
            RESULTS / f"{prefix}_predictions.parquet",
            index=False,
            compression="zstd",
        )
        frozen = pd.read_csv(
            RESULTS / "architecture_study_refinement_selection.csv"
        ).iloc[0]
        primary = significance[
            (significance["analysis_level"] == "player_clustered_ensemble")
            & significance["comparison"].isin(["Full - D", "Full - HGB"])
        ]
        metadata = {
            "validation_only": False,
            "lockbox_opened": True,
            "evaluation_role": (
                "new_lockbox" if args.phase == "final" else "canonical_replication"
            ),
            "candidate_id": str(frozen["candidate_id"]),
            "selection_source": str(frozen["selection_source"]),
            "rows": len(data["frame"]),
            "players": int(data["frame"]["pid"].nunique()),
            "lockbox_rows": len(data["split"].test),
            "lockbox_players": int(
                data["frame"].iloc[data["split"].test]["pid"].nunique()
            ),
            "dataset_sha256": ibd.frame_fingerprint(data["frame"]),
            "split_sha256": array_hash(
                data["split"].train,
                data["split"].validation,
                data["split"].test,
            ),
            "sequence_sha256": data["sequence_index"].fingerprint,
            "split_seed": args.split_seed,
            "epochs": args.epochs,
            "evaluation_interval": args.evaluation_interval,
            "patience": args.patience,
            "final_seeds": args.final_seeds,
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "predictive_advantage": bool(
                len(primary) == 2
                and (primary["directed_difference"] > 0).all()
                and (primary["ci95_low"] > 0).all()
            ),
            "device": str(data["device"]),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "runtime_seconds": time.perf_counter() - started,
        }
        (RESULTS / f"{prefix}_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        write_final_report(
            args, final, significance, metadata, RESULTS / f"{prefix}_report.md"
        )
        print(f"[done] runtime_seconds={metadata['runtime_seconds']:.2f}", flush=True)
        return
    if args.phase == "refine":
        refinement, paired, selection = run_refinement(args, data)
        refinement.to_csv(
            RESULTS / "architecture_study_refinement.csv", index=False
        )
        paired.to_csv(
            RESULTS / "architecture_study_paired_confirmation.csv", index=False
        )
        selection.to_csv(
            RESULTS / "architecture_study_refinement_selection.csv", index=False
        )
        metadata = {
            "validation_only": True,
            "lockbox_opened": False,
            "rows": len(data["frame"]),
            "players": int(data["frame"]["pid"].nunique()),
            "split_sha256": array_hash(
                data["split"].train,
                data["split"].validation,
                data["split"].test,
            ),
            "sequence_sha256": data["sequence_index"].fingerprint,
            "split_seed": args.split_seed,
            "epochs": args.epochs,
            "evaluation_interval": args.evaluation_interval,
            "patience": args.patience,
            "refine_candidates": args.refine_candidates,
            "refine_seeds": args.refine_seeds,
            "device": str(data["device"]),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "runtime_seconds": time.perf_counter() - started,
        }
        (RESULTS / "architecture_study_refinement_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        write_refinement_report(
            args, data, refinement, paired, selection, metadata
        )
        print(f"[done] runtime_seconds={metadata['runtime_seconds']:.2f}", flush=True)
        return
    search, confirmation, selection = run_search(args, data)
    search.to_csv(RESULTS / "architecture_study_search.csv", index=False)
    confirmation.to_csv(
        RESULTS / "architecture_study_confirmation.csv", index=False
    )
    selection.to_csv(RESULTS / "architecture_study_selection.csv", index=False)
    pd.DataFrame([data["tree_metrics"]]).to_csv(
        RESULTS / "architecture_study_tree_baseline.csv", index=False
    )
    metadata = {
        "validation_only": True,
        "lockbox_opened": False,
        "rows": len(data["frame"]),
        "players": int(data["frame"]["pid"].nunique()),
        "split_rows": {
            "train": len(data["split"].train),
            "validation": len(data["split"].validation),
            "test": len(data["split"].test),
        },
        "split_players": {
            "train": int(data["frame"].iloc[data["split"].train]["pid"].nunique()),
            "validation": int(
                data["frame"].iloc[data["split"].validation]["pid"].nunique()
            ),
            "test": int(data["frame"].iloc[data["split"].test]["pid"].nunique()),
        },
        "dataset_sha256": ibd.frame_fingerprint(data["frame"]),
        "split_sha256": array_hash(
            data["split"].train,
            data["split"].validation,
            data["split"].test,
        ),
        "sequence_sha256": data["sequence_index"].fingerprint,
        "split_seed": args.split_seed,
        "max_sequence_length": args.max_sequence_length,
        "epochs": args.epochs,
        "evaluation_interval": args.evaluation_interval,
        "patience": args.patience,
        "candidate_count_per_model": int(search["candidate_id"].nunique()),
        "confirm_candidates": args.confirm_candidates,
        "confirm_seeds": args.confirm_seeds,
        "device": str(data["device"]),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "runtime_seconds": time.perf_counter() - started,
    }
    (RESULTS / "architecture_study_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    write_report(args, data, search, confirmation, selection, metadata)
    print(f"[done] runtime_seconds={metadata['runtime_seconds']:.2f}", flush=True)


if __name__ == "__main__":
    main()
