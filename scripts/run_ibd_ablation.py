"""Run a capacity- and budget-controlled IBD-OWM ablation.

The five configurations share one fixed-width PyTorch decision backbone and
four always-present latent control slots. All slots remain trainable and feed
the Decision head; activating I/B/OWM/G adds semantic auxiliary supervision
without changing input width, active capacity, parameter count, split,
optimizer search space, epoch budget, or evaluation seeds.

Decision inputs never contain observed future quantities. Future goal proxy,
progress, psychology, time-gap, and risk values are used only as auxiliary
training targets for training players.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import duckdb
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss, normalized_mutual_info_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "interim" / "powerwash.duckdb"
RESULTS = ROOT / "results"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 8


LABELS = ["continue", "pause", "quit", "switch_task"]
CONFIGURATIONS = [
    ("D", {"D"}),
    ("B+D", {"D", "B"}),
    ("I+B+D", {"D", "B", "I"}),
    ("I+B+D+OWM", {"D", "B", "I", "OWM"}),
    ("Full IBD-OWM", {"D", "B", "I", "OWM", "G"}),
]
FORBIDDEN_DECISION_FEATURES = {
    "action",
    "next_event_name",
    "next_job_name",
    "next_time",
    "next_task_progress",
    "next_campaign_progress",
    "next_psychological_score",
    "minutes_to_next",
    "progress_delta",
    "psychological_delta",
    "reasoning_reward",
    "future_action_2",
    "future_action_3",
    "future_action_4",
    "future_action_5",
    "future_playtime_horizon",
    "future_task_progress_horizon",
    "future_campaign_progress_horizon",
    "future_psychological_score_horizon",
}
DECISION_NUMERIC = [
    "playtime_min",
    "task_progress",
    "campaign_progress",
    "time_slice_start_min",
    "pos_x",
    "pos_y",
    "pos_z",
    "is_idle_in_game",
    "hour_sin",
    "hour_cos",
    "playtime_lag_1",
    "task_progress_lag_1",
]
DECISION_CATEGORICAL = [
    "source_table",
    "event_name",
    "current_job_name",
    "current_game_mode",
    "action_lag_1",
    "action_lag_2",
    "action_lag_3",
    "event_lag_1",
    "event_lag_2",
]
HYPERPARAMETERS = [
    {"learning_rate": 3e-4, "weight_decay": 1e-4, "auxiliary_weight": 0.05},
    {"learning_rate": 7e-4, "weight_decay": 1e-4, "auxiliary_weight": 0.03},
    {"learning_rate": 7e-4, "weight_decay": 1e-4, "auxiliary_weight": 0.07},
    {"learning_rate": 1.2e-3, "weight_decay": 1e-4, "auxiliary_weight": 0.03},
]
AUXILIARY_MODULE_WEIGHTS = {"B": 1.00, "I": 1.00, "OWM": 0.15, "G": 0.10}
AUXILIARY_METRICS = [
    "intention_proxy_accuracy",
    "intention_proxy_macro_f1",
    "belief_standardized_rmse",
    "owm_standardized_rmse",
    "governance_standardized_rmse",
]
STAGE_PRIMARY_METRICS = {
    "B+D": ("belief_standardized_rmse", "lower"),
    "I+B+D": ("intention_proxy_macro_f1", "higher"),
    "I+B+D+OWM": ("owm_standardized_rmse", "lower"),
    "Full IBD-OWM": ("governance_standardized_rmse", "lower"),
}


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


@dataclass
class MultiTaskBundle:
    input_matrix: np.ndarray
    input_feature_names: list[str]
    belief_target: np.ndarray
    belief_mask: np.ndarray
    intention_target: np.ndarray
    intention_mask: np.ndarray
    world_target: np.ndarray
    world_mask: np.ndarray
    governance_target: np.ndarray
    governance_mask: np.ndarray
    diagnostics: dict[str, Any]


class FixedIBDOWMBackbone(nn.Module):
    """Capacity-matched backbone with four always-present latent slots.

    Every configuration uses every latent path for Decision prediction. Active
    I/B/OWM/G modules differ only by receiving their semantic auxiliary loss;
    inactive paths remain trainable capacity-matched control slots.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        module_dim: int,
        n_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.intention_branch = nn.Sequential(nn.Linear(hidden_dim, module_dim), nn.GELU())
        self.belief_branch = nn.Sequential(
            nn.Linear(hidden_dim + module_dim, module_dim),
            nn.GELU(),
        )
        self.world_branch = nn.Sequential(
            nn.Linear(hidden_dim + 2 * module_dim, module_dim),
            nn.GELU(),
        )
        self.governance_branch = nn.Sequential(
            nn.Linear(hidden_dim + 3 * module_dim, module_dim),
            nn.GELU(),
        )
        self.intention_head = nn.Linear(module_dim, 5)
        self.belief_head = nn.Linear(module_dim, 2)
        self.world_head = nn.Linear(module_dim, 7)
        self.governance_head = nn.Linear(module_dim, 1)
        self.world_context_gate = nn.Parameter(torch.full((7,), -2.0))
        self.decision_head = nn.Sequential(
            nn.Linear(hidden_dim + 4 * module_dim + 7, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def latent_chain(
        self, shared: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        intention = self.intention_branch(shared)
        belief = self.belief_branch(torch.cat([shared, intention], dim=1))
        world = self.world_branch(torch.cat([shared, intention, belief], dim=1))
        governance = self.governance_branch(torch.cat([shared, intention, belief, world], dim=1))
        return intention, belief, world, governance

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        shared = self.encoder(x)
        intention, belief, world, governance = self.latent_chain(shared)
        intention_output = self.intention_head(intention)
        belief_output = self.belief_head(belief)
        world_output = self.world_head(world)
        governance_output = self.governance_head(governance)
        world_context = torch.sigmoid(self.world_context_gate) * world_output.detach()
        decision_context = torch.cat(
            [
                shared,
                intention,
                belief,
                world,
                governance,
                world_context,
            ],
            dim=1,
        )
        return {
            "decision": self.decision_head(decision_context),
            "intention": intention_output,
            "belief": belief_output,
            "world": world_output,
            "governance": governance_output,
            "shared": shared,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATA)
    parser.add_argument("--sample-players", type=int, default=2000)
    parser.add_argument("--player-offset", type=int, default=2000)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--max-gap-minutes", type=int, default=720)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--tuning-trials", type=int, default=len(HYPERPARAMETERS))
    parser.add_argument("--evaluation-seeds", type=int, default=10)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def load_action_sample(
    database: Path,
    sample_players: int,
    player_offset: int,
    action_per_class: int,
    max_gap_minutes: int,
) -> pd.DataFrame:
    """Build a deterministic balanced sample from the full event stream."""

    if not database.exists():
        raise FileNotFoundError(database)
    query = f"""
    WITH eligible_players AS (
        SELECT pid
        FROM cyber_event_stream
        WHERE psychological_score IS NOT NULL
        GROUP BY pid
    ),
    selected_players AS (
        SELECT pid
        FROM eligible_players
        ORDER BY hash(pid), pid
        LIMIT {int(sample_players)}
        OFFSET {int(player_offset)}
    ),
    source_events AS (
        SELECT
            *,
            hash(
                pid,
                source_table,
                event_name,
                time,
                time_utc,
                playtime_min,
                task_progress,
                campaign_progress,
                current_job_name,
                current_game_mode,
                current_position,
                is_idle_in_game_raw,
                observed_psychological_score,
                psychological_score,
                psychological_dimension
            ) AS source_event_key
        FROM cyber_event_stream
        WHERE pid IN (SELECT pid FROM selected_players)
    ),
    ordered_events AS (
        SELECT
            pid,
            source_event_key,
            source_table,
            event_name,
            time,
            playtime_min,
            task_progress,
            campaign_progress,
            current_job_name,
            current_game_mode,
            current_position,
            is_idle_in_game_raw,
            psychological_score,
            psychological_dimension,
            LEAD(event_name) OVER event_window AS next_event_name,
            LEAD(current_job_name) OVER event_window AS next_job_name,
            LEAD(time) OVER event_window AS next_time,
            LEAD(task_progress) OVER event_window AS next_task_progress,
            LEAD(campaign_progress) OVER event_window AS next_campaign_progress,
            LEAD(psychological_score) OVER event_window AS next_psychological_score
        FROM source_events
        WINDOW event_window AS (
            PARTITION BY pid
            ORDER BY time, source_event_key
        )
    ),
    transitions AS (
        SELECT
            *,
            date_diff('minute', time, next_time) AS minutes_to_next,
            CASE
                WHEN next_event_name = 'exited_game' THEN 'quit'
                WHEN next_event_name = 'job_exited' THEN 'pause'
                WHEN next_event_name IN ('job_started', 'job_resumed')
                     AND COALESCE(next_job_name, '') <> COALESCE(current_job_name, '')
                    THEN 'switch_task'
                ELSE 'continue'
            END AS action,
            COALESCE(next_task_progress, task_progress, 0) - COALESCE(task_progress, 0)
                AS progress_delta,
            COALESCE(next_psychological_score, psychological_score, 0)
                - COALESCE(psychological_score, 0) AS psychological_delta
        FROM ordered_events
        WHERE next_time > time
          AND next_time <= time + INTERVAL '{int(max_gap_minutes)} minutes'
    ),
    historical AS (
        SELECT
            *,
            LAG(action, 1) OVER history_window AS action_lag_1,
            LAG(action, 2) OVER history_window AS action_lag_2,
            LAG(action, 3) OVER history_window AS action_lag_3,
            LAG(event_name, 1) OVER history_window AS event_lag_1,
            LAG(event_name, 2) OVER history_window AS event_lag_2,
            LAG(playtime_min, 1) OVER history_window AS playtime_lag_1,
            LAG(task_progress, 1) OVER history_window AS task_progress_lag_1,
            LAG(psychological_score, 1) OVER history_window AS psychological_score_lag_1
            ,LEAD(action, 1) OVER history_window AS future_action_2
            ,LEAD(action, 2) OVER history_window AS future_action_3
            ,LEAD(action, 3) OVER history_window AS future_action_4
            ,LEAD(action, 4) OVER history_window AS future_action_5
            ,LEAD(playtime_min, 4) OVER history_window AS future_playtime_horizon
            ,LEAD(task_progress, 4) OVER history_window AS future_task_progress_horizon
            ,LEAD(campaign_progress, 4) OVER history_window AS future_campaign_progress_horizon
            ,LEAD(psychological_score, 4) OVER history_window AS future_psychological_score_horizon
        FROM transitions
        WINDOW history_window AS (
            PARTITION BY pid
            ORDER BY
                time,
                source_event_key,
                next_time,
                COALESCE(next_event_name, ''),
                COALESCE(next_job_name, ''),
                action,
                COALESCE(minutes_to_next, -1),
                COALESCE(progress_delta, 0),
                COALESCE(psychological_delta, 0)
        )
    ),
    ranked AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY action
                ORDER BY
                    hash(
                        pid,
                        source_event_key,
                        time,
                        event_name,
                        source_table,
                        current_job_name,
                        current_game_mode,
                        next_event_name,
                        next_job_name,
                        next_time,
                        next_task_progress,
                        next_campaign_progress,
                        next_psychological_score,
                        minutes_to_next,
                        action,
                        progress_delta,
                        psychological_delta,
                        action_lag_1,
                        action_lag_2,
                        action_lag_3,
                        event_lag_1,
                        event_lag_2,
                        playtime_lag_1,
                        task_progress_lag_1,
                        psychological_score_lag_1,
                        future_action_2,
                        future_action_3,
                        future_action_4,
                        future_action_5,
                        future_playtime_horizon,
                        future_task_progress_horizon,
                        future_campaign_progress_horizon,
                        future_psychological_score_horizon
                    ),
                    pid,
                    time,
                    source_table,
                    event_name,
                    COALESCE(current_job_name, ''),
                    COALESCE(current_game_mode, ''),
                    COALESCE(playtime_min, -1),
                    COALESCE(task_progress, -1),
                    COALESCE(campaign_progress, -1),
                    COALESCE(psychological_score, -1),
                    COALESCE(CAST(current_position AS VARCHAR), '')
            ) AS sample_rank
        FROM historical
    )
    SELECT * EXCLUDE(sample_rank)
    FROM ranked
    WHERE sample_rank <= {int(action_per_class)}
    ORDER BY
        pid,
        time,
        source_table,
        event_name,
        COALESCE(current_job_name, ''),
        COALESCE(current_game_mode, ''),
        COALESCE(playtime_min, -1),
        COALESCE(task_progress, -1),
        COALESCE(campaign_progress, -1),
        COALESCE(psychological_score, -1),
        COALESCE(CAST(current_position AS VARCHAR), '')
    """
    connection = duckdb.connect(str(database), read_only=True)
    try:
        frame = connection.execute(query).df()
    finally:
        connection.close()
    if frame.empty:
        raise RuntimeError("The deterministic action sample is empty.")
    prepared = prepare_frame(frame)
    origin_time = pd.to_datetime(prepared["time"], errors="coerce")
    target_time = pd.to_datetime(prepared["next_time"], errors="coerce")
    if origin_time.isna().any() or target_time.isna().any():
        raise AssertionError("Action transitions contain missing timestamps.")
    if not (target_time > origin_time).all():
        raise AssertionError("Action targets must be strictly later than their origins.")
    if (target_time - origin_time > pd.Timedelta(minutes=max_gap_minutes)).any():
        raise AssertionError("Action target exceeds the prespecified time horizon.")
    return prepared


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy().reset_index(drop=True)
    position = frame.get("current_position", pd.Series(index=frame.index, dtype="object"))
    extracted = position.astype(str).str.extract(
        r"(?P<pos_x>-?\d+(?:\.\d+)?).*?(?P<pos_y>-?\d+(?:\.\d+)?).*?(?P<pos_z>-?\d+(?:\.\d+)?)"
    )
    for column in ["pos_x", "pos_y", "pos_z"]:
        frame[column] = pd.to_numeric(extracted[column], errors="coerce")
    idle_map = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "yes": 1.0, "no": 0.0}
    frame["is_idle_in_game"] = (
        frame.get("is_idle_in_game_raw", pd.Series(index=frame.index, dtype="object"))
        .astype(str)
        .str.lower()
        .map(idle_map)
    )
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce")
    hour = frame["time"].dt.hour.fillna(0) + frame["time"].dt.minute.fillna(0) / 60.0
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    playtime = pd.to_numeric(frame["playtime_min"], errors="coerce").fillna(0)
    frame["time_slice_start_min"] = np.floor(playtime / 5.0) * 5.0
    for column in [
        "source_table",
        "event_name",
        "current_job_name",
        "current_game_mode",
        "action_lag_1",
        "action_lag_2",
        "action_lag_3",
        "event_lag_1",
        "event_lag_2",
    ]:
        frame[column] = frame[column].fillna("unknown").astype(str)
    frame["pid"] = frame["pid"].astype(str)
    frame["action"] = frame["action"].astype(str)
    return frame.sort_values(
        sorted(frame.columns), kind="mergesort", na_position="last"
    ).reset_index(drop=True)


def make_split(frame: pd.DataFrame, seed: int) -> SplitIndices:
    groups = frame["pid"].to_numpy()
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train, holdout = next(first.split(frame, groups=groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    validation_relative, test_relative = next(
        second.split(frame.iloc[holdout], groups=groups[holdout])
    )
    split = SplitIndices(
        train=np.asarray(train),
        validation=np.asarray(holdout[validation_relative]),
        test=np.asarray(holdout[test_relative]),
    )
    assert_disjoint_players(frame, split)
    for name, indices in [
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ]:
        missing = set(LABELS) - set(frame.iloc[indices]["action"])
        if missing:
            raise RuntimeError(f"{name} split is missing classes: {sorted(missing)}")
    return split


def assert_disjoint_players(frame: pd.DataFrame, split: SplitIndices) -> None:
    train = set(frame.iloc[split.train]["pid"])
    validation = set(frame.iloc[split.validation]["pid"])
    test = set(frame.iloc[split.test]["pid"])
    if train & validation or train & test or validation & test:
        raise AssertionError("Player leakage detected across splits.")


def frame_fingerprint(frame: pd.DataFrame) -> str:
    canonical = frame.reindex(sorted(frame.columns), axis=1).copy()
    for column in canonical.columns:
        canonical[column] = canonical[column].astype("string").fillna("<NA>")
    canonical = canonical.sort_values(list(canonical.columns), kind="mergesort")
    payload = canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_decision_representation(frame: pd.DataFrame, split: SplitIndices) -> tuple[np.ndarray, list[str]]:
    numeric = DECISION_NUMERIC
    categorical = DECISION_CATEGORICAL
    if FORBIDDEN_DECISION_FEATURES & set(numeric + categorical):
        raise AssertionError("A future-derived feature entered the Decision representation.")
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=10,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ]
    )
    preprocessor.fit(frame.iloc[split.train][numeric + categorical])
    matrix = preprocessor.transform(frame[numeric + categorical]).astype(np.float32)
    names = preprocessor.get_feature_names_out().tolist()
    return matrix, names


def robust_scale_parameters(series: pd.Series, train_indices: np.ndarray) -> tuple[float, float]:
    values = pd.to_numeric(series.iloc[train_indices], errors="coerce")
    low = float(values.quantile(0.01))
    high = float(values.quantile(0.99))
    if not np.isfinite(low):
        low = 0.0
    if not np.isfinite(high) or math.isclose(low, high):
        high = low + 1.0
    return low, high


def apply_robust_scale(series: pd.Series, low: float, high: float, default: float = 0.5) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    scaled = (values - low) / (high - low)
    scaled[~np.isfinite(scaled)] = default
    return np.clip(scaled, 0.0, 1.0)




def standardize_auxiliary_target(
    values: np.ndarray,
    mask: np.ndarray,
    train_indices: np.ndarray,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    output = np.zeros_like(values, dtype=np.float32)
    means: list[float] = []
    scales: list[float] = []
    for column in range(values.shape[1]):
        selected = train_indices[mask[train_indices, column]]
        if len(selected) == 0:
            raise RuntimeError(f"Auxiliary target {column} has no valid training rows.")
        mean = float(np.mean(values[selected, column]))
        scale = float(np.std(values[selected, column]))
        if not np.isfinite(scale) or scale < 1e-8:
            scale = 1.0
        valid = mask[:, column]
        output[valid, column] = ((values[valid, column] - mean) / scale).astype(np.float32)
        means.append(mean)
        scales.append(scale)
    return output, {"mean": means, "scale": scales}


def build_multitask_bundle(frame: pd.DataFrame, split: SplitIndices) -> MultiTaskBundle:
    decision, decision_names = build_decision_representation(frame, split)
    psych_raw = pd.to_numeric(frame["psychological_score"], errors="coerce").to_numpy(dtype=float)
    lag_psych_raw = pd.to_numeric(frame["psychological_score_lag_1"], errors="coerce").to_numpy(dtype=float)
    psych_low, psych_high = robust_scale_parameters(frame["psychological_score"], split.train)
    psych = apply_robust_scale(frame["psychological_score"], psych_low, psych_high)
    lag_psych = apply_robust_scale(frame["psychological_score_lag_1"], psych_low, psych_high)

    belief_values = np.column_stack([psych, psych - lag_psych])
    belief_mask = np.column_stack(
        [
            np.isfinite(psych_raw),
            np.isfinite(psych_raw) & np.isfinite(lag_psych_raw),
        ]
    )
    belief_target, belief_scaling = standardize_auxiliary_target(
        belief_values,
        belief_mask,
        split.train,
    )

    future_action_columns = [
        "future_action_2",
        "future_action_3",
        "future_action_4",
        "future_action_5",
    ]
    future_actions = frame[future_action_columns]
    intention_mask = future_actions.notna().any(axis=1).to_numpy(dtype=bool)
    future_psych_raw = pd.to_numeric(
        frame["future_psychological_score_horizon"], errors="coerce"
    ).to_numpy(dtype=float)
    improvement = (future_psych_raw - psych_raw) > 0.01 * (psych_high - psych_low)

    def horizon_goal(row: pd.Series, improves: bool) -> str:
        actions = set(row.dropna().astype(str))
        if improves:
            return "restore_wellbeing"
        if "quit" in actions:
            return "quit_session"
        if "switch_task" in actions:
            return "explore_switch"
        if "pause" in actions:
            return "take_break"
        return "complete_task"

    intention_names = [
        "complete_task",
        "restore_wellbeing",
        "take_break",
        "explore_switch",
        "quit_session",
    ]
    intention_mapping = {name: index for index, name in enumerate(intention_names)}
    intention_labels = np.array(
        [
            horizon_goal(row, bool(improves))
            for (_, row), improves in zip(future_actions.iterrows(), improvement)
        ],
        dtype=object,
    )
    intention_target = np.array(
        [intention_mapping.get(label, 0) for label in intention_labels],
        dtype=np.int64,
    )

    next_psych = apply_robust_scale(frame["next_psychological_score"], psych_low, psych_high)
    progress_delta_raw = pd.to_numeric(frame["progress_delta"], errors="coerce").to_numpy(dtype=float)
    gap_raw = pd.to_numeric(frame["minutes_to_next"], errors="coerce").to_numpy(dtype=float)
    future_action_distribution = np.zeros((len(frame), len(LABELS)), dtype=float)
    for row_index, (_, row) in enumerate(future_actions.iterrows()):
        valid_actions = [action for action in row.dropna().astype(str) if action in LABELS]
        if valid_actions:
            counts = pd.Series(valid_actions).value_counts(normalize=True)
            future_action_distribution[row_index] = counts.reindex(LABELS, fill_value=0).to_numpy()
    world_values = np.column_stack(
        [
            np.clip(progress_delta_raw, -1.0, 1.0),
            np.clip(next_psych - psych, -1.0, 1.0),
            np.log1p(np.clip(gap_raw, 0.0, 720.0)),
            future_action_distribution,
        ]
    )
    world_mask = np.column_stack(
        [
            np.isfinite(progress_delta_raw),
            np.isfinite(psych_raw),
            np.isfinite(gap_raw),
            np.repeat(intention_mask[:, None], len(LABELS), axis=1),
        ]
    )
    world_target, world_scaling = standardize_auxiliary_target(
        world_values,
        world_mask,
        split.train,
    )

    future_playtime = pd.to_numeric(frame["future_playtime_horizon"], errors="coerce").to_numpy(dtype=float)
    future_progress = pd.to_numeric(
        frame["future_task_progress_horizon"], errors="coerce"
    ).to_numpy(dtype=float)
    current_progress = pd.to_numeric(frame["task_progress"], errors="coerce").to_numpy(dtype=float)
    future_psych = apply_robust_scale(
        frame["future_psychological_score_horizon"], psych_low, psych_high
    )
    time_risk = np.clip((future_playtime - 60.0) / 120.0, 0.0, 1.0)
    stall_risk = (future_progress - current_progress <= 0).astype(float)
    governance_values = np.clip(
        0.45 * time_risk + 0.35 * (1.0 - future_psych) + 0.20 * stall_risk,
        0.0,
        1.0,
    )[:, None]
    governance_mask = (
        np.isfinite(future_playtime)
        & np.isfinite(future_progress)
        & np.isfinite(current_progress)
        & np.isfinite(future_psych_raw)
    )[:, None]
    governance_target, governance_scaling = standardize_auxiliary_target(
        governance_values,
        governance_mask,
        split.train,
    )

    action_for_nmi = frame["action"].to_numpy(dtype=object)[intention_mask]
    intention_for_nmi = intention_labels[intention_mask]
    goal_counts = pd.Series(intention_labels[intention_mask]).value_counts().reindex(intention_names, fill_value=0)
    diagnostics: dict[str, Any] = {
        "belief_target_coverage": float(belief_mask.all(axis=1).mean()),
        "intention_target_coverage": float(intention_mask.mean()),
        "world_target_coverage": float(world_mask.all(axis=1).mean()),
        "governance_target_coverage": float(governance_mask[:, 0].mean()),
        "intention_action_nmi": float(
            normalized_mutual_info_score(action_for_nmi, intention_for_nmi)
        ),
        "intention_target_counts": {key: int(value) for key, value in goal_counts.items()},
        "belief_target_scaling": belief_scaling,
        "world_target_scaling": world_scaling,
        "governance_target_scaling": governance_scaling,
    }
    return MultiTaskBundle(
        input_matrix=decision,
        input_feature_names=decision_names,
        belief_target=belief_target,
        belief_mask=belief_mask,
        intention_target=intention_target,
        intention_mask=intention_mask,
        world_target=world_target,
        world_mask=world_mask,
        governance_target=governance_target,
        governance_mask=governance_mask,
        diagnostics=diagnostics,
    )


def labels_to_indices(labels: pd.Series) -> np.ndarray:
    mapping = {label: index for index, label in enumerate(LABELS)}
    encoded = labels.map(mapping)
    if encoded.isna().any():
        raise RuntimeError(f"Unknown action labels: {sorted(labels[encoded.isna()].unique())}")
    return encoded.to_numpy(dtype=np.int64)


def predict_multitask_outputs(
    model: FixedIBDOWMBackbone,
    x: torch.Tensor,
) -> dict[str, np.ndarray]:
    model.eval()
    with torch.no_grad():
        output = model(x)
        return {
            "decision": torch.softmax(output["decision"], dim=1).cpu().numpy(),
            "intention": torch.softmax(output["intention"], dim=1).cpu().numpy(),
            "belief": output["belief"].cpu().numpy(),
            "world": output["world"].cpu().numpy(),
            "governance": output["governance"].cpu().numpy(),
        }


def train_multitask_backbone(
    bundle: MultiTaskBundle,
    y: np.ndarray,
    split: SplitIndices,
    active_modules: set[str],
    seed: int,
    hyperparameters: dict[str, float],
    epochs: int,
    batch_size: int,
    hidden_dim: int,
    dropout: float,
    device: torch.device,
    module_dim: int = 32,
) -> tuple[FixedIBDOWMBackbone, dict[str, float]]:
    seed_everything(seed)
    x = bundle.input_matrix
    model = FixedIBDOWMBackbone(
        x.shape[1],
        hidden_dim,
        module_dim,
        len(LABELS),
        dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparameters["learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )
    action_counts = np.bincount(y[split.train], minlength=len(LABELS)).astype(float)
    action_weight = action_counts.sum() / np.maximum(action_counts, 1.0)
    action_weight /= action_weight.mean()
    action_criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(action_weight, dtype=torch.float32, device=device)
    )
    valid_intention = split.train[bundle.intention_mask[split.train]]
    intention_counts = np.bincount(
        bundle.intention_target[valid_intention], minlength=5
    ).astype(float)
    intention_weight = intention_counts.sum() / np.maximum(intention_counts, 1.0)
    intention_weight = np.clip(intention_weight / intention_weight.mean(), 0.25, 4.0)
    intention_criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(intention_weight, dtype=torch.float32, device=device)
    )
    x_tensor = torch.tensor(x, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.long, device=device)
    belief_target = torch.tensor(bundle.belief_target, dtype=torch.float32, device=device)
    belief_mask = torch.tensor(bundle.belief_mask, dtype=torch.bool, device=device)
    intention_target = torch.tensor(bundle.intention_target, dtype=torch.long, device=device)
    intention_mask = torch.tensor(bundle.intention_mask, dtype=torch.bool, device=device)
    world_target = torch.tensor(bundle.world_target, dtype=torch.float32, device=device)
    world_mask = torch.tensor(bundle.world_mask, dtype=torch.bool, device=device)
    governance_target = torch.tensor(bundle.governance_target, dtype=torch.float32, device=device)
    governance_mask = torch.tensor(bundle.governance_mask, dtype=torch.bool, device=device)
    train_indices = torch.tensor(split.train, dtype=torch.long, device=device)
    validation_indices = torch.tensor(split.validation, dtype=torch.long, device=device)
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    auxiliary_weight = float(hyperparameters["auxiliary_weight"])
    best_state: dict[str, torch.Tensor] | None = None
    best_macro_f1 = -np.inf
    best_log_loss = np.inf
    best_epoch = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = train_indices[
            torch.randperm(len(train_indices), generator=generator, device=device)
        ]
        for start in range(0, len(permutation), batch_size):
            batch = permutation[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            output = model(x_tensor[batch])
            loss = action_criterion(output["decision"], y_tensor[batch])
            if "B" in active_modules:
                selected = belief_mask[batch]
                if selected.any():
                    loss = loss + auxiliary_weight * AUXILIARY_MODULE_WEIGHTS["B"] * torch.mean(
                        (output["belief"][selected] - belief_target[batch][selected]) ** 2
                    )
            if "I" in active_modules:
                selected = intention_mask[batch]
                if selected.any():
                    loss = loss + auxiliary_weight * AUXILIARY_MODULE_WEIGHTS["I"] * intention_criterion(
                        output["intention"][selected], intention_target[batch][selected]
                    )
            if "OWM" in active_modules:
                selected = world_mask[batch]
                if selected.any():
                    loss = loss + auxiliary_weight * AUXILIARY_MODULE_WEIGHTS["OWM"] * torch.mean(
                        (output["world"][selected] - world_target[batch][selected]) ** 2
                    )
            if "G" in active_modules:
                selected = governance_mask[batch]
                if selected.any():
                    loss = loss + auxiliary_weight * AUXILIARY_MODULE_WEIGHTS["G"] * torch.mean(
                        (output["governance"][selected] - governance_target[batch][selected]) ** 2
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        validation_probability = predict_multitask_outputs(
            model, x_tensor[validation_indices]
        )["decision"]
        validation_prediction = validation_probability.argmax(axis=1)
        macro_f1 = f1_score(
            y[split.validation], validation_prediction, average="macro", zero_division=0
        )
        validation_loss = log_loss(
            y[split.validation], validation_probability, labels=np.arange(len(LABELS))
        )
        if macro_f1 > best_macro_f1 + 1e-12 or (
            math.isclose(macro_f1, best_macro_f1, rel_tol=0.0, abs_tol=1e-12)
            and validation_loss < best_log_loss
        ):
            best_macro_f1 = float(macro_f1)
            best_log_loss = float(validation_loss)
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - started
    return model, {
        "best_validation_macro_f1": best_macro_f1,
        "best_validation_log_loss": best_log_loss,
        "best_epoch": float(best_epoch),
        "training_seconds": elapsed,
    }


def distribution_js(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_distribution = np.bincount(y_true, minlength=len(LABELS)).astype(float) + 1e-12
    pred_distribution = np.bincount(y_pred, minlength=len(LABELS)).astype(float) + 1e-12
    true_distribution /= true_distribution.sum()
    pred_distribution /= pred_distribution.sum()
    midpoint = 0.5 * (true_distribution + pred_distribution)
    return float(
        0.5 * np.sum(true_distribution * np.log2(true_distribution / midpoint))
        + 0.5 * np.sum(pred_distribution * np.log2(pred_distribution / midpoint))
    )


def expected_calibration_error(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    confidence = probability.max(axis=1)
    prediction = probability.argmax(axis=1)
    correct = (prediction == y_true).astype(float)
    error = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            error += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(error)


def edit_distance(first: list[int], second: list[int]) -> int:
    previous = list(range(len(second) + 1))
    for row, left in enumerate(first, start=1):
        current = [row]
        for column, right in enumerate(second, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left != right),
                )
            )
        previous = current
    return previous[-1]


def categorical_dtw(first: list[int], second: list[int]) -> float:
    rows, columns = len(first), len(second)
    matrix = np.full((rows + 1, columns + 1), np.inf)
    matrix[0, 0] = 0.0
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            cost = 0.0 if first[row - 1] == second[column - 1] else 1.0
            matrix[row, column] = cost + min(
                matrix[row - 1, column],
                matrix[row, column - 1],
                matrix[row - 1, column - 1],
            )
    return float(matrix[rows, columns] / max(rows, columns, 1))


def sequence_metrics(frame: pd.DataFrame, indices: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    sequence = frame.iloc[indices][["pid", "time"]].copy()
    sequence["truth"] = labels_to_indices(frame.iloc[indices]["action"])
    sequence["prediction"] = prediction
    levenshtein: list[float] = []
    dtw: list[float] = []
    for _, group in sequence.sort_values(["pid", "time"]).groupby("pid"):
        truth = group["truth"].astype(int).tolist()
        predicted = group["prediction"].astype(int).tolist()
        levenshtein.append(edit_distance(truth, predicted) / max(len(truth), len(predicted), 1))
        dtw.append(categorical_dtw(truth, predicted))
    return {
        "normalized_levenshtein": float(np.mean(levenshtein)),
        "normalized_dtw": float(np.mean(dtw)),
    }


def evaluate_probability(
    frame: pd.DataFrame,
    split: SplitIndices,
    y: np.ndarray,
    probability: np.ndarray,
) -> dict[str, float]:
    truth = y[split.test]
    prediction = probability.argmax(axis=1)
    one_hot = np.eye(len(LABELS))[truth]
    row = {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, prediction, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(truth, probability, labels=np.arange(len(LABELS)))),
        "brier_score": float(np.mean(np.sum((probability - one_hot) ** 2, axis=1))),
        "expected_calibration_error": expected_calibration_error(truth, probability),
        "js_distribution_divergence": distribution_js(truth, prediction),
    }
    row.update(sequence_metrics(frame, split.test, prediction))
    return row


def evaluate_auxiliary_outputs(
    bundle: MultiTaskBundle,
    split: SplitIndices,
    output: dict[str, np.ndarray],
) -> dict[str, float]:
    test = split.test
    intention_valid = bundle.intention_mask[test]
    intention_truth = bundle.intention_target[test][intention_valid]
    intention_prediction = output["intention"][intention_valid].argmax(axis=1)
    belief_mask = bundle.belief_mask[test]
    world_mask = bundle.world_mask[test]
    governance_mask = bundle.governance_mask[test]
    return {
        "intention_proxy_accuracy": float(
            accuracy_score(intention_truth, intention_prediction)
        ),
        "intention_proxy_macro_f1": float(
            f1_score(intention_truth, intention_prediction, average="macro", zero_division=0)
        ),
        "belief_standardized_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        output["belief"][belief_mask]
                        - bundle.belief_target[test][belief_mask]
                    )
                    ** 2
                )
            )
        ),
        "owm_standardized_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        output["world"][world_mask]
                        - bundle.world_target[test][world_mask]
                    )
                    ** 2
                )
            )
        ),
        "governance_standardized_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        output["governance"][governance_mask]
                        - bundle.governance_target[test][governance_mask]
                    )
                    ** 2
                )
            )
        ),
    }


def auxiliary_metric_value(
    bundle: MultiTaskBundle,
    split: SplitIndices,
    output: dict[str, np.ndarray],
    metric: str,
    local_rows: np.ndarray | None = None,
) -> float:
    if local_rows is None:
        local_rows = np.arange(len(split.test))
    global_rows = split.test[local_rows]
    if metric == "intention_proxy_macro_f1":
        valid = bundle.intention_mask[global_rows]
        truth = bundle.intention_target[global_rows][valid]
        prediction = output["intention"][local_rows][valid].argmax(axis=1)
        return float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(5),
                average="macro",
                zero_division=0,
            )
        )
    output_key, target, mask = {
        "belief_standardized_rmse": (
            "belief",
            bundle.belief_target,
            bundle.belief_mask,
        ),
        "owm_standardized_rmse": (
            "world",
            bundle.world_target,
            bundle.world_mask,
        ),
        "governance_standardized_rmse": (
            "governance",
            bundle.governance_target,
            bundle.governance_mask,
        ),
    }[metric]
    valid = mask[global_rows]
    residual = output[output_key][local_rows][valid] - target[global_rows][valid]
    return float(np.sqrt(np.mean(residual**2)))


def directed_effect(previous: float, current: float, direction: str) -> float:
    return current - previous if direction == "higher" else previous - current


def functional_effect_percent(previous: float, current: float, direction: str) -> float:
    effect = directed_effect(previous, current, direction)
    if direction == "higher":
        return 100.0 * effect
    return 100.0 * effect / max(abs(previous), 1e-12)


def paired_seed_sign_flip_p_value(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=float)
    if len(differences) == 0 or np.allclose(differences, 0.0):
        return 1.0
    observed = abs(float(np.mean(differences)))
    null_means = []
    for mask in range(1 << len(differences)):
        signs = np.array(
            [1.0 if mask & (1 << index) else -1.0 for index in range(len(differences))]
        )
        null_means.append(abs(float(np.mean(differences * signs))))
    return float(np.mean(np.asarray(null_means) >= observed - 1e-12))


def paired_auxiliary_player_bootstrap(
    bundle: MultiTaskBundle,
    split: SplitIndices,
    previous_output: dict[str, np.ndarray],
    current_output: dict[str, np.ndarray],
    players: np.ndarray,
    metric: str,
    direction: str,
    repetitions: int,
    seed: int,
) -> tuple[float, float, float, float]:
    previous_value = auxiliary_metric_value(bundle, split, previous_output, metric)
    current_value = auxiliary_metric_value(bundle, split, current_output, metric)
    observed = functional_effect_percent(previous_value, current_value, direction)
    unique_players = np.unique(players)
    player_rows = {player: np.flatnonzero(players == player) for player in unique_players}
    rng = np.random.default_rng(seed)
    effects = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        sampled_players = rng.choice(unique_players, size=len(unique_players), replace=True)
        rows = np.concatenate([player_rows[player] for player in sampled_players])
        previous_sample = auxiliary_metric_value(
            bundle, split, previous_output, metric, rows
        )
        current_sample = auxiliary_metric_value(
            bundle, split, current_output, metric, rows
        )
        effects[repetition] = functional_effect_percent(
            previous_sample, current_sample, direction
        )
    lower, upper = np.quantile(effects, [0.025, 0.975])
    tail_count = min(int(np.sum(effects <= 0)), int(np.sum(effects >= 0)))
    p_value = min(1.0, 2.0 * (tail_count + 1) / (repetitions + 1))
    return observed, float(lower), float(upper), float(p_value)


def paired_player_bootstrap(
    truth: np.ndarray,
    previous: np.ndarray,
    current: np.ndarray,
    players: np.ndarray,
    repetitions: int,
    seed: int,
) -> tuple[float, float, float]:
    unique_players = np.unique(players)
    player_rows = {player: np.flatnonzero(players == player) for player in unique_players}
    rng = np.random.default_rng(seed)
    differences = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        sampled_players = rng.choice(unique_players, size=len(unique_players), replace=True)
        rows = np.concatenate([player_rows[player] for player in sampled_players])
        differences[repetition] = np.mean(current[rows] == truth[rows]) - np.mean(previous[rows] == truth[rows])
    lower, upper = np.quantile(differences, [0.025, 0.975])
    tail_count = min(int(np.sum(differences <= 0)), int(np.sum(differences >= 0)))
    p_value = min(1.0, 2.0 * (tail_count + 1) / (repetitions + 1))
    return float(lower), float(upper), float(p_value)


def mcnemar_p_value(truth: np.ndarray, previous: np.ndarray, current: np.ndarray) -> float:
    previous_correct = previous == truth
    current_correct = current == truth
    previous_only = int(np.sum(previous_correct & ~current_correct))
    current_only = int(np.sum(~previous_correct & current_correct))
    discordant = previous_only + current_only
    if discordant == 0:
        return 1.0
    return float(binomtest(min(previous_only, current_only), discordant, 0.5, alternative="two-sided").pvalue)


def count_multitask_parameters(
    input_dim: int,
    hidden_dim: int,
    dropout: float,
    module_dim: int = 32,
) -> int:
    model = FixedIBDOWMBackbone(
        input_dim,
        hidden_dim,
        module_dim,
        len(LABELS),
        dropout,
    )
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def run_experiment(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    device = select_device(args.device)
    print(f"[device] {device}")
    print("[data] building deterministic player and class sample")
    frame = load_action_sample(
        args.database,
        args.sample_players,
        args.player_offset,
        args.action_per_class,
        args.max_gap_minutes,
    )
    split = make_split(frame, args.split_seed)
    fingerprint = frame_fingerprint(frame)
    print(
        f"[data] rows={len(frame)} players={frame['pid'].nunique()} "
        f"fingerprint={fingerprint[:12]}"
    )
    print("[representation] building train-only auxiliary targets")
    bundle = build_multitask_bundle(frame, split)
    input_fingerprint = hashlib.sha256(
        np.ascontiguousarray(bundle.input_matrix).tobytes()
    ).hexdigest()
    target_fingerprint = hashlib.sha256(
        b"".join(
            np.ascontiguousarray(values).tobytes()
            for values in [
                bundle.belief_target,
                bundle.intention_target,
                bundle.world_target,
                bundle.governance_target,
            ]
        )
    ).hexdigest()
    split_fingerprint = hashlib.sha256(
        split.train.tobytes() + split.validation.tobytes() + split.test.tobytes()
    ).hexdigest()
    print(
        f"[representation] input={input_fingerprint[:12]} "
        f"targets={target_fingerprint[:12]} split={split_fingerprint[:12]}"
    )
    y = labels_to_indices(frame["action"])
    parameter_count = count_multitask_parameters(
        bundle.input_matrix.shape[1], args.hidden_dim, args.dropout
    )
    seeds = [args.split_seed + 1009 * (index + 1) for index in range(args.evaluation_seeds)]
    grid = HYPERPARAMETERS[: args.tuning_trials]
    if not grid:
        raise ValueError("At least one tuning trial is required.")
    trial_rows: list[dict[str, Any]] = []
    tuning_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for configuration, active_modules in CONFIGURATIONS:
        print(f"[tune] {configuration}")
        for trial_index, hyperparameters in enumerate(grid, start=1):
            model, training = train_multitask_backbone(
                bundle,
                y,
                split,
                active_modules,
                args.split_seed,
                hyperparameters,
                args.epochs,
                args.batch_size,
                args.hidden_dim,
                args.dropout,
                device,
            )
            row = {
                "record_type": "tuning",
                "configuration": configuration,
                "trial": trial_index,
                "seed": args.split_seed,
                **hyperparameters,
                **training,
            }
            tuning_lookup[(configuration, trial_index)] = row
            trial_rows.append(row)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    aggregate_trials = []
    for trial_index, hyperparameters in enumerate(grid, start=1):
        rows = [
            tuning_lookup[(configuration, trial_index)]
            for configuration, _ in CONFIGURATIONS
        ]
        aggregate_trials.append(
            {
                "trial": trial_index,
                **hyperparameters,
                "mean_validation_macro_f1": float(
                    np.mean([row["best_validation_macro_f1"] for row in rows])
                ),
                "mean_validation_log_loss": float(
                    np.mean([row["best_validation_log_loss"] for row in rows])
                ),
            }
        )
    shared_best = sorted(
        aggregate_trials,
        key=lambda row: (
            -row["mean_validation_macro_f1"],
            row["mean_validation_log_loss"],
            row["trial"],
        ),
    )[0]
    selected = {
        "learning_rate": float(shared_best["learning_rate"]),
        "weight_decay": float(shared_best["weight_decay"]),
        "auxiliary_weight": float(shared_best["auxiliary_weight"]),
    }
    print(
        f"[selection] shared trial={shared_best['trial']} "
        f"lr={selected['learning_rate']:.4g} "
        f"wd={selected['weight_decay']:.4g} aux={selected['auxiliary_weight']:.2f}"
    )
    summary_rows: list[dict[str, Any]] = []
    ensemble_predictions: dict[str, np.ndarray] = {}
    ensemble_outputs: dict[str, dict[str, np.ndarray]] = {}
    seed_action_by_configuration: dict[str, list[dict[str, float]]] = {}
    seed_auxiliary_by_configuration: dict[str, list[dict[str, float]]] = {}
    previous_name: str | None = None
    previous_metrics: dict[str, float] | None = None

    for order, (configuration, active_modules) in enumerate(CONFIGURATIONS, start=1):
        print(
            f"[final] {configuration} lr={selected['learning_rate']:.4g} "
            f"wd={selected['weight_decay']:.4g} aux={selected['auxiliary_weight']:.2f}"
        )
        seed_outputs: list[dict[str, np.ndarray]] = []
        seed_metrics: list[dict[str, float]] = []
        seed_auxiliary_metrics: list[dict[str, float]] = []
        for seed in seeds:
            model, training = train_multitask_backbone(
                bundle,
                y,
                split,
                active_modules,
                seed,
                selected,
                args.epochs,
                args.batch_size,
                args.hidden_dim,
                args.dropout,
                device,
            )
            test_tensor = torch.tensor(
                bundle.input_matrix[split.test], dtype=torch.float32, device=device
            )
            output = predict_multitask_outputs(model, test_tensor)
            metrics = evaluate_probability(frame, split, y, output["decision"])
            auxiliary_metrics = evaluate_auxiliary_outputs(bundle, split, output)
            seed_outputs.append(output)
            seed_metrics.append(metrics)
            seed_auxiliary_metrics.append(auxiliary_metrics)
            trial_rows.append(
                {
                    "record_type": "final_seed",
                    "configuration": configuration,
                    "trial": np.nan,
                    "seed": seed,
                    **selected,
                    **training,
                    **metrics,
                    **auxiliary_metrics,
                }
            )
            del model, test_tensor
            if device.type == "cuda":
                torch.cuda.empty_cache()
        ensemble_output = {
            key: np.mean([output[key] for output in seed_outputs], axis=0)
            for key in seed_outputs[0]
        }
        ensemble_metrics = evaluate_probability(
            frame, split, y, ensemble_output["decision"]
        )
        ensemble_auxiliary = evaluate_auxiliary_outputs(bundle, split, ensemble_output)
        ensemble_prediction = ensemble_output["decision"].argmax(axis=1)
        ensemble_predictions[configuration] = ensemble_prediction
        ensemble_outputs[configuration] = ensemble_output
        seed_action_by_configuration[configuration] = seed_metrics
        seed_auxiliary_by_configuration[configuration] = seed_auxiliary_metrics
        final_times = [
            trial["training_seconds"]
            for trial in trial_rows
            if trial["record_type"] == "final_seed"
            and trial["configuration"] == configuration
        ]
        row: dict[str, Any] = {
            "order": order,
            "configuration": configuration,
            "active_modules": "+".join(
                module
                for module in ["I", "B", "D", "OWM", "G"]
                if module in active_modules
            ),
            "input_dimension": bundle.input_matrix.shape[1],
            "active_input_dimension": bundle.input_matrix.shape[1],
            "trainable_parameters": parameter_count,
            "tuning_trials": len(grid),
            "epochs_per_run": args.epochs,
            "evaluation_seeds": len(seeds),
            "selected_learning_rate": selected["learning_rate"],
            "selected_weight_decay": selected["weight_decay"],
            "selected_auxiliary_weight": selected["auxiliary_weight"],
            "shared_tuning_trial": int(shared_best["trial"]),
            "validation_macro_f1": tuning_lookup[
                (configuration, int(shared_best["trial"]))
            ]["best_validation_macro_f1"],
            "accuracy_mean": float(
                np.mean([metric["accuracy"] for metric in seed_metrics])
            ),
            "accuracy_std": float(
                np.std([metric["accuracy"] for metric in seed_metrics], ddof=1)
            )
            if len(seed_metrics) > 1
            else 0.0,
            "macro_f1_mean": float(
                np.mean([metric["macro_f1"] for metric in seed_metrics])
            ),
            "macro_f1_std": float(
                np.std([metric["macro_f1"] for metric in seed_metrics], ddof=1)
            )
            if len(seed_metrics) > 1
            else 0.0,
            "training_seconds_mean": float(np.mean(final_times)),
            **{
                f"{metric}_mean": float(
                    np.mean([seed_metric[metric] for seed_metric in seed_auxiliary_metrics])
                )
                for metric in AUXILIARY_METRICS
            },
            **{
                f"{metric}_std": (
                    float(
                        np.std(
                            [seed_metric[metric] for seed_metric in seed_auxiliary_metrics],
                            ddof=1,
                        )
                    )
                    if len(seed_auxiliary_metrics) > 1
                    else 0.0
                )
                for metric in AUXILIARY_METRICS
            },
            **{f"ensemble_{key}": value for key, value in ensemble_metrics.items()},
            **{f"ensemble_{key}": value for key, value in ensemble_auxiliary.items()},
            "delta_accuracy_from_previous": np.nan,
            "delta_macro_f1_from_previous": np.nan,
            "accuracy_delta_ci_low": np.nan,
            "accuracy_delta_ci_high": np.nan,
            "player_bootstrap_p_value": np.nan,
            "mcnemar_p_value": np.nan,
            "endpoint_delta_accuracy_from_D": np.nan,
            "endpoint_accuracy_ci_low": np.nan,
            "endpoint_accuracy_ci_high": np.nan,
            "endpoint_player_bootstrap_p_value": np.nan,
            "endpoint_mcnemar_p_value": np.nan,
            "endpoint_seed_delta_mean": np.nan,
            "endpoint_seed_delta_std": np.nan,
            "endpoint_seed_p_value": np.nan,
            "primary_module_metric": "",
            "module_effect_seed_mean": np.nan,
            "module_effect_seed_std": np.nan,
            "module_effect_seed_p_value": np.nan,
            "module_effect_percent": np.nan,
            "module_effect_ci_low": np.nan,
            "module_effect_ci_high": np.nan,
            "module_effect_player_bootstrap_p_value": np.nan,
            "dataset_sha256": fingerprint,
            "input_sha256": input_fingerprint,
            "auxiliary_targets_sha256": target_fingerprint,
            "split_sha256": split_fingerprint,
        }
        if previous_name is not None and previous_metrics is not None:
            truth = y[split.test]
            previous_prediction = ensemble_predictions[previous_name]
            players = frame.iloc[split.test]["pid"].to_numpy()
            low, high, bootstrap_p = paired_player_bootstrap(
                truth,
                previous_prediction,
                ensemble_prediction,
                players,
                args.bootstrap_repetitions,
                args.split_seed + order,
            )
            row["delta_accuracy_from_previous"] = (
                ensemble_metrics["accuracy"] - previous_metrics["accuracy"]
            )
            row["delta_macro_f1_from_previous"] = (
                ensemble_metrics["macro_f1"] - previous_metrics["macro_f1"]
            )
            row["accuracy_delta_ci_low"] = low
            row["accuracy_delta_ci_high"] = high
            row["player_bootstrap_p_value"] = bootstrap_p
            row["mcnemar_p_value"] = mcnemar_p_value(
                truth, previous_prediction, ensemble_prediction
            )
            primary_metric, direction = STAGE_PRIMARY_METRICS[configuration]
            previous_seed_auxiliary = seed_auxiliary_by_configuration[previous_name]
            current_seed_auxiliary = seed_auxiliary_by_configuration[configuration]
            seed_effects = np.asarray(
                [
                    directed_effect(
                        previous[primary_metric], current[primary_metric], direction
                    )
                    for previous, current in zip(
                        previous_seed_auxiliary, current_seed_auxiliary, strict=True
                    )
                ],
                dtype=float,
            )
            (
                functional_effect,
                auxiliary_ci_low,
                auxiliary_ci_high,
                auxiliary_bootstrap_p,
            ) = paired_auxiliary_player_bootstrap(
                bundle,
                split,
                ensemble_outputs[previous_name],
                ensemble_output,
                players,
                primary_metric,
                direction,
                args.bootstrap_repetitions,
                args.split_seed + 100 + order,
            )
            row["primary_module_metric"] = primary_metric
            row["module_effect_seed_mean"] = float(np.mean(seed_effects))
            row["module_effect_seed_std"] = (
                float(np.std(seed_effects, ddof=1)) if len(seed_effects) > 1 else 0.0
            )
            row["module_effect_seed_p_value"] = paired_seed_sign_flip_p_value(
                seed_effects
            )
            row["module_effect_percent"] = functional_effect
            row["module_effect_ci_low"] = auxiliary_ci_low
            row["module_effect_ci_high"] = auxiliary_ci_high
            row["module_effect_player_bootstrap_p_value"] = auxiliary_bootstrap_p
        summary_rows.append(row)
        previous_name = configuration
        previous_metrics = ensemble_metrics
        print(
            f"[result] {configuration} accuracy={ensemble_metrics['accuracy']:.4f} "
            f"macro_f1={ensemble_metrics['macro_f1']:.4f} "
            f"dtw={ensemble_metrics['normalized_dtw']:.4f}"
        )

    baseline_name = CONFIGURATIONS[0][0]
    endpoint_name = CONFIGURATIONS[-1][0]
    truth = y[split.test]
    players = frame.iloc[split.test]["pid"].to_numpy()
    endpoint_low, endpoint_high, endpoint_bootstrap_p = paired_player_bootstrap(
        truth,
        ensemble_predictions[baseline_name],
        ensemble_predictions[endpoint_name],
        players,
        args.bootstrap_repetitions,
        args.split_seed + 500,
    )
    endpoint_seed_effects = np.asarray(
        [
            endpoint["accuracy"] - baseline["accuracy"]
            for baseline, endpoint in zip(
                seed_action_by_configuration[baseline_name],
                seed_action_by_configuration[endpoint_name],
                strict=True,
            )
        ],
        dtype=float,
    )
    endpoint_row = summary_rows[-1]
    endpoint_row["endpoint_delta_accuracy_from_D"] = (
        endpoint_row["ensemble_accuracy"] - summary_rows[0]["ensemble_accuracy"]
    )
    endpoint_row["endpoint_accuracy_ci_low"] = endpoint_low
    endpoint_row["endpoint_accuracy_ci_high"] = endpoint_high
    endpoint_row["endpoint_player_bootstrap_p_value"] = endpoint_bootstrap_p
    endpoint_row["endpoint_mcnemar_p_value"] = mcnemar_p_value(
        truth,
        ensemble_predictions[baseline_name],
        ensemble_predictions[endpoint_name],
    )
    endpoint_row["endpoint_seed_delta_mean"] = float(np.mean(endpoint_seed_effects))
    endpoint_row["endpoint_seed_delta_std"] = float(
        np.std(endpoint_seed_effects, ddof=1)
    )
    endpoint_row["endpoint_seed_p_value"] = paired_seed_sign_flip_p_value(
        endpoint_seed_effects
    )

    transition_seconds = (
        pd.to_datetime(frame["next_time"]) - pd.to_datetime(frame["time"])
    ).dt.total_seconds()
    metadata = {
        "device": str(device),
        "torch": torch.__version__,
        "duckdb": duckdb.__version__,
        "python": platform.python_version(),
        "database": str(args.database.resolve()),
        "dataset_sha256": fingerprint,
        "input_sha256": input_fingerprint,
        "auxiliary_targets_sha256": target_fingerprint,
        "split_sha256": split_fingerprint,
        "rows": len(frame),
        "players": int(frame["pid"].nunique()),
        "temporal_protocol": {
            "strict_next_event": bool((transition_seconds > 0).all()),
            "non_strict_rows": int((transition_seconds <= 0).sum()),
            "minimum_gap_seconds": float(transition_seconds.min()),
            "maximum_gap_seconds": float(transition_seconds.max()),
            "maximum_allowed_gap_minutes": int(args.max_gap_minutes),
        },
        "player_sampling": {
            "eligible_hash_offset": int(args.player_offset),
            "eligible_hash_limit": int(args.sample_players),
            "current_hash_ranks": (
                f"{args.player_offset + 1}-{args.player_offset + args.sample_players}"
            ),
            "locked_development_hash_ranks": "1-2000",
            "disjoint_from_locked_development": bool(args.player_offset >= 2000),
        },
        "class_counts": frame["action"].value_counts().reindex(LABELS, fill_value=0).to_dict(),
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
        "representation_dimensions": {
            "observable_input": bundle.input_matrix.shape[1],
            "intention_control_slot": 32,
            "belief_control_slot": 32,
            "world_control_slot": 32,
            "governance_control_slot": 32,
        },
        "representation_features": bundle.input_feature_names,
        "forbidden_decision_features": sorted(FORBIDDEN_DECISION_FEATURES),
        "representation_diagnostics": bundle.diagnostics,
        "trainable_parameters": parameter_count,
        "hyperparameter_grid": grid,
        "shared_hyperparameter_selection": {
            "criterion": "highest mean validation Macro-F1 across all five configurations",
            "selected_trial": int(shared_best["trial"]),
            "selected_hyperparameters": selected,
            "aggregate_trials": aggregate_trials,
        },
        "auxiliary_module_weights": AUXILIARY_MODULE_WEIGHTS,
        "evaluation_seeds": seeds,
        "deterministic_execution": {
            "torch_deterministic_algorithms": True,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "tf32_enabled": False,
            "cpu_threads": 1,
            "sql_total_order": True,
        },
        "capacity_matching": (
            "All four latent slots remain trainable and feed the Decision head in every "
            "configuration; active modules add semantic auxiliary supervision only."
        ),
        "world_context_control": (
            "A capacity-matched seven-feature sigmoid gate exposes detached OWM predictions "
            "to Decision in every configuration; the gate prevents Decision gradients from "
            "rewriting the semantic prediction head."
        ),
        "gradient_isolation": (
            "Auxiliary losses jointly regularize the shared observable encoder and their "
            "semantic branches; fixed module multipliers limit negative transfer."
        ),
    }
    return pd.DataFrame(summary_rows), pd.DataFrame(trial_rows), metadata


def format_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        if abs(float(value)) < 0.001 and float(value) != 0:
            return f"{float(value):.2e}"
        return f"{float(value):.4f}"
    return str(value)


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(format_value(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def write_report(summary: pd.DataFrame, metadata: dict[str, Any], path: Path) -> None:
    result_columns = [
        "configuration",
        "trainable_parameters",
        "accuracy_mean",
        "accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
        "ensemble_accuracy",
        "ensemble_macro_f1",
        "ensemble_normalized_dtw",
        "delta_accuracy_from_previous",
        "selected_auxiliary_weight",
    ]
    effect_columns = [
        "configuration",
        "delta_accuracy_from_previous",
        "accuracy_delta_ci_low",
        "accuracy_delta_ci_high",
        "player_bootstrap_p_value",
        "mcnemar_p_value",
    ]
    module_columns = [
        "configuration",
        "primary_module_metric",
        "module_effect_seed_mean",
        "module_effect_seed_std",
        "module_effect_seed_p_value",
        "module_effect_percent",
        "module_effect_ci_low",
        "module_effect_ci_high",
        "module_effect_player_bootstrap_p_value",
    ]
    endpoint_columns = [
        "configuration",
        "endpoint_delta_accuracy_from_D",
        "endpoint_accuracy_ci_low",
        "endpoint_accuracy_ci_high",
        "endpoint_player_bootstrap_p_value",
        "endpoint_mcnemar_p_value",
        "endpoint_seed_delta_mean",
        "endpoint_seed_delta_std",
        "endpoint_seed_p_value",
    ]
    positive_action = summary[
        summary["accuracy_delta_ci_low"].notna()
        & (summary["accuracy_delta_ci_low"] > 0)
    ]["configuration"].tolist()
    negative_action = summary[
        summary["accuracy_delta_ci_high"].notna()
        & (summary["accuracy_delta_ci_high"] < 0)
    ]["configuration"].tolist()
    significant_function = summary[
        summary["module_effect_ci_low"].notna() & (summary["module_effect_ci_low"] > 0)
    ]["configuration"].tolist()
    endpoint_supported = bool(summary.iloc[-1]["endpoint_accuracy_ci_low"] > 0)
    lines = [
        "# Clean Capacity-Matched IBD-OWM Ablation",
        "",
        "## Fairness Protocol",
        "",
        f"- Dataset fingerprint: `{metadata['dataset_sha256']}`",
        f"- Observable-input fingerprint: `{metadata['input_sha256']}`",
        f"- Auxiliary-target fingerprint: `{metadata['auxiliary_targets_sha256']}`",
        f"- Split-index fingerprint: `{metadata['split_sha256']}`",
        f"- Rows / players: {metadata['rows']} / {metadata['players']}",
        f"- Balanced action counts: {json.dumps(metadata['class_counts'])}",
        f"- Deterministic player cohort: {json.dumps(metadata['player_sampling'])}",
        f"- Strict temporal transition audit: {json.dumps(metadata['temporal_protocol'])}",
        f"- Player-disjoint split rows: {json.dumps(metadata['split_rows'])}",
        f"- Player-disjoint split players: {json.dumps(metadata['split_players'])}",
        f"- Fixed decision-backbone parameters: {metadata['trainable_parameters']}",
        f"- Fixed representation dimensions: {json.dumps(metadata['representation_dimensions'])}",
        f"- Equal tuning grid: {json.dumps(metadata['hyperparameter_grid'])}",
        f"- Shared hyperparameter selection: {json.dumps(metadata['shared_hyperparameter_selection'])}",
        f"- Equal final evaluation seeds: {metadata['evaluation_seeds']}",
        f"- Deterministic execution: {json.dumps(metadata['deterministic_execution'])}",
        f"- Capacity matching: {metadata['capacity_matching']}",
        f"- OWM context control: {metadata['world_context_control']}",
        f"- Gradient isolation: {metadata['gradient_isolation']}",
        f"- Fixed module loss multipliers: {json.dumps(metadata['auxiliary_module_weights'])}",
        "- All configurations use the same observable input, full latent paths, optimizer search, epoch count, and evaluation seeds.",
        "- Active I/B/OWM/G modules add only their semantic auxiliary supervision; inactive paths remain trainable control slots through the Decision loss.",
        "- Goal, Belief, OWM, and Governance targets are available only to training-player losses and are never supplied as validation/test inputs.",
        "- Observed future columns are excluded from every Decision-backbone input.",
        "",
        "## Main Results",
        "",
        markdown_table(summary[result_columns]),
        "",
        "## Adjacent Module Effects",
        "",
        markdown_table(summary[effect_columns].iloc[1:]),
        "",
        "The confidence intervals are player-clustered bootstrap intervals. McNemar tests use the paired ensemble predictions on the same test observations.",
        "",
        "## Full-versus-D Endpoint",
        "",
        markdown_table(summary[endpoint_columns].tail(1)),
        "",
        "This endpoint comparison is reported separately from adjacent increments. A positive point estimate without an interval excluding zero is treated as parity, not as evidence of an end-to-end predictive gain.",
        "",
        "## Prespecified Module-Function Effects",
        "",
        markdown_table(summary[module_columns].iloc[1:]),
        "",
        "Positive effects indicate improvement. B, OWM, and Governance use relative RMSE reduction (%); I uses the absolute goal-proxy Macro-F1 increase in percentage points. Confidence intervals and p-values use paired player-clustered bootstrap samples. Seed p-values use an exact paired sign-flip test.",
        "",
        "## Auxiliary Target Diagnostics",
        "",
        f"- Target coverage: Belief={metadata['representation_diagnostics']['belief_target_coverage']:.4f}, Goal={metadata['representation_diagnostics']['intention_target_coverage']:.4f}, OWM={metadata['representation_diagnostics']['world_target_coverage']:.4f}, Governance={metadata['representation_diagnostics']['governance_target_coverage']:.4f}",
        f"- Horizon goal/action NMI: {metadata['representation_diagnostics']['intention_action_nmi']:.4f}",
        f"- Horizon goal counts: {json.dumps(metadata['representation_diagnostics']['intention_target_counts'])}",
        "",
        "## Interpretation Rule",
        "",
        "Action prediction and module function are evaluated separately. An action increment is supported only when its player-bootstrap 95% interval excludes zero; a module-function increment is supported only when its prespecified functional-effect interval is strictly positive.",
        f"Supported positive adjacent action effects: {', '.join(positive_action) if positive_action else 'none'}.",
        f"Supported negative adjacent action effects: {', '.join(negative_action) if negative_action else 'none'}.",
        f"Supported Full-versus-D action endpoint: {'yes' if endpoint_supported else 'no'}.",
        f"Supported module-function increments in this run: {', '.join(significant_function) if significant_function else 'none'}.",
        "The Full IBD-OWM row adds future-risk supervision to the capacity-matched Governance slot. It remains an observational prediction ablation and is not evidence of a causal governance effect.",
        "",
        "## Leakage Audit",
        "",
        "Forbidden raw future fields: `" + "`, `".join(metadata["forbidden_decision_features"]) + "`.",
        "Every supervised action target occurs at a strictly later timestamp than its origin; equal-timestamp event pairs are excluded because their order is not identifiable.",
        "Future goal-proxy actions, progress delta, psychology delta, next-event time gap, and future governance risk are used only as auxiliary training labels for training players. Validation and test inference receives observable current/history features only.",
        "",
        "## Runtime Environment",
        "",
        f"- Device: {metadata['device']}",
        f"- Python: {metadata['python']}",
        f"- PyTorch: {metadata['torch']}",
        f"- DuckDB: {metadata['duckdb']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(summary: pd.DataFrame, output: Path) -> None:
    labels = ["D", "B+D", "I+B+D", "IBD+\nOWM", "Full\nIBD-OWM"]
    positions = np.arange(len(summary))
    figure, axes = plt.subplots(1, 3, figsize=(12.2, 3.45), constrained_layout=True)
    colors = {
        "accuracy": "#484878",
        "f1": "#B64342",
        "delta": "#42949E",
        "function": "#2E9E44",
    }

    axes[0].errorbar(
        positions,
        summary["accuracy_mean"],
        yerr=summary["accuracy_std"],
        marker="o",
        linewidth=2,
        capsize=3,
        color=colors["accuracy"],
        label="Accuracy",
    )
    axes[0].errorbar(
        positions,
        summary["macro_f1_mean"],
        yerr=summary["macro_f1_std"],
        marker="s",
        linewidth=2,
        capsize=3,
        color=colors["f1"],
        label="Macro-F1",
    )
    axes[0].set_xticks(positions, labels)
    axes[0].set_ylabel("Test score")
    axes[0].set_title("A  Fixed-capacity predictive performance")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=2, loc="lower right")

    effects = summary.iloc[1:].copy()
    action_estimates = np.append(
        effects["delta_accuracy_from_previous"].to_numpy(dtype=float),
        float(summary.iloc[-1]["endpoint_delta_accuracy_from_D"]),
    )
    action_ci_low = np.append(
        effects["accuracy_delta_ci_low"].to_numpy(dtype=float),
        float(summary.iloc[-1]["endpoint_accuracy_ci_low"]),
    )
    action_ci_high = np.append(
        effects["accuracy_delta_ci_high"].to_numpy(dtype=float),
        float(summary.iloc[-1]["endpoint_accuracy_ci_high"]),
    )
    action_positions = np.arange(len(action_estimates))
    lower = np.maximum(
        action_estimates - action_ci_low, 0.0
    )
    upper = np.maximum(
        action_ci_high - action_estimates, 0.0
    )
    axes[1].axhline(0.0, color="#333333", linewidth=1)
    axes[1].errorbar(
        action_positions,
        action_estimates,
        yerr=np.vstack([lower, upper]),
        fmt="o",
        markersize=6,
        linewidth=2,
        capsize=4,
        color=colors["delta"],
    )
    axes[1].set_xticks(action_positions, ["+B", "+I", "+OWM", "+G", "Full-D"])
    axes[1].set_ylabel("Accuracy change")
    axes[1].set_title("B  Adjacent action effect (95% CI)")
    axes[1].grid(axis="y", alpha=0.25)

    module_labels = ["B: belief\nRMSE", "I: goal\nMacro-F1", "OWM: world\nRMSE", "G: risk\nRMSE"]
    module_positions = np.arange(len(effects))
    functional_effect = effects["module_effect_percent"].to_numpy(dtype=float)
    functional_lower = np.maximum(
        functional_effect - effects["module_effect_ci_low"].to_numpy(dtype=float), 0.0
    )
    functional_upper = np.maximum(
        effects["module_effect_ci_high"].to_numpy(dtype=float) - functional_effect, 0.0
    )
    axes[2].axhline(0.0, color="#333333", linewidth=1)
    axes[2].errorbar(
        module_positions,
        functional_effect,
        yerr=np.vstack([functional_lower, functional_upper]),
        fmt="o",
        markersize=6,
        linewidth=2,
        capsize=4,
        color=colors["function"],
    )
    axes[2].set_xticks(module_positions, module_labels)
    axes[2].set_ylabel("Gain (RMSE reduction %, F1 +pp)")
    axes[2].set_title("C  Prespecified module function (95% CI)")
    axes[2].grid(axis="y", alpha=0.25)
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(axis="x", labelsize=8)
    figure.savefig(output, dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def write_outputs(summary: pd.DataFrame, trials: pd.DataFrame, metadata: dict[str, Any]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "ibd_ablation_results.csv"
    trials_path = RESULTS / "ibd_ablation_trials.csv"
    report_path = RESULTS / "ibd_ablation_report.md"
    figure_path = RESULTS / "ibd_ablation.png"
    vector_figure_path = RESULTS / "ibd_ablation.svg"
    summary.to_csv(summary_path, index=False)
    trials.to_csv(trials_path, index=False)
    write_report(summary, metadata, report_path)
    plot_results(summary, figure_path)
    print("[done] wrote")
    for path in [summary_path, trials_path, report_path, figure_path, vector_figure_path]:
        print(f"  - {path}")


def main() -> None:
    args = parse_args()
    if args.tuning_trials > len(HYPERPARAMETERS):
        raise ValueError(f"At most {len(HYPERPARAMETERS)} tuning trials are defined.")
    summary, trials, metadata = run_experiment(args)
    write_outputs(summary, trials, metadata)


if __name__ == "__main__":
    main()
