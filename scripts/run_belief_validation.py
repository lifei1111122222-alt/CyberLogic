"""Leakage-controlled validation of Goal-conditioned Belief Mapping.

The experiment separates next-report level tracking from psychological change
prediction. A frozen Goal encoder is trained on disjoint development players;
formal Belief evaluation then uses player-grouped out-of-fold predictions only.
Behavior-derived Goal proxies are computational labels, not human intentions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import duckdb
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, hstack
from scipy.stats import pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    normalized_mutual_info_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import run_ibd_ablation as ablation
import run_architecture_study as architecture


DATABASE = ROOT / "data" / "interim" / "powerwash.duckdb"
RESULTS = ROOT / "results"
MPL_CACHE = ROOT / ".matplotlib_cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


GOALS = [
    "complete_task",
    "restore_wellbeing",
    "take_break",
    "explore_switch",
    "quit_session",
]
GOAL_DISPLAY = {
    "complete_task": "Complete task",
    "restore_wellbeing": "Restore wellbeing",
    "take_break": "Take break",
    "explore_switch": "Explore/switch",
    "quit_session": "Quit session",
}
PSYCHOLOGICAL_DIMENSIONS = [
    "Autonomy",
    "Competence",
    "Enjoyment",
    "Focus",
    "Immersion",
    "Wellbeing",
]
ACTIONS = ["continue", "pause", "quit", "switch_task"]
MEANINGFUL_CHANGE = 50.0
SCORE_MIN = 1.0
SCORE_MAX = 1000.0
PSYCHOLOGY_MAX_GAP_DAYS = 30
BEHAVIOR_FORMAL_RANK_END = 4000
SEED = 2026

STATE_NUMERIC = [
    "psychological_score",
    "previous_same_dim_score",
    "previous_same_dim_delta",
    "time_since_previous_same_dim_hours",
    "playtime_min",
    "task_progress",
    "campaign_progress",
    "playtime_lag_1",
    "task_progress_lag_1",
    "pos_x",
    "pos_y",
    "pos_z",
    "is_idle_in_game",
    "hour_sin",
    "hour_cos",
]
STATE_CATEGORICAL = [
    "psychological_dimension",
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
CONDITION_MODULATORS = [
    "psychological_score",
    "previous_same_dim_delta",
    "time_since_previous_same_dim_hours",
    "playtime_min",
    "task_progress",
    "campaign_progress",
]
LEARNING_NUMERIC = [
    "psychological_score",
    "playtime_min",
    "task_progress",
    "campaign_progress",
]
LEARNING_CATEGORICAL = ["psychological_dimension"]
GOAL_ENCODER_NUMERIC = [
    "playtime_min",
    "task_progress",
    "campaign_progress",
    "psychological_score",
    "playtime_lag_1",
    "task_progress_lag_1",
    "pos_x",
    "pos_y",
    "pos_z",
    "is_idle_in_game",
    "hour_sin",
    "hour_cos",
]
GOAL_ENCODER_CATEGORICAL = [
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
FORBIDDEN_BELIEF_FEATURES = {
    "next_score_same_dimension",
    "score_delta",
    "hours_to_next_survey",
    "next_survey_time_same_dimension",
    "future_action_1",
    "future_action_2",
    "future_action_3",
    "future_action_4",
    "future_action_5",
    "future_event_1",
    "future_event_2",
    "future_event_3",
    "future_event_4",
    "future_event_5",
}

OUTPUTS = {
    "results": RESULTS / "belief_validation_results.csv",
    "comparisons": RESULTS / "belief_validation_comparisons.csv",
    "trials": RESULTS / "belief_validation_trials.csv",
    "cases": RESULTS / "belief_validation_cases.csv",
    "predictions": RESULTS / "belief_validation_predictions.parquet",
    "learning_curve": RESULTS / "belief_validation_learning_curve.csv",
    "permutations": RESULTS / "belief_validation_permutations.csv",
    "report": RESULTS / "belief_validation_report.md",
    "png": RESULTS / "belief_validation.png",
    "svg": RESULTS / "belief_validation.svg",
}
LEGACY_BELIEF_OUTPUTS = [
    RESULTS / "metrics_psychology.csv",
    RESULTS / "metrics_psychology_updated.csv",
    RESULTS / "supplement_psychology_metrics.csv",
    RESULTS / "bid_tuning_psychology_metrics.csv",
    RESULTS / "sid_belief_metrics.csv",
    RESULTS / "figures" / "psychology_predicted_vs_actual.png",
]

MODEL_DISPLAY = {
    "persistence": "Persistence",
    "ridge_state": "Ridge: state",
    "ridge_state_predicted_goal": "Ridge: state + predicted Goal",
    "goal_conditioned_belief": "Goal-conditioned Belief",
    "shuffled_goal_conditioned_belief": "Shuffled-Goal conditioned Belief",
    "legacy_goal_conditioned_belief": "Legacy-Goal conditioned Belief",
    "action_conditioned_belief": "Action-conditioned Belief",
    "hgb_state": "HGB: state",
    "hgb_state_legacy_goal": "HGB: state + legacy Goal",
    "hgb_state_action_representation": "HGB: state + action representation",
    "hgb_state_shuffled_goal": "HGB: state + shuffled Goal",
    "hgb_state_predicted_goal": "HGB: state + predicted Goal",
}


@dataclass
class FrozenEncoder:
    preprocessor: ColumnTransformer
    model: HistGradientBoostingClassifier
    classes: list[str]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.preprocessor.transform(
            frame[GOAL_ENCODER_NUMERIC + GOAL_ENCODER_CATEGORICAL]
        )
        probability = self.model.predict_proba(matrix)
        output = np.zeros((len(frame), len(self.classes)), dtype=np.float64)
        for model_column, class_index in enumerate(self.model.classes_.astype(int)):
            output[:, class_index] = probability[:, model_column]
        return output


@dataclass
class FrozenA17Encoder:
    preprocessor: ColumnTransformer
    checkpoint_paths: list[Path]
    tree_model: Any
    candidate: architecture.Candidate
    device: torch.device

    @staticmethod
    def sequence_index(frame: pd.DataFrame, length: int) -> tuple[np.ndarray, np.ndarray]:
        key = "source_event_key" if "source_event_key" in frame else "event_key"
        working = frame[["pid", "time", key]].copy()
        working["_row"] = np.arange(len(frame), dtype=np.int64)
        working["time"] = pd.to_datetime(working["time"], errors="coerce")
        working[key] = working[key].astype(str)
        working = working.sort_values(
            ["pid", "time", key, "_row"], kind="mergesort"
        )
        contexts = np.empty((len(frame), length), dtype=np.int32)
        lengths = np.empty(len(frame), dtype=np.int16)
        for _, group in working.groupby("pid", sort=False, observed=True):
            rows = group["_row"].to_numpy(dtype=np.int64)
            for position, row in enumerate(rows):
                history = rows[max(0, position - length + 1) : position + 1]
                contexts[row].fill(int(history[0]))
                contexts[row, -len(history) :] = history
                lengths[row] = len(history)
        context_times = pd.to_datetime(frame["time"]).to_numpy()[contexts]
        current_times = pd.to_datetime(frame["time"]).to_numpy()[:, None]
        if np.any(context_times > current_times):
            raise AssertionError("A future row entered frozen A17 inference.")
        return contexts, lengths

    def predict_outputs(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        features = ablation.DECISION_NUMERIC + ablation.DECISION_CATEGORICAL
        prepared = frame.copy()
        for column in ablation.DECISION_NUMERIC:
            if column not in prepared:
                prepared[column] = np.nan
        for column in ablation.DECISION_CATEGORICAL:
            if column not in prepared:
                prepared[column] = "unknown"
        matrix = self.preprocessor.transform(prepared[features]).astype(np.float32)
        contexts, lengths = self.sequence_index(frame, self.candidate.sequence_length)
        tree_probability = self.tree_model.predict_proba(matrix)
        tree_logits = architecture.probability_to_centered_logits(tree_probability)
        totals: dict[str, np.ndarray] = {
            "decision": np.zeros((len(frame), len(ACTIONS)), dtype=np.float64),
            "intention": np.zeros((len(frame), len(GOALS)), dtype=np.float64),
        }
        for checkpoint_path in self.checkpoint_paths:
            model, candidate, _ = architecture.load_strengthened_checkpoint(
                checkpoint_path, matrix.shape[1], self.device
            )
            if candidate != self.candidate:
                raise AssertionError("Frozen A17 checkpoint candidates differ.")
            for start in range(0, len(frame), 4096):
                stop = min(len(frame), start + 4096)
                output = architecture.predict_arrays(
                    model,
                    matrix[contexts[start:stop]],
                    lengths[start:stop],
                    tree_logits[start:stop],
                    candidate,
                    self.device,
                    batch_size=4096,
                )
                totals["decision"][start:stop] += output["decision"]
                totals["intention"][start:stop] += output["intention"]
            del model
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return {
            key: value / len(self.checkpoint_paths) for key, value in totals.items()
        }

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_outputs(frame)["intention"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--development-players", type=int, default=2000)
    parser.add_argument("--development-offset", type=int, default=4000)
    parser.add_argument("--formal-players", type=int, default=3000)
    parser.add_argument("--formal-offset", type=int, default=6000)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--max-gap-minutes", type=int, default=720)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--sign-flip-repetitions", type=int, default=50000)
    parser.add_argument("--goal-permutations", type=int, default=50)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def clean_current_outputs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for path in OUTPUTS.values():
        if path.exists():
            path.unlink()


def hash_frame(frame: pd.DataFrame, columns: list[str]) -> str:
    canonical = frame[columns].copy()
    canonical = canonical.sort_values(columns, kind="mergesort", na_position="last")
    hashed = pd.util.hash_pandas_object(canonical, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def parse_position(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    position = output.get("current_position", pd.Series(index=output.index, dtype="object"))
    extracted = position.astype(str).str.extract(
        r"(?P<pos_x>-?\d+(?:\.\d+)?).*?(?P<pos_y>-?\d+(?:\.\d+)?).*?(?P<pos_z>-?\d+(?:\.\d+)?)"
    )
    for column in ["pos_x", "pos_y", "pos_z"]:
        output[column] = pd.to_numeric(extracted[column], errors="coerce")
    return output


def prepare_common_frame(frame: pd.DataFrame) -> pd.DataFrame:
    output = parse_position(frame.reset_index(drop=True))
    idle_map = {
        "true": 1.0,
        "false": 0.0,
        "1": 1.0,
        "0": 0.0,
        "yes": 1.0,
        "no": 0.0,
    }
    output["is_idle_in_game"] = (
        output.get("is_idle_in_game_raw", pd.Series(index=output.index, dtype="object"))
        .astype(str)
        .str.lower()
        .map(idle_map)
    )
    output["time"] = pd.to_datetime(output["time"], errors="coerce")
    hour = output["time"].dt.hour.fillna(0) + output["time"].dt.minute.fillna(0) / 60.0
    output["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    output["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    numeric = sorted(set(STATE_NUMERIC + GOAL_ENCODER_NUMERIC))
    for column in numeric:
        if column not in output:
            output[column] = np.nan
        output[column] = pd.to_numeric(output[column], errors="coerce")
    categorical = sorted(set(STATE_CATEGORICAL + GOAL_ENCODER_CATEGORICAL))
    for column in categorical:
        if column not in output:
            output[column] = "unknown"
        output[column] = output[column].fillna("unknown").astype(str)
    output["pid"] = output["pid"].astype(str)
    return output


def load_psychology_cohort(
    database: Path,
    player_count: int,
    player_offset: int,
) -> pd.DataFrame:
    if not database.exists():
        raise FileNotFoundError(database)
    query = f"""
    WITH eligible_players AS (
        SELECT
            pid,
            ROW_NUMBER() OVER (ORDER BY hash(pid), pid) AS player_rank
        FROM (
            SELECT DISTINCT pid
            FROM cyber_event_stream
            WHERE psychological_score IS NOT NULL
        )
    ),
    selected_players AS (
        SELECT pid, player_rank
        FROM eligible_players
        WHERE player_rank > {int(player_offset)}
          AND player_rank <= {int(player_offset + player_count)}
    ),
    source_events AS (
        SELECT
            e.*,
            p.player_rank,
            hash(
                e.pid,
                e.source_table,
                e.event_name,
                e.time,
                e.time_utc,
                e.playtime_min,
                e.task_progress,
                e.campaign_progress,
                e.current_job_name,
                e.current_game_mode,
                e.current_position,
                e.is_idle_in_game_raw,
                e.observed_psychological_score,
                e.psychological_score,
                e.psychological_dimension
            ) AS event_key
        FROM cyber_event_stream e
        INNER JOIN selected_players p USING (pid)
    ),
    ordered_events AS (
        SELECT
            *,
            LEAD(event_name) OVER event_window AS next_event_name,
            LEAD(current_job_name) OVER event_window AS next_job_name
        FROM source_events
        WINDOW event_window AS (
            PARTITION BY pid
            ORDER BY time, event_key
        )
    ),
    action_events AS (
        SELECT
            *,
            CASE
                WHEN next_event_name = 'exited_game' THEN 'quit'
                WHEN next_event_name = 'job_exited' THEN 'pause'
                WHEN next_event_name IN ('job_started', 'job_resumed')
                     AND COALESCE(next_job_name, '') <> COALESCE(current_job_name, '')
                    THEN 'switch_task'
                ELSE 'continue'
            END AS action_label
        FROM ordered_events
    ),
    historical_events AS (
        SELECT
            pid,
            event_key,
            COUNT(*) OVER (PARTITION BY pid, event_key) AS event_key_count,
            LAG(action_label, 1) OVER history_window AS action_lag_1,
            LAG(action_label, 2) OVER history_window AS action_lag_2,
            LAG(action_label, 3) OVER history_window AS action_lag_3,
            LAG(event_name, 1) OVER history_window AS event_lag_1,
            LAG(event_name, 2) OVER history_window AS event_lag_2,
            LAG(playtime_min, 1) OVER history_window AS playtime_lag_1,
            LAG(task_progress, 1) OVER history_window AS task_progress_lag_1
        FROM action_events
        WINDOW history_window AS (
            PARTITION BY pid
            ORDER BY time, event_key
        )
    ),
    survey_observations AS (
        SELECT
            e.*,
            p.player_rank,
            hash(
                e.pid,
                e.source_table,
                e.event_name,
                e.time,
                e.time_utc,
                e.playtime_min,
                e.task_progress,
                e.campaign_progress,
                e.current_job_name,
                e.current_game_mode,
                e.current_position,
                e.is_idle_in_game_raw,
                e.observed_psychological_score,
                e.psychological_score,
                e.psychological_dimension
            ) AS event_key,
            ROW_NUMBER() OVER (
                PARTITION BY e.pid, e.psychological_dimension, e.time
                ORDER BY hash(
                    e.source_table,
                    e.event_name,
                    e.time_utc,
                    e.observed_psychological_score,
                    e.current_job_name,
                    e.current_game_mode,
                    e.current_position
                )
            ) AS survey_duplicate_rank
        FROM cyber_event_stream e
        INNER JOIN selected_players p USING (pid)
        WHERE e.observed_psychological_score IS NOT NULL
    ),
    survey_deduplicated AS (
        SELECT * EXCLUDE (survey_duplicate_rank)
        FROM survey_observations
        WHERE survey_duplicate_rank = 1
    ),
    survey_sequence AS (
        SELECT
            *,
            LAG(observed_psychological_score) OVER survey_window AS previous_same_dim_score,
            LAG(time) OVER survey_window AS previous_same_dim_time,
            LEAD(observed_psychological_score) OVER survey_window AS next_score_same_dimension,
            LEAD(time) OVER survey_window AS next_survey_time_same_dimension
        FROM survey_deduplicated
        WINDOW survey_window AS (
            PARTITION BY pid, psychological_dimension
            ORDER BY time, event_key
        )
    ),
    psychology AS (
        SELECT
            *,
            next_score_same_dimension - observed_psychological_score AS score_delta,
            epoch(next_survey_time_same_dimension - time) / 3600.0
                AS hours_to_next_survey
        FROM survey_sequence
        WHERE next_survey_time_same_dimension > time
          AND next_survey_time_same_dimension
              <= time + INTERVAL '{PSYCHOLOGY_MAX_GAP_DAYS} days'
    )
    SELECT
        p.*,
        h.event_key_count,
        h.action_lag_1,
        h.action_lag_2,
        h.action_lag_3,
        h.event_lag_1,
        h.event_lag_2,
        h.playtime_lag_1,
        h.task_progress_lag_1
    FROM psychology p
    LEFT JOIN historical_events h USING (pid, event_key)
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY p.pid, p.psychological_dimension, p.time, p.event_key
        ORDER BY h.event_key_count
    ) = 1
    ORDER BY p.player_rank, p.pid, p.time, p.psychological_dimension, p.event_key
    """
    connection = duckdb.connect(str(database), read_only=True)
    try:
        frame = connection.execute(query).df()
    finally:
        connection.close()
    if frame.empty:
        raise RuntimeError("Psychology cohort query returned no rows.")
    output = prepare_common_frame(frame)
    output["previous_same_dim_time"] = pd.to_datetime(
        output["previous_same_dim_time"], errors="coerce"
    )
    output["next_survey_time_same_dimension"] = pd.to_datetime(
        output["next_survey_time_same_dimension"], errors="coerce"
    )
    output["previous_same_dim_delta"] = (
        output["psychological_score"] - output["previous_same_dim_score"]
    )
    output["time_since_previous_same_dim_hours"] = (
        output["time"] - output["previous_same_dim_time"]
    ).dt.total_seconds() / 3600.0
    output["next_score_same_dimension"] = pd.to_numeric(
        output["next_score_same_dimension"], errors="coerce"
    )
    output["score_delta"] = pd.to_numeric(output["score_delta"], errors="coerce")
    output["hours_to_next_survey"] = pd.to_numeric(
        output["hours_to_next_survey"], errors="coerce"
    )
    output = output.dropna(
        subset=[
            "pid",
            "time",
            "next_survey_time_same_dimension",
            "psychological_score",
            "observed_psychological_score",
            "next_score_same_dimension",
            "score_delta",
        ]
    ).reset_index(drop=True)
    if output.duplicated(["pid", "psychological_dimension", "time"]).any():
        raise AssertionError("Duplicate same-dimension survey origins remain after deduplication.")
    unknown_dimensions = set(output["psychological_dimension"].astype(str)) - set(
        PSYCHOLOGICAL_DIMENSIONS
    )
    if unknown_dimensions:
        raise AssertionError(f"Unexpected psychological dimensions: {sorted(unknown_dimensions)}")
    if not (
        output["next_survey_time_same_dimension"] > output["time"]
    ).all():
        raise AssertionError("Psychological targets must be strictly later than their origins.")
    if (
        output["next_survey_time_same_dimension"] - output["time"]
        > pd.Timedelta(days=PSYCHOLOGY_MAX_GAP_DAYS)
    ).any():
        raise AssertionError("Psychological target exceeds the prespecified time horizon.")
    previous_observed = output["previous_same_dim_time"].notna()
    if not (
        output.loc[previous_observed, "previous_same_dim_time"]
        < output.loc[previous_observed, "time"]
    ).all():
        raise AssertionError("A previous same-dimension score is not strictly historical.")
    if not np.allclose(
        output["psychological_score"].to_numpy(dtype=float),
        output["observed_psychological_score"].to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
    ):
        raise AssertionError("The current psychological feature is not the observed origin score.")
    expected_delta = (
        output["next_score_same_dimension"] - output["psychological_score"]
    ).to_numpy(dtype=float)
    if not np.allclose(
        output["score_delta"].to_numpy(dtype=float),
        expected_delta,
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError("Psychological change target is inconsistent with the two reports.")
    return output


def prepare_action_frame(frame: pd.DataFrame) -> pd.DataFrame:
    output = prepare_common_frame(frame)
    for column in [
        "future_task_progress_horizon",
        "future_action_2",
        "future_action_3",
        "future_action_4",
        "future_action_5",
    ]:
        if column not in output:
            output[column] = np.nan
    return output


def build_goal_proxy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    future_actions = frame[
        ["future_action_2", "future_action_3", "future_action_4", "future_action_5"]
    ]
    action_sets = [set(row.dropna().astype(str)) for _, row in future_actions.iterrows()]
    progress_gain = (
        pd.to_numeric(frame["future_task_progress_horizon"], errors="coerce")
        - pd.to_numeric(frame["task_progress"], errors="coerce")
    ).to_numpy(dtype=float)
    psychological_score = pd.to_numeric(
        frame["psychological_score"], errors="coerce"
    ).to_numpy(dtype=float)

    target = np.full(len(frame), -1, dtype=np.int64)
    masks = {
        "quit_session": np.array(["quit" in actions for actions in action_sets]),
        "explore_switch": np.array(["switch_task" in actions for actions in action_sets]),
        "take_break": np.array(["pause" in actions for actions in action_sets]),
        "restore_wellbeing": np.isfinite(psychological_score)
        & (psychological_score <= 500.0),
        "complete_task": np.isfinite(progress_gain) & (progress_gain >= 0.01),
    }
    occupied = np.zeros(len(frame), dtype=bool)
    for goal in [
        "quit_session",
        "explore_switch",
        "take_break",
        "restore_wellbeing",
        "complete_task",
    ]:
        selected = masks[goal] & ~occupied
        target[selected] = GOALS.index(goal)
        occupied |= selected
    valid = target >= 0
    counts = {goal: int(np.sum(target == index)) for index, goal in enumerate(GOALS)}
    return target, valid, counts


def make_hgb_preprocessor(
    numeric: list[str], categorical: list[str]
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median", add_indicator=True),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ordinal",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                                encoded_missing_value=-1,
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )


def hgb_categorical_indices(preprocessor: ColumnTransformer, categorical: list[str]) -> list[int]:
    numeric_width = len(preprocessor.named_transformers_["numeric"].get_feature_names_out())
    return list(range(numeric_width, numeric_width + len(categorical)))


def inverse_frequency_weights(target: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(target, minlength=n_classes).astype(float)
    class_weight = counts.sum() / np.maximum(counts, 1.0)
    class_weight = np.clip(class_weight / class_weight.mean(), 0.25, 4.0)
    return class_weight[target]


def classifier_metrics(target: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = probability.argmax(axis=1)
    try:
        auc = float(
            roc_auc_score(
                target,
                probability,
                labels=np.arange(probability.shape[1]),
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(target, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(target, prediction)),
        "macro_f1": float(
            f1_score(
                target,
                prediction,
                labels=np.arange(probability.shape[1]),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_auroc": auc,
        "nmi": float(normalized_mutual_info_score(target, prediction)),
    }


def train_frozen_encoder(
    frame: pd.DataFrame,
    target: np.ndarray,
    valid: np.ndarray,
    classes: list[str],
    seed: int,
    label: str,
) -> tuple[FrozenEncoder, dict[str, Any]]:
    rows = np.flatnonzero(valid)
    train_relative, validation_relative = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(
            frame.iloc[rows], groups=frame.iloc[rows]["pid"]
        )
    )
    train_rows = rows[train_relative]
    validation_rows = rows[validation_relative]
    features = GOAL_ENCODER_NUMERIC + GOAL_ENCODER_CATEGORICAL

    preprocessor = make_hgb_preprocessor(
        GOAL_ENCODER_NUMERIC, GOAL_ENCODER_CATEGORICAL
    )
    train_matrix = preprocessor.fit_transform(frame.iloc[train_rows][features])
    validation_matrix = preprocessor.transform(frame.iloc[validation_rows][features])
    categorical_indices = hgb_categorical_indices(
        preprocessor, GOAL_ENCODER_CATEGORICAL
    )
    model = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=10.0,
        early_stopping=False,
        categorical_features=categorical_indices,
        random_state=seed,
    )
    model.fit(
        train_matrix,
        target[train_rows],
        sample_weight=inverse_frequency_weights(target[train_rows], len(classes)),
    )
    validation_probability_raw = model.predict_proba(validation_matrix)
    validation_probability = np.zeros((len(validation_rows), len(classes)), dtype=float)
    for column, class_index in enumerate(model.classes_.astype(int)):
        validation_probability[:, class_index] = validation_probability_raw[:, column]
    metrics = classifier_metrics(target[validation_rows], validation_probability)
    metrics.update(
        {
            "phase": f"{label}_encoder_validation",
            "n_train": int(len(train_rows)),
            "n_validation": int(len(validation_rows)),
            "train_players": int(frame.iloc[train_rows]["pid"].nunique()),
            "validation_players": int(frame.iloc[validation_rows]["pid"].nunique()),
        }
    )

    final_preprocessor = make_hgb_preprocessor(
        GOAL_ENCODER_NUMERIC, GOAL_ENCODER_CATEGORICAL
    )
    final_matrix = final_preprocessor.fit_transform(frame.iloc[rows][features])
    final_model = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=10.0,
        early_stopping=False,
        categorical_features=hgb_categorical_indices(
            final_preprocessor, GOAL_ENCODER_CATEGORICAL
        ),
        random_state=seed,
    )
    final_model.fit(
        final_matrix,
        target[rows],
        sample_weight=inverse_frequency_weights(target[rows], len(classes)),
    )
    return FrozenEncoder(final_preprocessor, final_model, classes), metrics


def build_frozen_a17_encoder(
    args: argparse.Namespace,
) -> tuple[FrozenA17Encoder, dict[str, Any]]:
    canonical = ablation.load_action_sample(
        args.database,
        2000,
        2000,
        args.action_per_class,
        args.max_gap_minutes,
    )
    split = ablation.make_split(canonical, SEED)
    features = ablation.DECISION_NUMERIC + ablation.DECISION_CATEGORICAL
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
                ablation.DECISION_NUMERIC,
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
                ablation.DECISION_CATEGORICAL,
            ),
        ]
    )
    preprocessor.fit(canonical.iloc[split.train][features])
    canonical_matrix = preprocessor.transform(canonical[features]).astype(np.float32)
    canonical_bundle = ablation.build_multitask_bundle(canonical, split)
    if canonical_matrix.shape != canonical_bundle.input_matrix.shape or not np.allclose(
        canonical_matrix, canonical_bundle.input_matrix, rtol=1e-6, atol=1e-6
    ):
        raise AssertionError("Frozen A17 preprocessing differs from its training protocol.")
    checkpoint_directory = RESULTS / "goal_checkpoints"
    checkpoint_metadata = json.loads(
        (checkpoint_directory / "metadata.json").read_text(encoding="utf-8")
    )
    seeds = [int(seed) for seed in checkpoint_metadata["seeds"]]
    checkpoint_paths = [checkpoint_directory / f"Goal_{seed}.pt" for seed in seeds]
    missing = [str(path) for path in checkpoint_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing strengthened A17 checkpoints: {missing}")
    candidate = architecture.Candidate(**checkpoint_metadata["candidate"])
    encoder = FrozenA17Encoder(
        preprocessor=preprocessor,
        checkpoint_paths=checkpoint_paths,
        tree_model=joblib.load(checkpoint_directory / "tree_prior.joblib"),
        candidate=candidate,
        device=ablation.select_device(args.device),
    )
    metadata = {
        "candidate_id": candidate.candidate_id,
        "checkpoint_seeds": seeds,
        "checkpoint_count": len(seeds),
        "training_player_ranks": "2001--4000",
        "training_rows": len(canonical),
        "training_players": int(canonical["pid"].nunique()),
        "input_dimension": canonical_matrix.shape[1],
        "parameter_count": int(
            sum(
                parameter.numel()
                for parameter in architecture.TemporalIBDNetwork(
                    canonical_matrix.shape[1], len(ACTIONS), candidate
                ).parameters()
            )
        ),
        "goal_loss_multiplier": checkpoint_metadata["goal_loss_multiplier"],
        "device": str(encoder.device),
    }
    return encoder, metadata


def build_action_target(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mapping = {label: index for index, label in enumerate(ACTIONS)}
    target = frame["action"].map(mapping)
    valid = target.notna().to_numpy()
    return target.fillna(0).to_numpy(dtype=np.int64), valid


def legacy_goal_probability(frame: pd.DataFrame) -> np.ndarray:
    score = pd.to_numeric(frame["psychological_score"], errors="coerce")
    score = score.clip(SCORE_MIN, SCORE_MAX).fillna(500.0) / SCORE_MAX
    playtime = pd.to_numeric(frame["playtime_min"], errors="coerce").fillna(0.0)
    task = pd.to_numeric(frame["task_progress"], errors="coerce").clip(0, 1).fillna(0.0)
    campaign = (
        pd.to_numeric(frame["campaign_progress"], errors="coerce")
        .clip(0, 1)
        .fillna(0.0)
    )
    idle = pd.to_numeric(frame["is_idle_in_game"], errors="coerce").fillna(0.0)
    excessive = ((playtime - 60.0) / 120.0).clip(0, 1)
    severe = ((playtime - 120.0) / 120.0).clip(0, 1)
    utility = np.column_stack(
        [
            0.52 * (1.0 - task)
            + 0.18 * (1.0 - campaign)
            + 0.15 * score
            - 0.25 * excessive,
            0.45 * (1.0 - score)
            + 0.25 * excessive
            + 0.15 * idle
            + 0.15 * (1.0 - task),
            0.55 * excessive + 0.35 * (1.0 - score) + 0.10 * idle,
            0.35 * (task < 0.20).astype(float)
            + 0.25 * (1.0 - campaign)
            + 0.20 * (1.0 - idle)
            - 0.15 * excessive,
            0.45 * severe
            + 0.25 * (1.0 - score)
            + 0.15 * idle
            - 0.20 * (1.0 - task),
        ]
    )
    shifted = utility - utility.max(axis=1, keepdims=True)
    probability = np.exp(shifted)
    return probability / probability.sum(axis=1, keepdims=True)


def make_ridge_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                STATE_NUMERIC,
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
                                sparse_output=True,
                            ),
                        ),
                    ]
                ),
                STATE_CATEGORICAL,
            ),
        ]
    )


def make_learning_curve_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                LEARNING_NUMERIC,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                LEARNING_CATEGORICAL,
            ),
        ]
    )


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    mask = np.isfinite(target) & np.isfinite(prediction)
    target = target[mask]
    prediction = prediction[mask]
    if len(target) == 0:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
            "pearson_r": float("nan"),
            "spearman_r": float("nan"),
        }
    rmse = math.sqrt(mean_squared_error(target, prediction))
    pearson = (
        float(pearsonr(target, prediction).statistic)
        if len(target) >= 3 and np.std(target) > 0 and np.std(prediction) > 0
        else float("nan")
    )
    spearman = (
        float(spearmanr(target, prediction).statistic)
        if len(target) >= 3 and np.std(target) > 0 and np.std(prediction) > 0
        else float("nan")
    )
    return {
        "rmse": float(rmse),
        "mae": float(mean_absolute_error(target, prediction)),
        "r2": float(r2_score(target, prediction)),
        "pearson_r": pearson,
        "spearman_r": spearman,
    }


def tune_belief_models(
    frame: pd.DataFrame,
) -> tuple[dict[str, Any], float, list[dict[str, Any]]]:
    train_indices, validation_indices = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED).split(
            frame, groups=frame["pid"]
        )
    )
    target = frame["score_delta"].to_numpy(dtype=float)
    meaningful = np.abs(target[validation_indices]) >= MEANINGFUL_CHANGE
    features = STATE_NUMERIC + STATE_CATEGORICAL
    preprocessor = make_hgb_preprocessor(STATE_NUMERIC, STATE_CATEGORICAL)
    train_matrix = preprocessor.fit_transform(frame.iloc[train_indices][features])
    validation_matrix = preprocessor.transform(frame.iloc[validation_indices][features])
    categorical_indices = hgb_categorical_indices(preprocessor, STATE_CATEGORICAL)
    grid = [
        {
            "max_iter": 140,
            "learning_rate": 0.05,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 30,
            "l2_regularization": 10.0,
        },
        {
            "max_iter": 180,
            "learning_rate": 0.05,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 30,
            "l2_regularization": 10.0,
        },
        {
            "max_iter": 240,
            "learning_rate": 0.04,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 40,
            "l2_regularization": 20.0,
        },
        {
            "max_iter": 180,
            "learning_rate": 0.04,
            "max_leaf_nodes": 63,
            "min_samples_leaf": 40,
            "l2_regularization": 20.0,
        },
    ]
    trials: list[dict[str, Any]] = []
    for trial_index, parameters in enumerate(grid, start=1):
        started = time.perf_counter()
        model = HistGradientBoostingRegressor(
            **parameters,
            early_stopping=False,
            categorical_features=categorical_indices,
            random_state=SEED,
        )
        model.fit(train_matrix, target[train_indices])
        prediction = model.predict(validation_matrix)
        metrics = regression_metrics(target[validation_indices], prediction)
        meaningful_metrics = regression_metrics(
            target[validation_indices][meaningful], prediction[meaningful]
        )
        trials.append(
            {
                "phase": "belief_hgb_development_tuning",
                "trial": trial_index,
                **parameters,
                "validation_delta_rmse": metrics["rmse"],
                "validation_delta_mae": metrics["mae"],
                "validation_meaningful_delta_rmse": meaningful_metrics["rmse"],
                "fit_seconds": time.perf_counter() - started,
                "n_train": int(len(train_indices)),
                "n_validation": int(len(validation_indices)),
            }
        )
    selected = min(
        trials,
        key=lambda row: (
            row["validation_delta_rmse"],
            row["validation_meaningful_delta_rmse"],
            row["trial"],
        ),
    )
    hgb_parameters = {
        key: selected[key]
        for key in [
            "max_iter",
            "learning_rate",
            "max_leaf_nodes",
            "min_samples_leaf",
            "l2_regularization",
        ]
    }

    ridge_preprocessor = make_ridge_preprocessor()
    ridge_train = ridge_preprocessor.fit_transform(frame.iloc[train_indices][features])
    ridge_validation = ridge_preprocessor.transform(frame.iloc[validation_indices][features])
    ridge_trials: list[dict[str, Any]] = []
    for alpha in [1.0, 10.0, 100.0, 1000.0]:
        started = time.perf_counter()
        model = Ridge(alpha=alpha, solver="lsqr", max_iter=5000)
        model.fit(ridge_train, target[train_indices])
        prediction = model.predict(ridge_validation)
        metrics = regression_metrics(target[validation_indices], prediction)
        ridge_trials.append(
            {
                "phase": "belief_ridge_development_tuning",
                "alpha": alpha,
                "validation_delta_rmse": metrics["rmse"],
                "validation_delta_mae": metrics["mae"],
                "fit_seconds": time.perf_counter() - started,
                "n_train": int(len(train_indices)),
                "n_validation": int(len(validation_indices)),
            }
        )
    selected_ridge = min(
        ridge_trials,
        key=lambda row: (row["validation_delta_rmse"], row["alpha"]),
    )
    return hgb_parameters, float(selected_ridge["alpha"]), trials + ridge_trials


def stratified_shuffle_goal(
    frame: pd.DataFrame,
    probability: np.ndarray,
    seed: int,
) -> np.ndarray:
    output = probability.copy()
    score_bin = np.floor(
        np.clip(frame["psychological_score"].to_numpy(dtype=float), 0, 1000) / 100.0
    ).astype(int)
    strata = frame["psychological_dimension"].astype(str) + "|" + pd.Series(
        score_bin, index=frame.index
    ).astype(str)
    rng = np.random.default_rng(seed)
    for _, indices in strata.groupby(strata, sort=True).groups.items():
        rows = np.asarray(list(indices), dtype=int)
        if len(rows) > 1:
            output[rows] = probability[rng.permutation(rows)]
    return output


def build_conditioning_features(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    train_representation: np.ndarray,
    test_representation: np.ndarray,
    modulators: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a fixed low-rank Goal x state x dimension update basis."""

    selected_modulators = modulators or CONDITION_MODULATORS
    train_modulators = np.column_stack(
        [
            pd.to_numeric(train_frame[column], errors="coerce").to_numpy(dtype=float)
            for column in selected_modulators
        ]
    )
    test_modulators = np.column_stack(
        [
            pd.to_numeric(test_frame[column], errors="coerce").to_numpy(dtype=float)
            for column in selected_modulators
        ]
    )
    median = np.nanmedian(train_modulators, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    train_modulators = np.where(np.isfinite(train_modulators), train_modulators, median)
    test_modulators = np.where(np.isfinite(test_modulators), test_modulators, median)
    mean = train_modulators.mean(axis=0)
    scale = train_modulators.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    train_modulators = (train_modulators - mean) / scale
    test_modulators = (test_modulators - mean) / scale

    dimensions = PSYCHOLOGICAL_DIMENSIONS
    train_dimension = np.column_stack(
        [
            train_frame["psychological_dimension"].astype(str).eq(value).to_numpy(dtype=float)
            for value in dimensions
        ]
    )
    test_dimension = np.column_stack(
        [
            test_frame["psychological_dimension"].astype(str).eq(value).to_numpy(dtype=float)
            for value in dimensions
        ]
    )

    train_state_interaction = np.einsum(
        "ij,ik->ijk", train_representation, train_modulators
    ).reshape(len(train_frame), -1)
    test_state_interaction = np.einsum(
        "ij,ik->ijk", test_representation, test_modulators
    ).reshape(len(test_frame), -1)
    train_dimension_interaction = np.einsum(
        "ij,ik->ijk", train_representation, train_dimension
    ).reshape(len(train_frame), -1)
    test_dimension_interaction = np.einsum(
        "ij,ik->ijk", test_representation, test_dimension
    ).reshape(len(test_frame), -1)
    return (
        np.column_stack(
            [
                train_representation,
                train_state_interaction,
                train_dimension_interaction,
            ]
        ),
        np.column_stack(
            [
                test_representation,
                test_state_interaction,
                test_dimension_interaction,
            ]
        ),
    )


def fit_hgb_condition(
    train_matrix: np.ndarray,
    test_matrix: np.ndarray,
    target: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    parameters: dict[str, Any],
    categorical_indices: list[int],
    seed: int,
) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    model = HistGradientBoostingRegressor(
        **parameters,
        early_stopping=False,
        categorical_features=categorical_indices,
        random_state=seed,
    )
    model.fit(train_matrix, target[train_indices])
    prediction = model.predict(test_matrix)
    return prediction, time.perf_counter() - started


def fold_trial_row(
    fold: int,
    model: str,
    target: np.ndarray,
    prediction: np.ndarray,
    test_indices: np.ndarray,
    frame: pd.DataFrame,
    fit_seconds: float,
) -> dict[str, Any]:
    metrics = regression_metrics(target[test_indices], prediction)
    meaningful = np.abs(target[test_indices]) >= MEANINGFUL_CHANGE
    meaningful_metrics = regression_metrics(
        target[test_indices][meaningful], prediction[meaningful]
    )
    return {
        "phase": "formal_player_grouped_fold",
        "fold": fold,
        "model": model,
        "n_train": int(len(frame) - len(test_indices)),
        "n_test": int(len(test_indices)),
        "test_players": int(frame.iloc[test_indices]["pid"].nunique()),
        "delta_rmse": metrics["rmse"],
        "delta_mae": metrics["mae"],
        "meaningful_delta_rmse": meaningful_metrics["rmse"],
        "meaningful_delta_mae": meaningful_metrics["mae"],
        "fit_seconds": fit_seconds,
    }


def formal_cross_validation(
    frame: pd.DataFrame,
    goal_probability: np.ndarray,
    action_probability: np.ndarray,
    legacy_probability: np.ndarray,
    hgb_parameters: dict[str, Any],
    ridge_alpha: float,
    folds: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]], str]:
    if FORBIDDEN_BELIEF_FEATURES & set(STATE_NUMERIC + STATE_CATEGORICAL):
        raise AssertionError("A future-derived feature entered the Belief state representation.")
    target = frame["score_delta"].to_numpy(dtype=float)
    prediction_columns = {"persistence": np.zeros(len(frame), dtype=float)}
    for model in MODEL_DISPLAY:
        prediction_columns.setdefault(model, np.full(len(frame), np.nan, dtype=float))
    fold_assignment = np.full(len(frame), -1, dtype=int)
    trials: list[dict[str, Any]] = []
    groups = frame["pid"].to_numpy()
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    features = STATE_NUMERIC + STATE_CATEGORICAL

    action_entropy = -np.sum(
        action_probability * np.log(action_probability + 1e-12), axis=1, keepdims=True
    ) / math.log(action_probability.shape[1])
    action_representation = np.column_stack([action_probability, action_entropy])

    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(frame, groups=groups), start=1
    ):
        fold_assignment[test_indices] = fold
        if set(frame.iloc[train_indices]["pid"]) & set(frame.iloc[test_indices]["pid"]):
            raise AssertionError("Player leakage detected in formal fold.")
        state_preprocessor = make_hgb_preprocessor(STATE_NUMERIC, STATE_CATEGORICAL)
        train_state = state_preprocessor.fit_transform(
            frame.iloc[train_indices][features]
        )
        test_state = state_preprocessor.transform(frame.iloc[test_indices][features])
        categorical_indices = hgb_categorical_indices(
            state_preprocessor, STATE_CATEGORICAL
        )

        shuffled_train = stratified_shuffle_goal(
            frame.iloc[train_indices].reset_index(drop=True),
            goal_probability[train_indices],
            SEED + 100 * fold,
        )
        shuffled_test = stratified_shuffle_goal(
            frame.iloc[test_indices].reset_index(drop=True),
            goal_probability[test_indices],
            SEED + 100 * fold + 1,
        )
        extras = {
            "hgb_state": (None, None),
            "hgb_state_legacy_goal": (
                legacy_probability[train_indices],
                legacy_probability[test_indices],
            ),
            "hgb_state_action_representation": (
                action_representation[train_indices],
                action_representation[test_indices],
            ),
            "hgb_state_shuffled_goal": (shuffled_train, shuffled_test),
            "hgb_state_predicted_goal": (
                goal_probability[train_indices],
                goal_probability[test_indices],
            ),
        }
        for model_name, (train_extra, test_extra) in extras.items():
            train_matrix = (
                train_state
                if train_extra is None
                else np.column_stack([train_state, train_extra])
            )
            test_matrix = (
                test_state
                if test_extra is None
                else np.column_stack([test_state, test_extra])
            )
            prediction, fit_seconds = fit_hgb_condition(
                train_matrix,
                test_matrix,
                target,
                train_indices,
                test_indices,
                hgb_parameters,
                categorical_indices,
                SEED + fold,
            )
            prediction_columns[model_name][test_indices] = prediction
            trials.append(
                fold_trial_row(
                    fold,
                    model_name,
                    target,
                    prediction,
                    test_indices,
                    frame,
                    fit_seconds,
                )
            )

        ridge_preprocessor = make_ridge_preprocessor()
        ridge_train = ridge_preprocessor.fit_transform(
            frame.iloc[train_indices][features]
        )
        ridge_test = ridge_preprocessor.transform(frame.iloc[test_indices][features])
        ridge_goal_train = hstack(
            [ridge_train, csr_matrix(goal_probability[train_indices])], format="csr"
        )
        ridge_goal_test = hstack(
            [ridge_test, csr_matrix(goal_probability[test_indices])], format="csr"
        )
        train_frame = frame.iloc[train_indices].reset_index(drop=True)
        test_frame = frame.iloc[test_indices].reset_index(drop=True)
        conditioned: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for model_name, train_representation, test_representation in [
            (
                "goal_conditioned_belief",
                goal_probability[train_indices],
                goal_probability[test_indices],
            ),
            (
                "shuffled_goal_conditioned_belief",
                shuffled_train,
                shuffled_test,
            ),
            (
                "legacy_goal_conditioned_belief",
                legacy_probability[train_indices],
                legacy_probability[test_indices],
            ),
            (
                "action_conditioned_belief",
                action_representation[train_indices],
                action_representation[test_indices],
            ),
        ]:
            conditioned[model_name] = build_conditioning_features(
                train_frame,
                test_frame,
                train_representation,
                test_representation,
            )
        ridge_conditions: list[tuple[str, Any, Any]] = [
            ("ridge_state", ridge_train, ridge_test),
            (
                "ridge_state_predicted_goal",
                ridge_goal_train,
                ridge_goal_test,
            ),
        ]
        for model_name, (train_extra, test_extra) in conditioned.items():
            ridge_conditions.append(
                (
                    model_name,
                    hstack([ridge_train, csr_matrix(train_extra)], format="csr"),
                    hstack([ridge_test, csr_matrix(test_extra)], format="csr"),
                )
            )
        fold_metrics: dict[str, float] = {}
        for model_name, train_matrix, test_matrix in ridge_conditions:
            started = time.perf_counter()
            model = Ridge(alpha=ridge_alpha, solver="lsqr", max_iter=5000)
            model.fit(train_matrix, target[train_indices])
            prediction = model.predict(test_matrix)
            fit_seconds = time.perf_counter() - started
            prediction_columns[model_name][test_indices] = prediction
            trials.append(
                fold_trial_row(
                    fold,
                    model_name,
                    target,
                    prediction,
                    test_indices,
                    frame,
                    fit_seconds,
                )
            )
            fold_metrics[model_name] = trials[-1]["delta_rmse"]
        print(
            f"[formal] fold {fold}/{folds}: "
            f"HGB state={regression_metrics(target[test_indices], prediction_columns['hgb_state'][test_indices])['rmse']:.3f}, "
            f"Ridge state={fold_metrics['ridge_state']:.3f}, "
            f"conditioned Goal={fold_metrics['goal_conditioned_belief']:.3f}"
        )

    if np.any(fold_assignment < 0):
        raise AssertionError("Some formal rows did not receive an out-of-fold prediction.")
    for model, prediction in prediction_columns.items():
        if not np.isfinite(prediction).all():
            raise AssertionError(f"Non-finite OOF predictions for {model}.")

    output_columns = list(
        dict.fromkeys(
            [
                "pid",
                "player_rank",
                "time",
                "previous_same_dim_time",
                "next_survey_time_same_dimension",
                "next_score_same_dimension",
                "score_delta",
                "hours_to_next_survey",
                "observed_psychological_score",
                *STATE_NUMERIC,
                *STATE_CATEGORICAL,
            ]
        )
    )
    output = frame[output_columns].copy()
    output["fold"] = fold_assignment
    output["meaningful_change"] = np.abs(output["score_delta"]) >= MEANINGFUL_CHANGE
    output["predicted_goal_index"] = goal_probability.argmax(axis=1)
    output["predicted_goal"] = [GOALS[index] for index in output["predicted_goal_index"]]
    output["predicted_goal_confidence"] = goal_probability.max(axis=1)
    for index, goal in enumerate(GOALS):
        output[f"goal_probability_{goal}"] = goal_probability[:, index]
    for model, prediction in prediction_columns.items():
        output[f"predicted_delta_{model}"] = prediction
        output[f"predicted_level_{model}"] = np.clip(
            output["psychological_score"].to_numpy(dtype=float) + prediction,
            SCORE_MIN,
            SCORE_MAX,
        )
    split_hash = hashlib.sha256(
        pd.util.hash_pandas_object(
            output[["pid", "fold"]].drop_duplicates().sort_values("pid"), index=False
        ).to_numpy(dtype=np.uint64).tobytes()
    ).hexdigest()
    return output, trials, split_hash


def stable_player_order(players: Iterable[str], salt: str) -> list[str]:
    return sorted(
        [str(player) for player in players],
        key=lambda player: hashlib.sha256(
            f"{player}|{salt}".encode("utf-8")
        ).hexdigest(),
    )


def run_learning_curve(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    goal_probability: np.ndarray,
    ridge_alpha: float,
) -> pd.DataFrame:
    fractions = [0.01, 0.05, 0.25, 1.0]
    model_names = [
        "ridge_state",
        "shuffled_goal_conditioned_belief",
        "goal_conditioned_belief",
    ]
    target = frame["score_delta"].to_numpy(dtype=float)
    folds = sorted(predictions["fold"].unique())
    rows: list[dict[str, Any]] = []
    for fraction in fractions:
        pooled = {model: np.full(len(frame), np.nan, dtype=float) for model in model_names}
        train_player_counts: list[int] = []
        train_row_counts: list[int] = []
        for fold in folds:
            test_indices = np.flatnonzero(predictions["fold"].eq(fold))
            candidate_players = frame.loc[
                ~predictions["fold"].eq(fold), "pid"
            ].unique()
            ordered_players = stable_player_order(
                candidate_players, f"learning-curve-fold-{fold}"
            )
            selected_count = max(20, int(math.ceil(len(ordered_players) * fraction)))
            selected_players = set(ordered_players[:selected_count])
            train_indices = np.flatnonzero(
                ~predictions["fold"].eq(fold) & frame["pid"].isin(selected_players)
            )
            train_player_counts.append(len(selected_players))
            train_row_counts.append(len(train_indices))
            preprocessor = make_learning_curve_preprocessor()
            train_matrix = preprocessor.fit_transform(
                frame.iloc[train_indices][LEARNING_NUMERIC + LEARNING_CATEGORICAL]
            )
            test_matrix = preprocessor.transform(
                frame.iloc[test_indices][LEARNING_NUMERIC + LEARNING_CATEGORICAL]
            )
            train_frame = frame.iloc[train_indices].reset_index(drop=True)
            test_frame = frame.iloc[test_indices].reset_index(drop=True)
            shuffled_train = stratified_shuffle_goal(
                train_frame,
                goal_probability[train_indices],
                SEED + int(fold) * 1000 + int(fraction * 10000),
            )
            shuffled_test = stratified_shuffle_goal(
                test_frame,
                goal_probability[test_indices],
                SEED + int(fold) * 1000 + int(fraction * 10000) + 1,
            )
            goal_extra = build_conditioning_features(
                train_frame,
                test_frame,
                goal_probability[train_indices],
                goal_probability[test_indices],
                modulators=LEARNING_NUMERIC,
            )
            shuffled_extra = build_conditioning_features(
                train_frame,
                test_frame,
                shuffled_train,
                shuffled_test,
                modulators=LEARNING_NUMERIC,
            )
            matrices = {
                "ridge_state": (train_matrix, test_matrix),
                "goal_conditioned_belief": (
                    hstack(
                        [train_matrix, csr_matrix(goal_extra[0])], format="csr"
                    ),
                    hstack(
                        [test_matrix, csr_matrix(goal_extra[1])], format="csr"
                    ),
                ),
                "shuffled_goal_conditioned_belief": (
                    hstack(
                        [train_matrix, csr_matrix(shuffled_extra[0])], format="csr"
                    ),
                    hstack(
                        [test_matrix, csr_matrix(shuffled_extra[1])], format="csr"
                    ),
                ),
            }
            for model, (train_design, test_design) in matrices.items():
                estimator = Ridge(alpha=ridge_alpha, solver="lsqr", max_iter=5000)
                estimator.fit(train_design, target[train_indices])
                pooled[model][test_indices] = estimator.predict(test_design)

            for model in model_names:
                fold_metrics = regression_metrics(
                    target[test_indices], pooled[model][test_indices]
                )
                meaningful = np.abs(target[test_indices]) >= MEANINGFUL_CHANGE
                meaningful_metrics = regression_metrics(
                    target[test_indices][meaningful],
                    pooled[model][test_indices][meaningful],
                )
                rows.append(
                    {
                        "summary": "fold",
                        "training_fraction": fraction,
                        "training_percent": 100.0 * fraction,
                        "fold": int(fold),
                        "model": model,
                        "model_display": MODEL_DISPLAY[model],
                        "n_train": int(len(train_indices)),
                        "train_players": int(len(selected_players)),
                        "n_test": int(len(test_indices)),
                        "test_players": int(frame.iloc[test_indices]["pid"].nunique()),
                        "rmse": fold_metrics["rmse"],
                        "mae": fold_metrics["mae"],
                        "meaningful_rmse": meaningful_metrics["rmse"],
                    }
                )
        for model in model_names:
            if not np.isfinite(pooled[model]).all():
                raise AssertionError(
                    f"Learning curve produced incomplete predictions for {model}."
                )
            metrics = regression_metrics(target, pooled[model])
            meaningful = np.abs(target) >= MEANINGFUL_CHANGE
            meaningful_metrics = regression_metrics(
                target[meaningful], pooled[model][meaningful]
            )
            rows.append(
                {
                    "summary": "pooled",
                    "training_fraction": fraction,
                    "training_percent": 100.0 * fraction,
                    "fold": 0,
                    "model": model,
                    "model_display": MODEL_DISPLAY[model],
                    "n_train": int(round(np.mean(train_row_counts))),
                    "train_players": int(round(np.mean(train_player_counts))),
                    "n_test": int(len(frame)),
                    "test_players": int(frame["pid"].nunique()),
                    "rmse": metrics["rmse"],
                    "mae": metrics["mae"],
                    "meaningful_rmse": meaningful_metrics["rmse"],
                }
            )
        print(
            f"[learning] {fraction:.0%} players: "
            f"state={rows[-3]['rmse']:.3f}, shuffled={rows[-2]['rmse']:.3f}, "
            f"Goal={rows[-1]['rmse']:.3f}"
        )
    return pd.DataFrame(rows)


def run_goal_permutation_test(
    frame: pd.DataFrame,
    predictions: pd.DataFrame,
    goal_probability: np.ndarray,
    ridge_alpha: float,
    repetitions: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if repetitions < 1:
        raise ValueError("Goal permutations must be positive.")
    target = frame["score_delta"].to_numpy(dtype=float)
    meaningful = np.abs(target) >= MEANINGFUL_CHANGE
    all_sse = np.zeros(repetitions, dtype=float)
    meaningful_sse = np.zeros(repetitions, dtype=float)
    for fold in sorted(predictions["fold"].unique()):
        train_indices = np.flatnonzero(~predictions["fold"].eq(fold))
        test_indices = np.flatnonzero(predictions["fold"].eq(fold))
        preprocessor = make_ridge_preprocessor()
        train_matrix = preprocessor.fit_transform(
            frame.iloc[train_indices][STATE_NUMERIC + STATE_CATEGORICAL]
        )
        test_matrix = preprocessor.transform(
            frame.iloc[test_indices][STATE_NUMERIC + STATE_CATEGORICAL]
        )
        train_frame = frame.iloc[train_indices].reset_index(drop=True)
        test_frame = frame.iloc[test_indices].reset_index(drop=True)
        fold_meaningful = meaningful[test_indices]
        for permutation in range(repetitions):
            seed = SEED + 50000 + 1000 * permutation + int(fold) * 10
            shuffled_train = stratified_shuffle_goal(
                train_frame, goal_probability[train_indices], seed
            )
            shuffled_test = stratified_shuffle_goal(
                test_frame, goal_probability[test_indices], seed + 1
            )
            train_extra, test_extra = build_conditioning_features(
                train_frame,
                test_frame,
                shuffled_train,
                shuffled_test,
            )
            train_design = hstack(
                [train_matrix, csr_matrix(train_extra)], format="csr"
            )
            test_design = hstack(
                [test_matrix, csr_matrix(test_extra)], format="csr"
            )
            estimator = Ridge(alpha=ridge_alpha, solver="lsqr", max_iter=5000)
            estimator.fit(train_design, target[train_indices])
            prediction = estimator.predict(test_design)
            error = target[test_indices] - prediction
            all_sse[permutation] += float(np.sum(error**2))
            meaningful_sse[permutation] += float(
                np.sum(error[fold_meaningful] ** 2)
            )
        print(
            f"[permutation] fold {int(fold)}/{int(predictions['fold'].max())} "
            f"completed ({repetitions} shuffles)"
        )

    permutation_rmse = np.sqrt(all_sse / len(frame))
    meaningful_rmse = np.sqrt(meaningful_sse / int(meaningful.sum()))
    observed_goal_rmse = math.sqrt(
        mean_squared_error(
            target,
            predictions["predicted_delta_goal_conditioned_belief"].to_numpy(dtype=float),
        )
    )
    observed_meaningful_rmse = math.sqrt(
        mean_squared_error(
            target[meaningful],
            predictions.loc[
                meaningful, "predicted_delta_goal_conditioned_belief"
            ].to_numpy(dtype=float),
        )
    )
    state_rmse = math.sqrt(
        mean_squared_error(
            target,
            predictions["predicted_delta_ridge_state"].to_numpy(dtype=float),
        )
    )
    output = pd.DataFrame(
        {
            "permutation": np.arange(1, repetitions + 1),
            "rmse": permutation_rmse,
            "meaningful_rmse": meaningful_rmse,
            "observed_goal_rmse": observed_goal_rmse,
            "observed_goal_meaningful_rmse": observed_meaningful_rmse,
            "state_rmse": state_rmse,
            "improvement_vs_state": state_rmse - permutation_rmse,
            "beats_or_matches_observed_goal": permutation_rmse
            <= observed_goal_rmse,
            "meaningful_beats_or_matches_observed_goal": meaningful_rmse
            <= observed_meaningful_rmse,
        }
    )
    summary = {
        "repetitions": int(repetitions),
        "observed_goal_rmse": observed_goal_rmse,
        "observed_goal_meaningful_rmse": observed_meaningful_rmse,
        "permutation_rmse_mean": float(permutation_rmse.mean()),
        "permutation_rmse_std": float(permutation_rmse.std(ddof=1))
        if repetitions > 1
        else 0.0,
        "permutation_rmse_min": float(permutation_rmse.min()),
        "permutation_rmse_max": float(permutation_rmse.max()),
        "permutation_p_superiority": float(
            (np.sum(permutation_rmse <= observed_goal_rmse) + 1.0)
            / (repetitions + 1.0)
        ),
        "meaningful_permutation_p_superiority": float(
            (np.sum(meaningful_rmse <= observed_meaningful_rmse) + 1.0)
            / (repetitions + 1.0)
        ),
        "goal_better_than_shuffle_count": int(
            np.sum(observed_goal_rmse < permutation_rmse)
        ),
    }
    return output, summary


def safe_direction(delta: np.ndarray) -> np.ndarray:
    delta = np.asarray(delta, dtype=float)
    return np.where(
        delta <= -MEANINGFUL_CHANGE,
        -1,
        np.where(delta >= MEANINGFUL_CHANGE, 1, 0),
    )


def direction_balanced_accuracy(target: np.ndarray, prediction: np.ndarray) -> float:
    recalls: list[float] = []
    for label in [-1, 0, 1]:
        selected = target == label
        if np.any(selected):
            recalls.append(float(np.mean(prediction[selected] == label)))
    return float(np.mean(recalls)) if recalls else float("nan")


def evaluation_strata(predictions: pd.DataFrame) -> list[tuple[str, str, np.ndarray]]:
    strata: list[tuple[str, str, np.ndarray]] = [
        ("overall", "all", np.ones(len(predictions), dtype=bool)),
        (
            "subset",
            "meaningful_change",
            predictions["meaningful_change"].to_numpy(dtype=bool),
        ),
    ]
    for dimension in sorted(predictions["psychological_dimension"].unique()):
        strata.append(
            (
                "dimension",
                str(dimension),
                predictions["psychological_dimension"].eq(dimension).to_numpy(),
            )
        )
    horizon = predictions["hours_to_next_survey"].to_numpy(dtype=float)
    strata.extend(
        [
            ("horizon", "same_or_within_1h", np.isfinite(horizon) & (horizon <= 1.0)),
            (
                "horizon",
                "over_1h_to_24h",
                np.isfinite(horizon) & (horizon > 1.0) & (horizon <= 24.0),
            ),
            ("horizon", "over_24h", np.isfinite(horizon) & (horizon > 24.0)),
        ]
    )
    for goal in GOALS:
        strata.append(
            (
                "predicted_goal",
                goal,
                predictions["predicted_goal"].eq(goal).to_numpy(),
            )
        )
    return strata


def summarize_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    models = list(MODEL_DISPLAY)
    rows: list[dict[str, Any]] = []
    current = predictions["psychological_score"].to_numpy(dtype=float)
    target_delta = predictions["score_delta"].to_numpy(dtype=float)
    target_level = predictions["next_score_same_dimension"].to_numpy(dtype=float)
    true_direction = safe_direction(target_delta)
    for stratum_type, stratum, mask in evaluation_strata(predictions):
        if int(mask.sum()) < 3:
            continue
        persistence_delta_mse = mean_squared_error(
            target_delta[mask], np.zeros(mask.sum(), dtype=float)
        )
        persistence_level_mse = mean_squared_error(target_level[mask], current[mask])
        for model in models:
            predicted_delta = predictions[f"predicted_delta_{model}"].to_numpy(dtype=float)
            predicted_level = predictions[f"predicted_level_{model}"].to_numpy(dtype=float)
            for outcome, target, prediction, baseline_mse in [
                ("change", target_delta, predicted_delta, persistence_delta_mse),
                ("next_level", target_level, predicted_level, persistence_level_mse),
            ]:
                metrics = regression_metrics(target[mask], prediction[mask])
                mse = metrics["rmse"] ** 2
                rows.append(
                    {
                        "outcome": outcome,
                        "stratum_type": stratum_type,
                        "stratum": stratum,
                        "model": model,
                        "model_display": MODEL_DISPLAY[model],
                        "n": int(mask.sum()),
                        "n_players": int(predictions.loc[mask, "pid"].nunique()),
                        **metrics,
                        "persistence_skill": float(1.0 - mse / baseline_mse)
                        if baseline_mse > 0
                        else float("nan"),
                        "accuracy": float("nan"),
                        "balanced_accuracy": float("nan"),
                        "macro_f1": float("nan"),
                    }
                )
            predicted_direction = safe_direction(predicted_delta)
            rows.append(
                {
                    "outcome": "direction",
                    "stratum_type": stratum_type,
                    "stratum": stratum,
                    "model": model,
                    "model_display": MODEL_DISPLAY[model],
                    "n": int(mask.sum()),
                    "n_players": int(predictions.loc[mask, "pid"].nunique()),
                    "rmse": float("nan"),
                    "mae": float("nan"),
                    "r2": float("nan"),
                    "pearson_r": float("nan"),
                    "spearman_r": float("nan"),
                    "persistence_skill": float("nan"),
                    "accuracy": float(
                        accuracy_score(true_direction[mask], predicted_direction[mask])
                    ),
                    "balanced_accuracy": direction_balanced_accuracy(
                        true_direction[mask], predicted_direction[mask]
                    ),
                    "macro_f1": float(
                        f1_score(
                            true_direction[mask],
                            predicted_direction[mask],
                            labels=[-1, 0, 1],
                            average="macro",
                            zero_division=0,
                        )
                    ),
                }
            )
    return pd.DataFrame(rows)


def cluster_bootstrap_rmse_difference(
    predictions: pd.DataFrame,
    model: str,
    comparator: str,
    mask: np.ndarray,
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    selected = predictions.loc[mask, ["pid", "score_delta"]].copy()
    selected["model_error_sq"] = (
        selected["score_delta"].to_numpy(dtype=float)
        - predictions.loc[mask, f"predicted_delta_{model}"].to_numpy(dtype=float)
    ) ** 2
    selected["comparator_error_sq"] = (
        selected["score_delta"].to_numpy(dtype=float)
        - predictions.loc[mask, f"predicted_delta_{comparator}"].to_numpy(dtype=float)
    ) ** 2
    grouped = selected.groupby("pid", sort=True).agg(
        n=("score_delta", "size"),
        model_sse=("model_error_sq", "sum"),
        comparator_sse=("comparator_error_sq", "sum"),
    )
    count = grouped["n"].to_numpy(dtype=float)
    model_sse = grouped["model_sse"].to_numpy(dtype=float)
    comparator_sse = grouped["comparator_sse"].to_numpy(dtype=float)
    estimate_model = math.sqrt(model_sse.sum() / count.sum())
    estimate_comparator = math.sqrt(comparator_sse.sum() / count.sum())
    estimate = estimate_model - estimate_comparator
    rng = np.random.default_rng(seed)
    differences: list[np.ndarray] = []
    chunk = 100
    for start in range(0, repetitions, chunk):
        size = min(chunk, repetitions - start)
        draw = rng.integers(0, len(grouped), size=(size, len(grouped)))
        denominator = count[draw].sum(axis=1)
        model_rmse = np.sqrt(model_sse[draw].sum(axis=1) / denominator)
        comparator_rmse = np.sqrt(comparator_sse[draw].sum(axis=1) / denominator)
        differences.append(model_rmse - comparator_rmse)
    bootstrap = np.concatenate(differences)
    p_superiority = (np.sum(bootstrap >= 0.0) + 1.0) / (len(bootstrap) + 1.0)
    p_two_sided = min(
        1.0,
        2.0
        * min(
            (np.sum(bootstrap >= 0.0) + 1.0) / (len(bootstrap) + 1.0),
            (np.sum(bootstrap <= 0.0) + 1.0) / (len(bootstrap) + 1.0),
        ),
    )
    return {
        "model_rmse": estimate_model,
        "comparator_rmse": estimate_comparator,
        "estimate_rmse_difference": estimate,
        "relative_improvement_pct": 100.0
        * (estimate_comparator - estimate_model)
        / estimate_comparator,
        "ci_low": float(np.quantile(bootstrap, 0.025)),
        "ci_high": float(np.quantile(bootstrap, 0.975)),
        "bootstrap_p_superiority": float(p_superiority),
        "bootstrap_p_two_sided": float(p_two_sided),
        "n": int(count.sum()),
        "n_players": int(len(grouped)),
    }


def paired_player_sign_flip(
    predictions: pd.DataFrame,
    model: str,
    comparator: str,
    mask: np.ndarray,
    repetitions: int,
    seed: int,
) -> tuple[float, int]:
    selected = predictions.loc[mask, ["pid", "score_delta"]].copy()
    selected["model_sq"] = (
        selected["score_delta"].to_numpy(dtype=float)
        - predictions.loc[mask, f"predicted_delta_{model}"].to_numpy(dtype=float)
    ) ** 2
    selected["comparator_sq"] = (
        selected["score_delta"].to_numpy(dtype=float)
        - predictions.loc[mask, f"predicted_delta_{comparator}"].to_numpy(dtype=float)
    ) ** 2
    player = selected.groupby("pid", sort=True)[["model_sq", "comparator_sq"]].mean()
    difference = player["model_sq"].to_numpy() - player["comparator_sq"].to_numpy()
    observed = float(np.mean(difference))
    rng = np.random.default_rng(seed)
    more_extreme = 0
    generated = 0
    chunk = 1000
    for start in range(0, repetitions, chunk):
        size = min(chunk, repetitions - start)
        signs = rng.choice([-1.0, 1.0], size=(size, len(difference)))
        null = np.mean(signs * difference, axis=1)
        more_extreme += int(np.sum(null <= observed))
        generated += size
    return float((more_extreme + 1.0) / (generated + 1.0)), int(len(player))


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, values[index] * (total - rank))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def formal_comparisons(
    predictions: pd.DataFrame,
    repetitions: int,
    sign_flip_repetitions: int,
) -> pd.DataFrame:
    comparison_families = [
        (
            "explicit_goal_conditioning",
            "goal_conditioned_belief",
            [
                "ridge_state",
                "shuffled_goal_conditioned_belief",
                "legacy_goal_conditioned_belief",
                "action_conditioned_belief",
                "hgb_state",
            ],
        ),
        (
            "direct_hgb_concatenation",
            "hgb_state_predicted_goal",
            ["hgb_state", "hgb_state_shuffled_goal"],
        ),
    ]
    endpoints = [
        ("all_change_rmse", np.ones(len(predictions), dtype=bool)),
        (
            "meaningful_change_rmse",
            predictions["meaningful_change"].to_numpy(dtype=bool),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for endpoint_index, (endpoint, mask) in enumerate(endpoints):
        comparison_index = 0
        for family, model, comparators in comparison_families:
            for comparator in comparators:
                statistics = cluster_bootstrap_rmse_difference(
                    predictions,
                    model,
                    comparator,
                    mask,
                    repetitions,
                    SEED + endpoint_index * 100 + comparison_index,
                )
                sign_flip_p, sign_flip_players = paired_player_sign_flip(
                    predictions,
                    model,
                    comparator,
                    mask,
                    sign_flip_repetitions,
                    SEED + 1000 + endpoint_index * 100 + comparison_index,
                )
                rows.append(
                    {
                        "comparison_family": family,
                        "endpoint": endpoint,
                        "model": model,
                        "comparator": comparator,
                        "model_display": MODEL_DISPLAY[model],
                        "comparator_display": MODEL_DISPLAY[comparator],
                        **statistics,
                        "player_sign_flip_p_superiority": sign_flip_p,
                        "sign_flip_players": sign_flip_players,
                    }
                )
                comparison_index += 1
    output = pd.DataFrame(rows)
    output["holm_adjusted_bootstrap_p_superiority"] = np.nan
    for endpoint in output["endpoint"].unique():
        for family in output["comparison_family"].unique():
            selected = output["endpoint"].eq(endpoint) & output[
                "comparison_family"
            ].eq(family)
            output.loc[selected, "holm_adjusted_bootstrap_p_superiority"] = (
                holm_adjust(output.loc[selected, "bootstrap_p_superiority"])
            )
    return output


def select_cases(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    truth = frame["score_delta"].to_numpy(dtype=float)
    state_error = np.abs(
        truth - frame["predicted_delta_ridge_state"].to_numpy(dtype=float)
    )
    goal_error = np.abs(
        truth - frame["predicted_delta_goal_conditioned_belief"].to_numpy(dtype=float)
    )
    frame["absolute_error_reduction"] = state_error - goal_error
    frame["state_absolute_error"] = state_error
    frame["goal_absolute_error"] = goal_error
    frame["pid_hash"] = frame["pid"].map(
        lambda value: hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:12]
    )
    selected_rows: list[pd.DataFrame] = []
    for goal in GOALS:
        candidates = frame[frame["predicted_goal"].eq(goal)]
        if candidates.empty:
            continue
        best = candidates.nlargest(min(2, len(candidates)), "absolute_error_reduction").copy()
        best["selection"] = "largest_improvement"
        worst = candidates.nsmallest(min(2, len(candidates)), "absolute_error_reduction").copy()
        worst["selection"] = "largest_deterioration"
        selected_rows.extend([best, worst])
    output = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    if output.empty:
        return output
    columns = [
        "selection",
        "pid_hash",
        "time",
        "psychological_dimension",
        "psychological_score",
        "next_score_same_dimension",
        "score_delta",
        "hours_to_next_survey",
        "predicted_goal",
        "predicted_goal_confidence",
        "predicted_delta_ridge_state",
        "predicted_delta_goal_conditioned_belief",
        "state_absolute_error",
        "goal_absolute_error",
        "absolute_error_reduction",
    ]
    return output[columns].sort_values(
        ["predicted_goal", "selection", "absolute_error_reduction"],
        ascending=[True, True, False],
    )


def save_predictions_parquet(frame: pd.DataFrame, path: Path) -> None:
    connection = duckdb.connect()
    try:
        connection.register("belief_predictions", frame)
        safe_path = str(path).replace("'", "''")
        connection.execute(
            f"COPY belief_predictions TO '{safe_path}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        connection.close()


def metric_value(
    results: pd.DataFrame,
    model: str,
    outcome: str,
    stratum_type: str = "overall",
    stratum: str = "all",
    metric: str = "rmse",
) -> float:
    selected = results[
        results["model"].eq(model)
        & results["outcome"].eq(outcome)
        & results["stratum_type"].eq(stratum_type)
        & results["stratum"].eq(stratum)
    ]
    return float(selected.iloc[0][metric]) if len(selected) == 1 else float("nan")


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7.0,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_validation_figure(
    results: pd.DataFrame,
    comparisons: pd.DataFrame,
    learning_curve: pd.DataFrame,
) -> None:
    configure_plotting()
    palette = {
        "persistence": "#8A8F98",
        "ridge_state": "#7E9EB3",
        "hgb_state": "#557A95",
        "goal_conditioned_belief": "#2F7D69",
        "shuffled_goal_conditioned_belief": "#B8B1A7",
        "legacy_goal_conditioned_belief": "#C4A46B",
        "action_conditioned_belief": "#9C88A5",
        "hgb_state_predicted_goal": "#6E927F",
    }
    models = [
        "persistence",
        "ridge_state",
        "shuffled_goal_conditioned_belief",
        "action_conditioned_belief",
        "goal_conditioned_belief",
        "hgb_state",
        "hgb_state_predicted_goal",
    ]
    short_labels = {
        "persistence": "Persistence",
        "ridge_state": "Ridge state",
        "shuffled_goal_conditioned_belief": "Shuffled condition",
        "legacy_goal_conditioned_belief": "Legacy condition",
        "action_conditioned_belief": "Action condition",
        "goal_conditioned_belief": "Goal condition",
        "hgb_state": "HGB state",
        "hgb_state_predicted_goal": "HGB + Goal",
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3))
    ax = axes[0, 0]
    values = [metric_value(results, model, "next_level") for model in models]
    y = np.arange(len(models))
    ax.barh(y, values, color=[palette[model] for model in models], height=0.68)
    ax.set_yticks(y, [short_labels[model] for model in models])
    ax.invert_yaxis()
    ax.set_xlabel("Next-level RMSE")
    ax.set_title("a  Absolute-level tracking", loc="left", fontweight="bold")
    for row, value in enumerate(values):
        ax.text(value + 0.3, row, f"{value:.2f}", va="center", fontsize=6.2)

    ax = axes[0, 1]
    x = np.arange(len(models))
    all_values = [metric_value(results, model, "change") for model in models]
    meaningful_values = [
        metric_value(
            results,
            model,
            "change",
            stratum_type="subset",
            stratum="meaningful_change",
        )
        for model in models
    ]
    width = 0.37
    ax.bar(
        x - width / 2,
        all_values,
        width,
        color=[palette[model] for model in models],
        label="All transitions",
    )
    ax.bar(
        x + width / 2,
        meaningful_values,
        width,
        color=[palette[model] for model in models],
        alpha=0.42,
        hatch="///",
        label=f"|change| >= {MEANINGFUL_CHANGE:.0f}",
    )
    ax.set_xticks(x, [short_labels[model] for model in models], rotation=35, ha="right")
    ax.set_ylabel("Change RMSE")
    ax.set_title("b  Belief-update prediction", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.2)

    ax = axes[1, 0]
    selected = comparisons[
        comparisons["comparison_family"].eq("explicit_goal_conditioning")
    ].copy()
    endpoint_order = ["all_change_rmse", "meaningful_change_rmse"]
    comparator_order = [
        "ridge_state",
        "shuffled_goal_conditioned_belief",
        "legacy_goal_conditioned_belief",
        "action_conditioned_belief",
        "hgb_state",
    ]
    offsets = {"all_change_rmse": -0.12, "meaningful_change_rmse": 0.12}
    markers = {"all_change_rmse": "o", "meaningful_change_rmse": "s"}
    for endpoint in endpoint_order:
        rows = selected[selected["endpoint"].eq(endpoint)].set_index("comparator")
        ypos = np.arange(len(comparator_order)) + offsets[endpoint]
        estimate = rows.loc[comparator_order, "estimate_rmse_difference"].to_numpy()
        low = rows.loc[comparator_order, "ci_low"].to_numpy()
        high = rows.loc[comparator_order, "ci_high"].to_numpy()
        ax.errorbar(
            estimate,
            ypos,
            xerr=np.vstack([estimate - low, high - estimate]),
            fmt=markers[endpoint],
            color="#2F7D69" if endpoint == "all_change_rmse" else "#B45F4D",
            capsize=2,
            lw=1.0,
            ms=4,
            label="All" if endpoint == "all_change_rmse" else "Meaningful",
        )
    ax.axvline(0, color="#5E6368", lw=0.8, ls="--")
    ax.set_yticks(
        np.arange(len(comparator_order)),
        [f"vs {short_labels[item]}" for item in comparator_order],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Goal-conditioned - comparator RMSE (95% player CI)")
    ax.set_title("c  Incremental Goal effect", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.2)

    ax = axes[1, 1]
    pooled = learning_curve[learning_curve["summary"].eq("pooled")]
    curve_models = [
        "ridge_state",
        "shuffled_goal_conditioned_belief",
        "goal_conditioned_belief",
    ]
    curve_labels = {
        "ridge_state": "State only",
        "shuffled_goal_conditioned_belief": "Shuffled Goal",
        "goal_conditioned_belief": "Predicted Goal",
    }
    markers = {
        "ridge_state": "o",
        "shuffled_goal_conditioned_belief": "s",
        "goal_conditioned_belief": "D",
    }
    for model in curve_models:
        values = pooled[pooled["model"].eq(model)].sort_values("training_percent")
        ax.plot(
            values["training_percent"],
            values["rmse"],
            marker=markers[model],
            ms=4,
            lw=1.2,
            color=palette[model],
            label=curve_labels[model],
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 25, 100], ["1", "5", "25", "100"])
    ax.set_xlabel("Available training players (%)")
    ax.set_ylabel("Change RMSE")
    ax.set_title("d  Cross-task sample efficiency", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.2)

    fig.subplots_adjust(left=0.16, right=0.985, top=0.965, bottom=0.13, wspace=0.42, hspace=0.55)
    fig.savefig(OUTPUTS["png"], dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUTS["svg"], bbox_inches="tight", facecolor="white")
    plt.close(fig)


def report_lines(
    metadata: dict[str, Any],
    results: pd.DataFrame,
    comparisons: pd.DataFrame,
    learning_curve: pd.DataFrame,
) -> list[str]:
    goal_model = "goal_conditioned_belief"
    state_model = "ridge_state"
    hgb_model = "hgb_state"
    direct_hgb_goal = "hgb_state_predicted_goal"
    persistence_rmse = metric_value(results, "persistence", "change")
    ridge_rmse = metric_value(results, "ridge_state", "change")
    hgb_rmse = metric_value(results, hgb_model, "change")
    direct_hgb_goal_rmse = metric_value(results, direct_hgb_goal, "change")
    goal_rmse = metric_value(results, goal_model, "change")
    meaningful_state = metric_value(
        results,
        state_model,
        "change",
        "subset",
        "meaningful_change",
    )
    meaningful_goal = metric_value(
        results,
        goal_model,
        "change",
        "subset",
        "meaningful_change",
    )
    level_persistence = metric_value(results, "persistence", "next_level")
    level_goal = metric_value(results, goal_model, "next_level")

    def comparison_row(model: str, comparator: str, endpoint: str) -> pd.Series:
        return comparisons[
            comparisons["model"].eq(model)
            & comparisons["comparator"].eq(comparator)
            & comparisons["endpoint"].eq(endpoint)
        ].iloc[0]

    goal_vs_state = comparison_row(goal_model, state_model, "all_change_rmse")
    goal_vs_shuffle = comparison_row(
        goal_model, "shuffled_goal_conditioned_belief", "all_change_rmse"
    )
    goal_vs_action = comparison_row(
        goal_model, "action_conditioned_belief", "all_change_rmse"
    )
    goal_vs_legacy = comparison_row(
        goal_model, "legacy_goal_conditioned_belief", "all_change_rmse"
    )
    meaningful_vs_state = comparison_row(
        goal_model, state_model, "meaningful_change_rmse"
    )
    direct_hgb = comparison_row(
        direct_hgb_goal, hgb_model, "all_change_rmse"
    )
    supported = bool(
        goal_vs_state["ci_high"] < 0
        and metadata["goal_permutations"]["permutation_p_superiority"] < 0.05
        and goal_rmse < ridge_rmse
    )
    interpretation = (
        "The formal evidence supports a narrow mechanism claim: a frozen, behavior-grounded Goal "
        "representation improves out-of-player Belief-update prediction when it explicitly modulates "
        "state and psychological-dimension slopes."
        if supported
        else "The formal evidence does not support an incremental Goal-conditioned Belief claim; "
        "the Belief Mapping contribution should be scoped to state-based psychological forecasting."
    )

    def learning_value(fraction: float, model: str, metric: str = "rmse") -> float:
        selected = learning_curve[
            learning_curve["summary"].eq("pooled")
            & np.isclose(learning_curve["training_fraction"], fraction)
            & learning_curve["model"].eq(model)
        ]
        return float(selected.iloc[0][metric])

    dimension_rows = results[
        results["outcome"].eq("change")
        & results["stratum_type"].eq("dimension")
        & results["model"].isin([state_model, goal_model])
    ].pivot(index="stratum", columns="model", values="rmse")
    dimension_wins = int(
        np.sum(dimension_rows[goal_model] < dimension_rows[state_model])
    )

    return [
        "# Goal-conditioned Belief Mapping validation",
        "",
        "## Formal conclusion",
        "",
        interpretation,
        "",
        "The endpoint distinction is essential. Next-level correlation mainly measures persistence "
        "of self-reports; the primary mechanistic endpoint here is the change from the current report "
        "to the next same-dimension report.",
        "",
        "## Main results",
        "",
        f"- Formal cohort: {metadata['formal_rows']:,} transitions from "
        f"{metadata['formal_players']:,} players; each row has exactly one player-grouped "
        "out-of-fold prediction.",
        f"- Change RMSE: Persistence {persistence_rmse:.3f}, Ridge state {ridge_rmse:.3f}, "
        f"explicit Goal-conditioned Belief {goal_rmse:.3f}, HGB state {hgb_rmse:.3f}, "
        f"and direct HGB + Goal {direct_hgb_goal_rmse:.3f}.",
        f"- Meaningful-change RMSE (absolute change >= {MEANINGFUL_CHANGE:.0f}): "
        f"Ridge state {meaningful_state:.3f}, explicit Goal-conditioned Belief "
        f"{meaningful_goal:.3f}.",
        f"- Next-level RMSE: Persistence {level_persistence:.3f}, explicit Goal-conditioned Belief "
        f"{level_goal:.3f}. Level correlation is reported only as a secondary tracking metric.",
        f"- Explicit Goal conditioning vs the same Ridge state backbone, all-change RMSE difference: "
        f"{goal_vs_state['estimate_rmse_difference']:.3f} "
        f"(95% player-cluster CI {goal_vs_state['ci_low']:.3f} to "
        f"{goal_vs_state['ci_high']:.3f}; one-sided bootstrap "
        f"p={goal_vs_state['bootstrap_p_superiority']:.4f}).",
        f"- Explicit Goal conditioning vs capacity-matched shuffled Goal, all-change RMSE difference: "
        f"{goal_vs_shuffle['estimate_rmse_difference']:.3f} "
        f"(95% player-cluster CI {goal_vs_shuffle['ci_low']:.3f} to "
        f"{goal_vs_shuffle['ci_high']:.3f}; one-sided bootstrap "
        f"p={goal_vs_shuffle['bootstrap_p_superiority']:.4f}).",
        f"- Across {metadata['goal_permutations']['repetitions']} independent, capacity-matched "
        f"Goal shuffles, the observed Goal model was better than "
        f"{metadata['goal_permutations']['goal_better_than_shuffle_count']}/"
        f"{metadata['goal_permutations']['repetitions']}; shuffled RMSE mean "
        f"{metadata['goal_permutations']['permutation_rmse_mean']:.3f} (SD "
        f"{metadata['goal_permutations']['permutation_rmse_std']:.3f}, range "
        f"{metadata['goal_permutations']['permutation_rmse_min']:.3f}--"
        f"{metadata['goal_permutations']['permutation_rmse_max']:.3f}), permutation "
        f"p={metadata['goal_permutations']['permutation_p_superiority']:.4f}.",
        f"- The Goal-conditioned model improves on Ridge state in {dimension_wins}/"
        f"{len(dimension_rows)} psychological dimensions (descriptive stratified analysis).",
        f"- Explicit Goal conditioning vs Ridge state, meaningful-change RMSE difference: "
        f"{meaningful_vs_state['estimate_rmse_difference']:.3f} "
        f"(95% player-cluster CI {meaningful_vs_state['ci_low']:.3f} to "
        f"{meaningful_vs_state['ci_high']:.3f}; one-sided bootstrap "
        f"p={meaningful_vs_state['bootstrap_p_superiority']:.4f}).",
        f"- Directly concatenating Goal probabilities to HGB does not add predictive value: "
        f"difference {direct_hgb['estimate_rmse_difference']:.3f} "
        f"(95% player-cluster CI {direct_hgb['ci_low']:.3f} to "
        f"{direct_hgb['ci_high']:.3f}).",
        f"- At 1% training players, state RMSE is "
        f"{learning_value(0.01, 'ridge_state'):.3f}, shuffled-Goal RMSE is "
        f"{learning_value(0.01, 'shuffled_goal_conditioned_belief'):.3f}, and predicted-Goal "
        f"RMSE is {learning_value(0.01, 'goal_conditioned_belief'):.3f}. At 100%, these are "
        f"{learning_value(1.0, 'ridge_state'):.3f}, "
        f"{learning_value(1.0, 'shuffled_goal_conditioned_belief'):.3f}, and "
        f"{learning_value(1.0, 'goal_conditioned_belief'):.3f}, respectively.",
        "",
        "## What the Goal representation adds",
        "",
        "The frozen Goal encoder is trained on a completely disjoint development-player cohort. "
        "Its labels summarize behavior-grounded trajectory anchors (task continuation/progress, "
        "low-wellbeing restoration need, pausing, switching, and quitting). At formal inference it "
        "sees only current state and lagged events/actions. Therefore its possible contribution is "
        "cross-task behavioral representation transfer, not access to a new sensor and not future "
        "information. The explicit update basis contains Goal probabilities, Goal-by-current-state "
        "terms, and Goal-by-psychological-dimension terms. Thus the tested mechanism is whether the "
        "same observed state implies a different expected update under different computational Goals.",
        "",
        "The negative controls distinguish that transfer from extra columns alone: shuffled Goal "
        "probabilities preserve dimensionality and broad score/dimension marginals; legacy Goal "
        "utilities are deterministic functions of the current state; and predicted action "
        "probabilities test whether generic immediate-behavior transfer explains the result.",
        f"The learned Goal comparison against the action-conditioned control has an RMSE difference "
        f"of {goal_vs_action['estimate_rmse_difference']:.3f} (95% CI "
        f"{goal_vs_action['ci_low']:.3f} to {goal_vs_action['ci_high']:.3f}); against legacy "
        f"deterministic Goal utilities the difference is {goal_vs_legacy['estimate_rmse_difference']:.3f} "
        f"(95% CI {goal_vs_legacy['ci_low']:.3f} to {goal_vs_legacy['ci_high']:.3f}). These controls "
        "bound whether the gain is Goal-specific or generic behavioral transfer.",
        "",
        "## Locked protocol",
        "",
        f"- Frozen A17 behavior training players: eligible-player hash ranks "
        f"{metadata['behavior_training_rank_start']}--{metadata['behavior_training_rank_end']}; "
        f"its independent encoder audit uses ranks 1--{metadata['behavior_validation_rank_end']}; "
        f"psychology development players: ranks "
        f"{metadata['development_rank_start']}--{metadata['development_rank_end']}; formal psychology "
        f"players: ranks {metadata['formal_rank_start']}--{metadata['formal_rank_end']}.",
        "- The behavior audit, A17 training, psychology development, and formal psychology player "
        "pools are mutually disjoint. The ten A17 checkpoints are frozen before Belief evaluation.",
        "- Belief HGB and Ridge hyperparameters are selected using state-only development data. The same "
        "locked hyperparameters and training budget are used for every formal condition.",
        "- Every explicit conditioning control uses the same Ridge backbone, the same 65-dimensional "
        "low-rank interaction basis, the same regularization, and the same training rows. Only the "
        "five conditioning values differ.",
        "- Formal evaluation uses player-grouped five-fold out-of-fold prediction. No player appears "
        "in both train and test within a fold.",
        "- Inputs contain only current and lagged information. Target score, score change, next-survey "
        "time, and future actions/events are explicitly forbidden from the Belief feature set.",
        f"- Survey targets are deduplicated by player, dimension, and timestamp; each target is the "
        f"strictly later next report in the same dimension, with an exact maximum elapsed gap of "
        f"{PSYCHOLOGY_MAX_GAP_DAYS} days. The current score is the observed report at prediction time.",
        f"- Meaningful change is prespecified as 5% of the 1--1000 response scale "
        f"(absolute change >= {MEANINGFUL_CHANGE:.0f}).",
        "- Uncertainty uses player-cluster bootstrap resampling; paired player sign-flip tests are "
        "reported as a second inferential check.",
        "- The learning curve uses nested deterministic subsets of training players at 1%, 5%, 25%, "
        "and 100%. It uses a fixed low-dimensional state probe (current score, playtime, task/campaign "
        "progress, and psychological dimension) so tiny-player subsets cannot create unstable scaling "
        "from sparse history variables; formal test folds and locked regularization remain unchanged.",
        "",
        "## Goal encoder audit",
        "",
        f"- Held-out development-player Goal proxy Macro-F1: "
        f"{metadata['goal_encoder_validation']['macro_f1']:.4f}; Macro-AUROC: "
        f"{metadata['goal_encoder_validation']['macro_auroc']:.4f}; NMI: "
        f"{metadata['goal_encoder_validation']['nmi']:.4f}.",
        f"- Goal proxy training support: {json.dumps(metadata['goal_proxy_counts'], sort_keys=True)}.",
        f"- Frozen encoder: {metadata['strengthened_a17']['candidate_id']} with "
        f"{metadata['strengthened_a17']['parameter_count']:,} parameters, averaged over "
        f"{metadata['strengthened_a17']['checkpoint_count']} checkpoints.",
        "",
        "## Scope and limitation",
        "",
        "These Goal labels remain behavior-derived computational proxies. They do not establish a "
        "player's cognitive intention, and the experiment does not replace human intention annotation "
        "or self-report. The single-game cohort also does not establish CPSS-wide generalization. "
        "The defensible claim is restricted to out-of-player behavioral-state forecasting in the "
        "PowerWash Simulator setting.",
        "",
        "## Reproducibility",
        "",
        f"- Psychology data SHA-256: `{metadata['formal_data_sha256']}`",
        f"- Formal split SHA-256: `{metadata['formal_split_sha256']}`",
        f"- Selected HGB parameters: `{json.dumps(metadata['hgb_parameters'], sort_keys=True)}`",
        f"- Selected Ridge alpha: `{metadata['ridge_alpha']}`",
    ]


def cleanup_legacy_outputs() -> list[str]:
    removed: list[str] = []
    for path in LEGACY_BELIEF_OUTPUTS:
        if path.exists():
            path.unlink()
            removed.append(str(path))
    return removed


def main() -> None:
    args = parse_args()
    if args.development_offset < BEHAVIOR_FORMAL_RANK_END:
        raise ValueError(
            "Psychology development players must start after behavior formal rank 4000."
        )
    if args.formal_offset < args.development_offset + args.development_players:
        raise ValueError("Psychology development and formal player ranges overlap.")
    print("[data] loading disjoint development psychology cohort")
    development = load_psychology_cohort(
        args.database, args.development_players, args.development_offset
    )
    print(
        f"[data] development: {len(development):,} rows, "
        f"{development['pid'].nunique():,} players"
    )
    if args.audit_only:
        print(
            development.groupby("psychological_dimension")["score_delta"]
            .agg(["size", "mean", "std", "median"])
            .to_string()
        )
        return

    clean_current_outputs()

    print("[goal] loading development-only balanced action trajectories")
    action_frame = ablation.load_action_sample(
        args.database,
        args.development_players,
        0,
        args.action_per_class,
        args.max_gap_minutes,
    )
    action_frame = prepare_action_frame(action_frame)
    if set(action_frame["pid"]) & set(development["pid"]):
        raise AssertionError("Behavior and psychology development players overlap.")
    goal_target, goal_valid, goal_counts = build_goal_proxy(action_frame)
    if any(count == 0 for count in goal_counts.values()):
        raise RuntimeError(f"Goal proxy lacks a class: {goal_counts}")
    action_target, action_valid = build_action_target(action_frame)
    goal_encoder, a17_metadata = build_frozen_a17_encoder(args)
    development_outputs = goal_encoder.predict_outputs(action_frame)
    goal_validation = {
        "phase": "goal_encoder_validation",
        **classifier_metrics(
            goal_target[goal_valid], development_outputs["intention"][goal_valid]
        ),
        "n_train": a17_metadata["training_rows"],
        "n_validation": int(goal_valid.sum()),
        "train_players": a17_metadata["training_players"],
        "validation_players": int(action_frame.loc[goal_valid, "pid"].nunique()),
    }
    action_validation = {
        "phase": "action_encoder_validation",
        **classifier_metrics(
            action_target[action_valid], development_outputs["decision"][action_valid]
        ),
        "n_train": a17_metadata["training_rows"],
        "n_validation": int(action_valid.sum()),
        "train_players": a17_metadata["training_players"],
        "validation_players": int(action_frame.loc[action_valid, "pid"].nunique()),
    }
    print(
        f"[goal] held-out players: Goal Macro-F1={goal_validation['macro_f1']:.4f}, "
        f"Macro-AUROC={goal_validation['macro_auroc']:.4f}; "
        f"action Macro-F1={action_validation['macro_f1']:.4f}"
    )

    print("[development] selecting state-only Belief hyperparameters")
    hgb_parameters, ridge_alpha, tuning_trials = tune_belief_models(development)
    print(
        f"[development] locked HGB={hgb_parameters}; Ridge alpha={ridge_alpha:g}"
    )
    initial_trials = [goal_validation, action_validation, *tuning_trials]
    pd.DataFrame(initial_trials).to_csv(OUTPUTS["trials"], index=False)
    if args.development_only:
        print(f"[done] development trials written to {OUTPUTS['trials']}")
        return

    print("[data] loading untouched formal psychology cohort")
    formal = load_psychology_cohort(
        args.database, args.formal_players, args.formal_offset
    )
    development_players = set(development["pid"])
    formal_players = set(formal["pid"])
    if development_players & formal_players:
        raise AssertionError("Development and formal players overlap.")
    if set(action_frame["pid"]) & formal_players:
        raise AssertionError("Behavior development and formal psychology players overlap.")
    print(
        f"[data] formal: {len(formal):,} rows, {formal['pid'].nunique():,} players, "
        f"{int((np.abs(formal['score_delta']) >= MEANINGFUL_CHANGE).sum()):,} "
        "meaningful changes"
    )

    print("[goal] applying frozen encoders to formal players")
    formal_outputs = goal_encoder.predict_outputs(formal)
    goal_probability = formal_outputs["intention"]
    action_probability = formal_outputs["decision"]
    legacy_probability = legacy_goal_probability(formal)
    formal_goal_distribution = {
        goal: int(np.sum(goal_probability.argmax(axis=1) == index))
        for index, goal in enumerate(GOALS)
    }

    print("[formal] running player-grouped out-of-fold Belief evaluation")
    predictions, fold_trials, split_hash = formal_cross_validation(
        formal,
        goal_probability,
        action_probability,
        legacy_probability,
        hgb_parameters,
        ridge_alpha,
        args.folds,
    )
    trials = pd.DataFrame([*initial_trials, *fold_trials])
    trials.to_csv(OUTPUTS["trials"], index=False)

    print("[learning] evaluating nested player-subsample efficiency")
    learning_curve = run_learning_curve(
        formal, predictions, goal_probability, ridge_alpha
    )
    learning_curve.to_csv(OUTPUTS["learning_curve"], index=False)

    print("[permutation] evaluating repeated capacity-matched shuffled Goals")
    permutations, permutation_summary = run_goal_permutation_test(
        formal,
        predictions,
        goal_probability,
        ridge_alpha,
        args.goal_permutations,
    )
    permutations.to_csv(OUTPUTS["permutations"], index=False)

    print("[statistics] summarizing endpoints and player-cluster inference")
    results = summarize_predictions(predictions)
    comparisons = formal_comparisons(
        predictions,
        args.bootstrap_repetitions,
        args.sign_flip_repetitions,
    )
    comparisons["repeated_shuffle_permutation_p_superiority"] = np.nan
    all_shuffle = (
        comparisons["model"].eq("goal_conditioned_belief")
        & comparisons["comparator"].eq("shuffled_goal_conditioned_belief")
        & comparisons["endpoint"].eq("all_change_rmse")
    )
    meaningful_shuffle = (
        comparisons["model"].eq("goal_conditioned_belief")
        & comparisons["comparator"].eq("shuffled_goal_conditioned_belief")
        & comparisons["endpoint"].eq("meaningful_change_rmse")
    )
    comparisons.loc[
        all_shuffle, "repeated_shuffle_permutation_p_superiority"
    ] = permutation_summary["permutation_p_superiority"]
    comparisons.loc[
        meaningful_shuffle, "repeated_shuffle_permutation_p_superiority"
    ] = permutation_summary["meaningful_permutation_p_superiority"]
    cases = select_cases(predictions)
    results.to_csv(OUTPUTS["results"], index=False)
    comparisons.to_csv(OUTPUTS["comparisons"], index=False)
    cases.to_csv(OUTPUTS["cases"], index=False)
    save_predictions_parquet(predictions, OUTPUTS["predictions"])

    metadata = {
        "behavior_validation_rank_end": args.development_players,
        "behavior_training_rank_start": 2001,
        "behavior_training_rank_end": 4000,
        "development_rank_start": args.development_offset + 1,
        "development_rank_end": args.development_offset + args.development_players,
        "formal_rank_start": args.formal_offset + 1,
        "formal_rank_end": args.formal_offset + args.formal_players,
        "development_rows": int(len(development)),
        "development_players": int(development["pid"].nunique()),
        "formal_rows": int(len(formal)),
        "formal_players": int(formal["pid"].nunique()),
        "formal_data_sha256": hash_frame(
            formal,
            [
                "pid",
                "time",
                "psychological_dimension",
                "psychological_score",
                "next_survey_time_same_dimension",
                "next_score_same_dimension",
                "score_delta",
            ],
        ),
        "formal_split_sha256": split_hash,
        "goal_proxy_counts": goal_counts,
        "formal_predicted_goal_counts": formal_goal_distribution,
        "goal_encoder_validation": goal_validation,
        "action_encoder_validation": action_validation,
        "strengthened_a17": a17_metadata,
        "hgb_parameters": hgb_parameters,
        "ridge_alpha": ridge_alpha,
        "folds": args.folds,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "sign_flip_repetitions": args.sign_flip_repetitions,
        "goal_permutations": permutation_summary,
        "meaningful_change_threshold": MEANINGFUL_CHANGE,
        "conditioning_modulators": CONDITION_MODULATORS,
        "conditioning_basis_dimensions": 65,
        "forbidden_belief_features": sorted(FORBIDDEN_BELIEF_FEATURES),
    }
    OUTPUTS["report"].write_text(
        "\n".join(report_lines(metadata, results, comparisons, learning_curve)) + "\n",
        encoding="utf-8",
    )

    print("[figure] rendering Python publication figure")
    plot_validation_figure(results, comparisons, learning_curve)
    removed = cleanup_legacy_outputs()
    print(f"[cleanup] removed {len(removed)} superseded Belief outputs")
    print("[done] canonical Belief validation outputs:")
    for path in OUTPUTS.values():
        print(f"  - {path}")


if __name__ == "__main__":
    main()
