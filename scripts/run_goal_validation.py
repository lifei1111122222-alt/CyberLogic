"""Validate whether the IBD Goal slot carries goal-related semantics.

The protocol reuses the locked clean-ablation cohort, player split, backbone,
parameter count, training budget, and hyperparameters. It compares genuine
Goal supervision with two capacity-matched negative controls: no Goal loss and
shuffled Goal labels. Validation never treats behavior-derived proxies as
human intention labels.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import shutil
import sys
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import duckdb
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    adjusted_mutual_info_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_squared_error,
    normalized_mutual_info_score,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import run_ibd_ablation as ablation
import run_architecture_study as architecture
import run_unified_protocol as unified


DATA = ROOT / "data" / "interim" / "powerwash.duckdb"
RESULTS = ROOT / "results"
MPL_CACHE = ROOT / ".matplotlib_cache"
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 9.0,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)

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
CONDITIONS = [
    ("no_goal_supervision", {"D", "B"}),
    ("shuffled_semantic_goal", {"D", "B", "I"}),
    ("temporal_shift_goal", {"D", "B", "I"}),
    ("future_window_permutation", {"D", "B", "I"}),
    ("action_frequency_matched_proxy", {"D", "B", "I"}),
    ("legacy_goal_supervised", {"D", "B", "I"}),
    ("semantic_goal_supervised", {"D", "B", "I"}),
]
CONDITION_DISPLAY = {
    "no_goal_supervision": "No Goal loss / unconstrained slot",
    "shuffled_semantic_goal": "Random/shuffled Goal labels",
    "temporal_shift_goal": "Temporally shifted Goal labels",
    "future_window_permutation": "Future-window permutation",
    "action_frequency_matched_proxy": "Action-frequency-matched proxy",
    "legacy_goal_supervised": "Legacy future-behavior proxy",
    "semantic_goal_supervised": "Semantic Goal",
}
BASE_CANDIDATE = {
    candidate.candidate_id: candidate
    for candidate in architecture.refinement_candidates()
}["A17"]
LOCKED_HYPERPARAMETERS = asdict(BASE_CANDIDATE)
GOAL_LOSS_MULTIPLIER_CANDIDATES = [1.0, 3.0, 10.0]
LOCKED_DATASET_SHA256 = unified.EXPECTED_FINGERPRINTS["dataset_sha256"]
LOCKED_SPLIT_SHA256 = unified.EXPECTED_FINGERPRINTS["split_sha256"]
RESTORE_PRIOR_MAX = 500.0
RESTORE_DELTA_MIN = 100.0
MAX_PREVIOUS_SURVEY_MINUTES = 24 * 60
MAX_NEXT_SURVEY_MINUTES = 180
MIN_FAR_PROGRESS_GAIN = 0.01
SELF_REPORT_DIMENSIONS = [
    "Wellbeing",
    "Enjoyment",
    "Focus",
    "Autonomy",
    "Immersion",
    "Competence",
]
SELF_REPORT_ENDPOINTS = [*SELF_REPORT_DIMENSIONS, "MoodWellbeing"]
INDEPENDENT_SELF_REPORT_DIMENSIONS = [
    "Enjoyment",
    "Focus",
    "Autonomy",
    "Immersion",
    "Competence",
    "MoodWellbeing",
]
IN_SITU_REPORT_MAX_GAP_MINUTES = 30
SELF_REPORT_HYPOTHESES = [
    ("restore_wellbeing", "MoodWellbeing", -1),
]
EXPLORATORY_SELF_REPORT_HYPOTHESES = [
    ("complete_task", "Focus", 1),
    ("complete_task", "Competence", 1),
    ("take_break", "Focus", -1),
    ("take_break", "Immersion", -1),
    ("explore_switch", "Autonomy", 1),
    ("quit_session", "Enjoyment", -1),
    ("quit_session", "Immersion", -1),
]
SECONDARY_SELF_REPORT_HYPOTHESIS = ("restore_wellbeing", "Wellbeing", -1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATA)
    parser.add_argument("--sample-players", type=int, default=2000)
    parser.add_argument("--player-offset", type=int, default=2000)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--max-gap-minutes", type=int, default=720)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--evaluation-interval", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-sequence-length", type=int, default=16)
    parser.add_argument("--evaluation-seeds", type=int, default=10)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the canonical Goal figure from existing result tables.",
    )
    parser.add_argument("--goal-loss-multiplier", type=float, default=None)
    return parser.parse_args()


def stable_hash_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def load_far_horizon(
    frame: pd.DataFrame,
    database: Path,
    max_gap_minutes: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach steps 6--10 without changing the locked sample."""

    enriched = frame.copy()
    enriched["goal_row_id"] = np.arange(len(enriched), dtype=np.int64)
    duplicate_key = enriched.duplicated(["pid", "source_event_key"], keep=False)
    sample_keys = enriched.loc[
        ~duplicate_key, ["goal_row_id", "pid", "source_event_key"]
    ].copy()
    selected_players = enriched[["pid"]].drop_duplicates().copy()
    query = f"""
    WITH source_events AS (
        SELECT
            e.*,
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
            ) AS source_event_key
        FROM cyber_event_stream e
        INNER JOIN selected_players p USING (pid)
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
            psychological_score,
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
    sequenced AS (
        SELECT
            pid,
            source_event_key,
            COUNT(*) OVER (PARTITION BY pid, source_event_key) AS source_key_count,
            LEAD(event_name, 1) OVER history_window AS future_event_2,
            LEAD(event_name, 2) OVER history_window AS future_event_3,
            LEAD(event_name, 3) OVER history_window AS future_event_4,
            LEAD(event_name, 4) OVER history_window AS future_event_5,
            LEAD(current_job_name, 4) OVER history_window AS future_job_5,
            LEAD(time, 4) OVER history_window AS future_time_5,
            LEAD(current_job_name, 5) OVER history_window AS future_job_6,
            LEAD(task_progress, 5) OVER history_window AS future_task_progress_6,
            LEAD(action, 5) OVER history_window AS future_action_6,
            LEAD(action, 6) OVER history_window AS future_action_7,
            LEAD(action, 7) OVER history_window AS future_action_8,
            LEAD(action, 8) OVER history_window AS future_action_9,
            LEAD(action, 9) OVER history_window AS future_action_10,
            LEAD(event_name, 5) OVER history_window AS future_event_6,
            LEAD(event_name, 6) OVER history_window AS future_event_7,
            LEAD(event_name, 7) OVER history_window AS future_event_8,
            LEAD(event_name, 8) OVER history_window AS future_event_9,
            LEAD(event_name, 9) OVER history_window AS future_event_10,
            LEAD(current_job_name, 9) OVER history_window AS future_job_10,
            LEAD(time, 9) OVER history_window AS future_time_10,
            LEAD(playtime_min, 9) OVER history_window AS future_playtime_10,
            LEAD(task_progress, 9) OVER history_window AS future_task_progress_10,
            LEAD(campaign_progress, 9) OVER history_window AS future_campaign_progress_10,
            LEAD(psychological_score, 9) OVER history_window AS future_psychological_score_10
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
    )
    SELECT k.goal_row_id, s.* EXCLUDE(pid, source_event_key)
    FROM sample_keys k
    INNER JOIN sequenced s USING (pid, source_event_key)
    WHERE s.source_key_count = 1
    ORDER BY k.goal_row_id
    """
    connection = duckdb.connect(str(database), read_only=True)
    try:
        connection.register("selected_players", selected_players)
        connection.register("sample_keys", sample_keys)
        far = connection.execute(query).df()
    finally:
        connection.close()
    if far["goal_row_id"].duplicated().any():
        raise RuntimeError("Far-horizon enrichment is not one-to-one.")
    enriched = enriched.merge(far, on="goal_row_id", how="left", validate="one_to_one")
    origin_time = pd.to_datetime(enriched["time"], errors="coerce")
    for column in ["future_time_5", "future_time_10"]:
        future_time = pd.to_datetime(enriched[column], errors="coerce")
        observed = future_time.notna()
        if not (future_time[observed] > origin_time[observed]).all():
            raise AssertionError(f"{column} is not strictly later than the origin event.")
    diagnostics = {
        "sample_duplicate_event_key_rows_excluded": int(duplicate_key.sum()),
        "far_horizon_rows_matched": int(far["goal_row_id"].nunique()),
        "far_horizon_rows_unmatched": int(len(enriched) - far["goal_row_id"].nunique()),
    }
    return enriched, diagnostics


def attach_wellbeing_reports(frame: pd.DataFrame, database: Path) -> pd.DataFrame:
    """Attach previous and next explicit Wellbeing reports by player."""

    selected_players = frame[["pid"]].drop_duplicates().copy()
    connection = duckdb.connect(str(database), read_only=True)
    try:
        connection.register("selected_players", selected_players)
        prompts = connection.execute(
            """
            SELECT
                s.pid,
                s.Time AS survey_time,
                CAST(s.response AS DOUBLE) AS wellbeing_response
            FROM study_prompt_answered s
            INNER JOIN selected_players p USING (pid)
            WHERE s.LastStudyPromptType = 'Wellbeing'
              AND s.response BETWEEN 1 AND 1000
              AND s.Time IS NOT NULL
            ORDER BY s.pid, s.Time, s.response
            """
        ).df()
    finally:
        connection.close()

    output = frame.copy()
    size = len(output)
    previous_score = np.full(size, np.nan)
    next_score = np.full(size, np.nan)
    minutes_since_previous = np.full(size, np.nan)
    minutes_to_next = np.full(size, np.nan)
    prompt_groups = {
        str(pid): group.sort_values(["survey_time", "wellbeing_response"], kind="mergesort")
        for pid, group in prompts.groupby("pid", sort=False)
    }
    for pid, row_indices in output.groupby("pid", sort=False).groups.items():
        prompt = prompt_groups.get(str(pid))
        if prompt is None or prompt.empty:
            continue
        rows = np.asarray(list(row_indices), dtype=np.int64)
        event_time = output.loc[rows, "time"].to_numpy(dtype="datetime64[ns]")
        survey_time = prompt["survey_time"].to_numpy(dtype="datetime64[ns]")
        response = prompt["wellbeing_response"].to_numpy(dtype=float)
        previous_position = np.searchsorted(survey_time, event_time, side="right") - 1
        next_position = np.searchsorted(survey_time, event_time, side="right")
        has_previous = previous_position >= 0
        has_next = next_position < len(survey_time)
        previous_rows = rows[has_previous]
        previous_index = previous_position[has_previous]
        previous_score[previous_rows] = response[previous_index]
        minutes_since_previous[previous_rows] = (
            event_time[has_previous] - survey_time[previous_index]
        ) / np.timedelta64(1, "m")
        next_rows = rows[has_next]
        next_index = next_position[has_next]
        next_score[next_rows] = response[next_index]
        minutes_to_next[next_rows] = (
            survey_time[next_index] - event_time[has_next]
        ) / np.timedelta64(1, "m")
    output["previous_wellbeing_report"] = previous_score
    output["next_wellbeing_report"] = next_score
    output["minutes_since_previous_wellbeing"] = minutes_since_previous
    output["minutes_to_next_wellbeing"] = minutes_to_next
    output["wellbeing_report_delta"] = next_score - previous_score
    has_next = np.isfinite(minutes_to_next)
    if not np.all(minutes_to_next[has_next] > 0):
        raise AssertionError("Attached next Wellbeing reports must be strictly future reports.")
    has_previous = np.isfinite(minutes_since_previous)
    if not np.all(minutes_since_previous[has_previous] >= 0):
        raise AssertionError("Attached previous Wellbeing reports cannot be in the future.")
    return output


def load_in_situ_self_reports(
    frame: pd.DataFrame,
    split: ablation.SplitIndices,
    database: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Match each report to one strictly earlier sampled state.

    Reports are external frozen-model endpoints. A report can be used once, and
    each state contributes at most one report per psychological dimension.
    """

    selected_players = frame[["pid"]].drop_duplicates().copy()
    connection = duckdb.connect(str(database), read_only=True)
    try:
        connection.register("selected_players", selected_players)
        reports = connection.execute(
            """
            SELECT
                pid, report_time, dimension, response, report_source
            FROM (
                SELECT
                    s.pid,
                    s.Time AS report_time,
                    s.LastStudyPromptType AS dimension,
                    CAST(s.response AS DOUBLE) AS response,
                    'study_prompt_answered' AS report_source,
                    s.EventName,
                    s.CurrentJobName,
                    s.CurrentGameMode
                FROM study_prompt_answered s
                INNER JOIN selected_players p USING (pid)
                WHERE s.Time IS NOT NULL
                  AND s.response BETWEEN 1 AND 1000
                  AND s.LastStudyPromptType IN (
                      'Wellbeing', 'Enjoyment', 'Focus',
                      'Autonomy', 'Immersion', 'Competence'
                  )
                UNION ALL
                SELECT
                    m.pid,
                    m.Time AS report_time,
                    'MoodWellbeing' AS dimension,
                    CAST(m.response AS DOUBLE) AS response,
                    'mood_reported' AS report_source,
                    m.EventName,
                    m.CurrentJobName,
                    m.CurrentGameMode
                FROM mood_reported m
                INNER JOIN selected_players p USING (pid)
                WHERE m.Time IS NOT NULL
                  AND m.response BETWEEN 1 AND 1000
            ) reports
            ORDER BY
                report_time,
                pid,
                dimension,
                response,
                report_source,
                COALESCE(EventName, ''),
                COALESCE(CurrentJobName, ''),
                COALESCE(CurrentGameMode, '')
            """
        ).df()
    finally:
        connection.close()
    if reports.empty:
        raise RuntimeError("No eligible in-situ self-reports were found.")

    reports["pid"] = reports["pid"].astype(str)
    reports["report_time"] = pd.to_datetime(reports["report_time"], errors="coerce")
    reports = reports.dropna(subset=["report_time"]).reset_index(drop=True)
    reports["report_id"] = np.arange(len(reports), dtype=np.int64)
    if reports.duplicated(["pid", "report_time", "dimension"]).any():
        raise AssertionError("Self-reports are not unique by player, time, and dimension.")
    study_wellbeing = reports[
        reports["dimension"].eq("Wellbeing")
        & reports["report_source"].eq("study_prompt_answered")
    ]
    mood_wellbeing = reports[
        reports["dimension"].eq("MoodWellbeing")
        & reports["report_source"].eq("mood_reported")
    ]
    exact_source_overlap = len(
        mood_wellbeing.merge(
            study_wellbeing,
            on=["pid", "report_time", "response"],
            how="inner",
        )
    )
    if exact_source_overlap:
        raise AssertionError("The nominally independent Wellbeing streams overlap exactly.")

    states = frame.reset_index(names="frame_index")[["frame_index", "pid", "time"]].copy()
    states["pid"] = states["pid"].astype(str)
    states["time"] = pd.to_datetime(states["time"], errors="coerce")
    matched = pd.merge_asof(
        reports.sort_values(["report_time", "pid"], kind="mergesort"),
        states.sort_values(["time", "pid"], kind="mergesort"),
        left_on="report_time",
        right_on="time",
        by="pid",
        direction="backward",
        allow_exact_matches=False,
    )
    matched["gap_minutes"] = (
        matched["report_time"] - matched["time"]
    ).dt.total_seconds() / 60.0
    matched = matched[
        matched["gap_minutes"].gt(0)
        & matched["gap_minutes"].le(IN_SITU_REPORT_MAX_GAP_MINUTES)
        & matched["frame_index"].notna()
    ].copy()
    before_state_deduplication = len(matched)
    matched = (
        matched.sort_values(
            ["dimension", "frame_index", "gap_minutes", "report_time", "report_id"],
            kind="mergesort",
        )
        .drop_duplicates(["dimension", "frame_index"], keep="first")
        .reset_index(drop=True)
    )
    matched["frame_index"] = matched["frame_index"].astype(np.int64)
    matched["response_scaled"] = (matched["response"] - 1.0) / 999.0

    split_labels = np.full(len(frame), "unassigned", dtype=object)
    split_labels[split.train] = "train"
    split_labels[split.validation] = "validation"
    split_labels[split.test] = "test"
    test_positions = np.full(len(frame), -1, dtype=np.int64)
    test_positions[split.test] = np.arange(len(split.test), dtype=np.int64)
    matched["split"] = split_labels[matched["frame_index"]]
    matched["test_position"] = test_positions[matched["frame_index"]]
    if matched["split"].eq("unassigned").any():
        raise AssertionError("An in-situ report was linked outside the locked split.")
    if not matched["gap_minutes"].gt(0).all():
        raise AssertionError("An in-situ endpoint is not strictly later than its model state.")
    if matched.duplicated(["dimension", "frame_index"]).any():
        raise AssertionError("A state contributes more than one report in one dimension.")
    player_split_counts = matched.groupby("pid")["split"].nunique()
    if (player_split_counts > 1).any():
        raise AssertionError("A self-report player appears in multiple formal splits.")

    support: dict[str, dict[str, dict[str, float | int]]] = {}
    for dimension in SELF_REPORT_ENDPOINTS:
        support[dimension] = {}
        for split_name in ["train", "validation", "test"]:
            subset = matched[
                matched["dimension"].eq(dimension) & matched["split"].eq(split_name)
            ]
            support[dimension][split_name] = {
                "reports": int(len(subset)),
                "players": int(subset["pid"].nunique()),
                "median_gap_minutes": float(subset["gap_minutes"].median()),
            }
            if split_name in {"train", "test"} and len(subset) < 100:
                raise RuntimeError(
                    f"Insufficient {split_name} support for {dimension}: {len(subset)}"
                )

    canonical = matched[
        [
            "pid",
            "report_time",
            "dimension",
            "response",
            "report_source",
            "frame_index",
        ]
    ].copy()
    canonical = canonical.sort_values(list(canonical.columns), kind="mergesort")
    fingerprint = hashlib.sha256(
        canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()
    diagnostics: dict[str, Any] = {
        "source_tables": ["study_prompt_answered", "mood_reported"],
        "queried_reports": int(len(reports)),
        "matched_reports_before_state_dimension_deduplication": int(
            before_state_deduplication
        ),
        "matched_reports": int(len(matched)),
        "state_dimension_duplicates_removed": int(
            before_state_deduplication - len(matched)
        ),
        "strictly_future": True,
        "maximum_gap_minutes": IN_SITU_REPORT_MAX_GAP_MINUTES,
        "response_scale": [1, 1000],
        "mood_vs_study_wellbeing_exact_overlap": int(exact_source_overlap),
        "primary_independent_dimensions": INDEPENDENT_SELF_REPORT_DIMENSIONS,
        "secondary_nonindependent_dimension": "Wellbeing from study_prompt_answered",
        "support_by_dimension_and_split": support,
        "self_report_data_sha256": fingerprint,
    }
    return matched, diagnostics


def build_external_targets(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    output = frame.copy()
    self_report_mask = (
        np.isfinite(output["previous_wellbeing_report"].to_numpy(dtype=float))
        & np.isfinite(output["next_wellbeing_report"].to_numpy(dtype=float))
        & (output["minutes_since_previous_wellbeing"].to_numpy(dtype=float) >= 0)
        & (
            output["minutes_since_previous_wellbeing"].to_numpy(dtype=float)
            <= MAX_PREVIOUS_SURVEY_MINUTES
        )
        & (output["minutes_to_next_wellbeing"].to_numpy(dtype=float) > 0)
        & (
            output["minutes_to_next_wellbeing"].to_numpy(dtype=float)
            <= MAX_NEXT_SURVEY_MINUTES
        )
    )
    restore_evaluation_mask = self_report_mask & (
        output["previous_wellbeing_report"].to_numpy(dtype=float) <= RESTORE_PRIOR_MAX
    )
    restore_outcome = restore_evaluation_mask & (
        output["wellbeing_report_delta"].to_numpy(dtype=float) >= RESTORE_DELTA_MIN
    )

    current_progress = pd.to_numeric(output["task_progress"], errors="coerce").to_numpy(dtype=float)
    current_job = output["current_job_name"].fillna("unknown").astype(str).to_numpy()

    def trajectory_outcomes(
        action_columns: list[str],
        event_columns: list[str],
        future_progress_column: str,
        future_job_column: str,
        restore_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        actions = output[action_columns]
        events = output[event_columns]
        horizon_mask = actions.notna().all(axis=1).to_numpy(dtype=bool)
        action_sets = [set(row.dropna().astype(str)) for _, row in actions.iterrows()]
        event_sets = [set(row.dropna().astype(str)) for _, row in events.iterrows()]
        future_progress = pd.to_numeric(
            output[future_progress_column], errors="coerce"
        ).to_numpy(dtype=float)
        progress_gain = future_progress - current_progress
        future_job = output[future_job_column].fillna("unknown").astype(str).to_numpy()
        completion_event = np.array(
            [bool(values & {"task_completed", "job_completed"}) for values in event_sets]
        )
        outcomes = {
            "complete_task": horizon_mask
            & (
                completion_event
                | (
                    (current_job == future_job)
                    & np.isfinite(progress_gain)
                    & (progress_gain >= MIN_FAR_PROGRESS_GAIN)
                )
            ),
            "restore_wellbeing": restore_values & horizon_mask,
            "take_break": np.array(["pause" in values for values in action_sets])
            & horizon_mask,
            "explore_switch": np.array(["switch_task" in values for values in action_sets])
            & horizon_mask,
            "quit_session": np.array(["quit" in values for values in action_sets])
            & horizon_mask,
        }
        return horizon_mask, progress_gain, outcomes

    recent_previous_wellbeing = (
        np.isfinite(output["previous_wellbeing_report"].to_numpy(dtype=float))
        & (output["minutes_since_previous_wellbeing"].to_numpy(dtype=float) >= 0)
        & (
            output["minutes_since_previous_wellbeing"].to_numpy(dtype=float)
            <= MAX_PREVIOUS_SURVEY_MINUTES
        )
    )
    restore_need = recent_previous_wellbeing & (
        output["previous_wellbeing_report"].to_numpy(dtype=float) <= RESTORE_PRIOR_MAX
    )
    early_mask, early_progress_gain, early_outcomes = trajectory_outcomes(
        [f"future_action_{step}" for step in range(2, 6)],
        [f"future_event_{step}" for step in range(2, 6)],
        "future_task_progress_horizon",
        "future_job_5",
        restore_need,
    )
    far_mask, progress_gain, far_outcomes = trajectory_outcomes(
        [f"future_action_{step}" for step in range(6, 11)],
        [f"future_event_{step}" for step in range(6, 11)],
        "future_task_progress_10",
        "future_job_10",
        restore_outcome,
    )

    near_event_columns = [f"future_event_{step}" for step in range(3, 7)]
    near_event_sets = [
        set(row.dropna().astype(str)) for _, row in output[near_event_columns].iterrows()
    ]
    near_future_job = output["future_job_6"].fillna("unknown").astype(str).to_numpy()
    near_future_progress = pd.to_numeric(
        output["future_task_progress_6"], errors="coerce"
    ).to_numpy(dtype=float)
    near_progress_gain = near_future_progress - current_progress
    near_completion_event = np.array(
        [bool(values & {"task_completed", "job_completed"}) for values in near_event_sets]
    )
    near_outcomes = {
        "complete_task": early_mask
        & (
            near_completion_event
            | (
                (near_future_job == current_job)
                & np.isfinite(near_progress_gain)
                & (near_progress_gain >= MIN_FAR_PROGRESS_GAIN)
            )
        ),
        "restore_wellbeing": restore_need & early_mask,
        "take_break": np.array(["job_exited" in values for values in near_event_sets])
        & early_mask,
        "explore_switch": (
            (near_future_job != current_job)
            & (near_future_job != "unknown")
            & np.array(
                [bool(values & {"job_started", "job_resumed"}) for values in near_event_sets]
            )
            & early_mask
        ),
        "quit_session": np.array(["exited_game" in values for values in near_event_sets])
        & early_mask,
    }

    def exclusive_anchor(outcomes: dict[str, np.ndarray]) -> np.ndarray:
        anchor = np.full(len(output), -1, dtype=np.int64)
        occupied = np.zeros(len(output), dtype=bool)
        for goal in ["quit_session", "explore_switch", "take_break"]:
            selected = outcomes[goal] & ~occupied
            anchor[selected] = GOALS.index(goal)
            occupied |= selected
        selected_restore = outcomes["restore_wellbeing"] & ~occupied
        anchor[selected_restore] = GOALS.index("restore_wellbeing")
        occupied |= selected_restore
        selected_complete = outcomes["complete_task"] & ~occupied
        anchor[selected_complete] = GOALS.index("complete_task")
        return anchor

    early_anchor = exclusive_anchor(early_outcomes)
    anchor = exclusive_anchor(near_outcomes)
    far_anchor = exclusive_anchor(far_outcomes)
    output["far_horizon_mask"] = far_mask
    output["early_horizon_mask"] = early_mask
    output["self_report_mask"] = self_report_mask
    output["restore_evaluation_mask"] = restore_evaluation_mask
    output["restore_need_evaluation_mask"] = recent_previous_wellbeing
    output["restore_recovery_outcome"] = restore_outcome.astype(np.int8)
    output["far_progress_gain"] = progress_gain
    output["early_progress_gain"] = early_progress_gain
    for goal, values in near_outcomes.items():
        output[f"outcome_{goal}"] = values.astype(np.int8)
        output[f"early_outcome_{goal}"] = early_outcomes[goal].astype(np.int8)
        output[f"far_outcome_{goal}"] = far_outcomes[goal].astype(np.int8)
    output["semantic_anchor"] = anchor
    output["early_semantic_anchor"] = early_anchor
    output["far_semantic_anchor"] = far_anchor

    diagnostics: dict[str, Any] = {
        "early_horizon_coverage": float(early_mask.mean()),
        "far_horizon_coverage": float(far_mask.mean()),
        "self_report_pair_coverage": float(self_report_mask.mean()),
        "restore_evaluation_coverage": float(restore_evaluation_mask.mean()),
        "restore_need_coverage": float(restore_need.mean()),
        "early_anchor_coverage": float((early_anchor >= 0).mean()),
        "early_anchor_counts": {
            goal: int(np.sum(early_anchor == index)) for index, goal in enumerate(GOALS)
        },
        "anchor_coverage": float((anchor >= 0).mean()),
        "anchor_counts": {
            goal: int(np.sum(anchor == index)) for index, goal in enumerate(GOALS)
        },
        "far_anchor_coverage": float((far_anchor >= 0).mean()),
        "far_anchor_counts": {
            goal: int(np.sum(far_anchor == index)) for index, goal in enumerate(GOALS)
        },
        "outcome_positive_counts": {
            goal: int(np.sum(values)) for goal, values in near_outcomes.items()
        },
        "outcome_evaluation_counts": {
            goal: int(np.sum(recent_previous_wellbeing if goal == "restore_wellbeing" else early_mask))
            for goal in GOALS
        },
        "downstream_restore_recovery_positive_count": int(np.sum(restore_outcome)),
        "downstream_restore_recovery_evaluation_count": int(
            np.sum(restore_evaluation_mask)
        ),
        "thresholds": {
            "restore_prior_max": RESTORE_PRIOR_MAX,
            "restore_delta_min": RESTORE_DELTA_MIN,
            "max_previous_survey_minutes": MAX_PREVIOUS_SURVEY_MINUTES,
            "max_next_survey_minutes": MAX_NEXT_SURVEY_MINUTES,
            "minimum_far_progress_gain": MIN_FAR_PROGRESS_GAIN,
        },
    }
    return output, diagnostics


def assert_external_target_support(
    frame: pd.DataFrame,
    split: ablation.SplitIndices,
    target_column: str,
) -> dict[str, dict[str, int]]:
    support: dict[str, dict[str, int]] = {}
    for split_name, indices in [
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ]:
        labels = frame.iloc[indices][target_column].to_numpy(dtype=int)
        counts = {goal: int(np.sum(labels == index)) for index, goal in enumerate(GOALS)}
        support[split_name] = counts
        missing = [goal for goal, count in counts.items() if count == 0]
        if missing:
            raise RuntimeError(f"{split_name} semantic anchors miss classes: {missing}")
    return support


def make_shuffled_bundle(
    bundle: ablation.MultiTaskBundle,
    split: ablation.SplitIndices,
    seed: int,
) -> tuple[ablation.MultiTaskBundle, str]:
    shuffled = deepcopy(bundle)
    target = shuffled.intention_target.copy()
    rows = split.train[shuffled.intention_mask[split.train]]
    rng = np.random.default_rng(seed)
    target[rows] = rng.permutation(target[rows])
    shuffled.intention_target = target
    return shuffled, stable_hash_arrays(rows, target[rows])


def make_goal_control_bundle(
    bundle: ablation.MultiTaskBundle,
    target: np.ndarray,
    mask: np.ndarray,
    rows: np.ndarray,
    control_name: str,
    diagnostics: dict[str, Any],
) -> tuple[ablation.MultiTaskBundle, str]:
    control = deepcopy(bundle)
    control.intention_target = np.asarray(target, dtype=np.int64).copy()
    control.intention_mask = np.asarray(mask, dtype=bool).copy()
    control.diagnostics = {
        **control.diagnostics,
        "goal_control": control_name,
        **diagnostics,
    }
    fingerprint = stable_hash_arrays(
        np.asarray(rows, dtype=np.int64),
        control.intention_target[np.asarray(rows, dtype=np.int64)],
        control.intention_mask[np.asarray(rows, dtype=np.int64)],
    )
    return control, fingerprint


def make_temporal_shift_bundle(
    bundle: ablation.MultiTaskBundle,
    frame: pd.DataFrame,
    split: ablation.SplitIndices,
) -> tuple[ablation.MultiTaskBundle, str]:
    """Assign each training row the proxy label from the previous row of its player."""

    target = bundle.intention_target.copy()
    mask = bundle.intention_mask.copy()
    original = target.copy()
    train_rows = split.train[mask[split.train]]
    sort_columns = ["time"]
    if "source_event_key" in frame.columns:
        sort_columns.append("source_event_key")
    shifted_players = 0
    shifted_rows = 0
    train_frame = frame.iloc[split.train]
    for _, group in train_frame.groupby("pid", sort=False):
        rows = group.index.to_numpy(dtype=np.int64)
        rows = rows[mask[rows]]
        if len(rows) < 2:
            continue
        ordered = (
            frame.loc[rows]
            .sort_values(sort_columns, kind="mergesort")
            .index.to_numpy(dtype=np.int64)
        )
        target[ordered] = np.roll(target[ordered], 1)
        shifted_players += 1
        shifted_rows += len(ordered)
    changed = int(np.sum(target[train_rows] != original[train_rows]))
    return make_goal_control_bundle(
        bundle,
        target,
        mask,
        train_rows,
        "temporal_shift_goal",
        {
            "shift_direction": "previous valid row within the same player",
            "shifted_players": shifted_players,
            "shifted_rows": shifted_rows,
            "changed_training_labels": changed,
        },
    )


def make_future_window_permutation_bundle(
    bundle: ablation.MultiTaskBundle,
    semantic_bundle: ablation.MultiTaskBundle,
    frame: pd.DataFrame,
    split: ablation.SplitIndices,
    seed: int,
) -> tuple[ablation.MultiTaskBundle, str]:
    """Break future-window order while preserving the proxy mask and histogram."""

    mask = semantic_bundle.intention_mask.copy()
    rows = split.train[mask[split.train]]
    if len(rows) < 2:
        raise RuntimeError("Future-window permutation requires at least two valid training rows.")
    sort_columns = ["pid", "time"]
    if "source_event_key" in frame.columns:
        sort_columns.append("source_event_key")
    ordered = (
        frame.loc[rows]
        .sort_values(sort_columns, kind="mergesort")
        .index.to_numpy(dtype=np.int64)
    )
    rng = np.random.default_rng(seed)
    block_size = 8
    block_shift = int(rng.integers(1, max(2, len(ordered) // block_size))) * block_size
    target = semantic_bundle.intention_target.copy()
    target[ordered] = np.roll(target[ordered], block_shift)
    if not np.array_equal(
        np.bincount(target[ordered], minlength=len(GOALS)),
        np.bincount(semantic_bundle.intention_target[ordered], minlength=len(GOALS)),
    ):
        raise AssertionError("Future-window permutation changed the training class histogram.")
    return make_goal_control_bundle(
        bundle,
        target,
        mask,
        rows,
        "future_window_permutation",
        {
            "permutation_type": "temporal blocks of complete future-window proxy labels",
            "block_size": block_size,
            "block_shift": block_shift,
            "permuted_training_rows": int(len(rows)),
            "permutation_sha256": stable_hash_arrays(ordered, target[ordered]),
        },
    )


def make_action_frequency_matched_bundle(
    bundle: ablation.MultiTaskBundle,
    semantic_bundle: ablation.MultiTaskBundle,
    frame: pd.DataFrame,
    split: ablation.SplitIndices,
    seed: int,
) -> tuple[ablation.MultiTaskBundle, str]:
    """Create an action-derived pseudo proxy with the semantic class histogram."""

    mask = semantic_bundle.intention_mask.copy()
    rows = split.train[mask[split.train]]
    action = ablation.labels_to_indices(frame["action"])
    semantic_target = semantic_bundle.intention_target
    desired_counts = np.bincount(
        semantic_target[rows], minlength=len(GOALS)
    ).astype(np.int64)
    rng = np.random.default_rng(seed)
    tie_break = rng.random(len(rows))
    ordered = rows[np.lexsort((tie_break, action[rows]))]
    target = semantic_target.copy()
    cursor = 0
    for label, count in enumerate(desired_counts):
        target[ordered[cursor : cursor + int(count)]] = label
        cursor += int(count)
    if cursor != len(ordered):
        raise AssertionError("Action-frequency-matched assignment did not cover all rows.")
    return make_goal_control_bundle(
        bundle,
        target,
        mask,
        rows,
        "action_frequency_matched_proxy",
        {
            "source_variable": "next action class",
            "target_class_counts": {
                goal: int(count) for goal, count in zip(GOALS, desired_counts, strict=True)
            },
            "action_class_counts": {
                label: int(count)
                for label, count in zip(
                    ablation.LABELS,
                    np.bincount(action[rows], minlength=len(ablation.LABELS)),
                    strict=True,
                )
            },
        },
    )


def make_semantic_bundle(
    bundle: ablation.MultiTaskBundle,
    frame: pd.DataFrame,
) -> ablation.MultiTaskBundle:
    semantic = deepcopy(bundle)
    anchor = frame["early_semantic_anchor"].to_numpy(dtype=np.int64)
    semantic.intention_mask = anchor >= 0
    semantic.intention_target = np.where(semantic.intention_mask, anchor, 0).astype(np.int64)
    semantic.diagnostics = {
        **semantic.diagnostics,
        "goal_training_proxy": "high-precision semantic anchors from steps 2--5",
        "goal_training_proxy_coverage": float(semantic.intention_mask.mean()),
        "goal_training_proxy_counts": {
            goal: int(np.sum(anchor == index)) for index, goal in enumerate(GOALS)
        },
    }
    return semantic


def select_goal_loss_multiplier(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[float, dict[str, Any]]:
    """Select Goal-loss strength on the disjoint development-player cohort."""

    print("[development] selecting Goal-loss multiplier on player hash ranks 1--2000")
    frame = ablation.load_action_sample(
        args.database,
        2000,
        0,
        args.action_per_class,
        args.max_gap_minutes,
    )
    split = ablation.make_split(frame, args.split_seed)
    frame, horizon_diagnostics = load_far_horizon(
        frame, args.database, args.max_gap_minutes
    )
    frame = attach_wellbeing_reports(frame, args.database)
    frame, target_diagnostics = build_external_targets(frame)
    bundle = ablation.build_multitask_bundle(frame, split)
    semantic_bundle = make_semantic_bundle(bundle, frame)
    y = ablation.labels_to_indices(frame["action"])
    data = architecture.build_data_from_components(
        frame,
        split,
        semantic_bundle,
        y,
        args.max_sequence_length,
        args.split_seed,
        device,
    )
    trials: list[dict[str, Any]] = []
    for multiplier in GOAL_LOSS_MULTIPLIER_CANDIDATES:
        candidate = replace(
            BASE_CANDIDATE, weight_I=BASE_CANDIDATE.weight_I * multiplier
        )
        model, training = architecture.train_one(
            data,
            candidate,
            {"D", "B", "I"},
            args.split_seed,
            args.epochs,
            args.evaluation_interval,
            args.patience,
        )
        validation = predict_representations(
            model, data, split.validation, candidate
        )["probability"]
        mask = semantic_bundle.intention_mask[split.validation]
        truth = semantic_bundle.intention_target[split.validation][mask]
        prediction = validation[mask].argmax(axis=1)
        row = {
            "goal_loss_multiplier": multiplier,
            "validation_proxy_top1": float(accuracy_score(truth, prediction)),
            "validation_proxy_macro_f1": float(
                f1_score(
                    truth,
                    prediction,
                    labels=np.arange(5),
                    average="macro",
                    zero_division=0,
                )
            ),
            "validation_proxy_nmi": float(
                normalized_mutual_info_score(truth, prediction)
            ),
            **training,
        }
        trials.append(row)
        print(
            f"[development] multiplier={multiplier:g} "
            f"Goal-F1={row['validation_proxy_macro_f1']:.4f} "
            f"Goal-NMI={row['validation_proxy_nmi']:.4f}"
        )
        del model, validation
        if device.type == "cuda":
            torch.cuda.empty_cache()
    selected = sorted(
        trials,
        key=lambda row: (
            -row["validation_proxy_macro_f1"],
            -row["validation_proxy_nmi"],
            row["goal_loss_multiplier"],
        ),
    )[0]
    metadata = {
        "cohort": "eligible-player hash ranks 1--2000",
        "disjoint_from_formal_cohort": True,
        "dataset_sha256": ablation.frame_fingerprint(frame),
        "split_sha256": stable_hash_arrays(split.train, split.validation, split.test),
        "trials": trials,
        "selected_goal_loss_multiplier": float(selected["goal_loss_multiplier"]),
        "selection_criterion": "highest development validation Goal-proxy Macro-F1",
        "horizon_diagnostics": horizon_diagnostics,
        "target_diagnostics": target_diagnostics,
    }
    return float(selected["goal_loss_multiplier"]), metadata


def predict_representations(
    model: architecture.TemporalIBDNetwork,
    data: dict[str, Any],
    indices: np.ndarray,
    candidate: architecture.Candidate,
) -> dict[str, np.ndarray]:
    output = architecture.predict_outputs(model, indices, candidate, data)
    return {
        "probability": output["intention"],
        "shared": output["shared_state"],
        "goal": output["intention_state"],
    }


def safe_auc(truth: np.ndarray, score: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=int)
    score = np.asarray(score, dtype=float)
    valid = np.isfinite(score)
    truth = truth[valid]
    score = score[valid]
    if len(truth) == 0 or len(np.unique(truth)) < 2:
        return float("nan")
    return float(roc_auc_score(truth, score))


def semantic_auc_metrics(frame: pd.DataFrame, probability: np.ndarray) -> dict[str, float]:
    rows: dict[str, float] = {}
    near_mask = frame["early_horizon_mask"].to_numpy(dtype=bool)
    restore_need_mask = frame["restore_need_evaluation_mask"].to_numpy(dtype=bool)
    for index, goal in enumerate(GOALS):
        mask = restore_need_mask if goal == "restore_wellbeing" else near_mask
        truth = frame[f"outcome_{goal}"].to_numpy(dtype=int)[mask]
        rows[f"semantic_auc_{goal}"] = safe_auc(truth, probability[mask, index])
    rows["semantic_macro_auc"] = float(
        np.nanmean([rows[f"semantic_auc_{goal}"] for goal in GOALS])
    )
    recovery_mask = frame["restore_evaluation_mask"].to_numpy(dtype=bool)
    recovery_truth = frame["restore_recovery_outcome"].to_numpy(dtype=int)
    rows["downstream_restore_recovery_auc"] = safe_auc(
        recovery_truth[recovery_mask],
        probability[recovery_mask, GOALS.index("restore_wellbeing")],
    )
    valid = recovery_mask
    if np.sum(valid) >= 3:
        correlation = spearmanr(
            probability[valid, GOALS.index("restore_wellbeing")],
            frame.loc[valid, "wellbeing_report_delta"].to_numpy(dtype=float),
            nan_policy="omit",
        ).statistic
        rows["restore_probability_delta_spearman"] = float(correlation)
    else:
        rows["restore_probability_delta_spearman"] = float("nan")
    return rows


def evaluate_goal_output(
    frame: pd.DataFrame,
    bundle: ablation.MultiTaskBundle,
    indices: np.ndarray,
    probability: np.ndarray,
    confidence_threshold: float,
) -> dict[str, float]:
    local = frame.iloc[indices].reset_index(drop=True)
    prediction = probability.argmax(axis=1)
    proxy_mask = bundle.intention_mask[indices]
    proxy_truth = bundle.intention_target[indices][proxy_mask]
    proxy_prediction = prediction[proxy_mask]
    anchor = local["semantic_anchor"].to_numpy(dtype=int)
    anchor_mask = anchor >= 0
    confidence = probability.max(axis=1)
    confident = anchor_mask & (confidence >= confidence_threshold)
    metrics = {
        "proxy_top1_accuracy": float(accuracy_score(proxy_truth, proxy_prediction)),
        "proxy_macro_f1": float(
            f1_score(proxy_truth, proxy_prediction, labels=np.arange(5), average="macro", zero_division=0)
        ),
        "proxy_nmi": float(normalized_mutual_info_score(proxy_truth, proxy_prediction)),
        "anchor_top1_accuracy": float(accuracy_score(anchor[anchor_mask], prediction[anchor_mask])),
        "anchor_balanced_accuracy": float(
            balanced_accuracy_score(anchor[anchor_mask], prediction[anchor_mask])
        ),
        "anchor_macro_f1": float(
            f1_score(
                anchor[anchor_mask],
                prediction[anchor_mask],
                labels=np.arange(5),
                average="macro",
                zero_division=0,
            )
        ),
        "anchor_nmi": float(normalized_mutual_info_score(anchor[anchor_mask], prediction[anchor_mask])),
        "anchor_ami": float(adjusted_mutual_info_score(anchor[anchor_mask], prediction[anchor_mask])),
        "selective_anchor_top1": float(
            accuracy_score(anchor[confident], prediction[confident]) if confident.any() else np.nan
        ),
        "selective_anchor_coverage": float(confident.sum() / max(anchor_mask.sum(), 1)),
        "mean_goal_confidence": float(np.mean(confidence)),
        "mean_goal_entropy": float(
            np.mean(-np.sum(probability * np.log(np.clip(probability, 1e-12, 1.0)), axis=1))
        ),
    }
    metrics.update(semantic_auc_metrics(local, probability))
    return metrics


def fit_frozen_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    seed: int,
) -> dict[str, float]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_x)
    test_scaled = scaler.transform(test_x)
    classifier = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=1200,
        solver="lbfgs",
        random_state=seed,
    )
    classifier.fit(train_scaled, train_y)
    prediction = classifier.predict(test_scaled)
    return {
        "macro_f1": float(
            f1_score(test_y, prediction, labels=np.arange(5), average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(test_y, prediction)),
        "nmi": float(normalized_mutual_info_score(test_y, prediction)),
    }


def downstream_probe_metrics(
    frame: pd.DataFrame,
    split: ablation.SplitIndices,
    representation: dict[str, np.ndarray],
    seed: int,
) -> dict[str, float]:
    target = frame["far_semantic_anchor"].to_numpy(dtype=int)
    train_rows = split.train[target[split.train] >= 0]
    test_rows = split.test[target[split.test] >= 0]
    output: dict[str, float] = {}
    representations = {
        "shared": representation["shared"],
        "slot": representation["goal"],
        "shared_plus_slot": np.concatenate(
            [representation["shared"], representation["goal"]], axis=1
        ),
    }
    for name, values in representations.items():
        metric = fit_frozen_probe(
            values[train_rows],
            target[train_rows],
            values[test_rows],
            target[test_rows],
            seed,
        )
        for key, value in metric.items():
            output[f"probe_{name}_{key}"] = value
    output["probe_shared_plus_slot_increment_macro_f1"] = (
        output["probe_shared_plus_slot_macro_f1"] - output["probe_shared_macro_f1"]
    )
    return output


def safe_spearman(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    valid = np.isfinite(first) & np.isfinite(second)
    first = first[valid]
    second = second[valid]
    if len(first) < 3 or len(np.unique(first)) < 2 or len(np.unique(second)) < 2:
        return float("nan")
    return float(spearmanr(first, second).statistic)


def fit_frozen_ridge_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_x)
    test_scaled = scaler.transform(test_x)
    regressor = Ridge(alpha=1.0)
    regressor.fit(train_scaled, train_y)
    prediction = regressor.predict(test_scaled)
    baseline = np.full(len(test_y), float(np.mean(train_y)))
    rmse = float(np.sqrt(mean_squared_error(test_y, prediction)))
    baseline_rmse = float(np.sqrt(mean_squared_error(test_y, baseline)))
    return (
        {
            "spearman": safe_spearman(test_y, prediction),
            "rmse": rmse,
            "rmse_skill": float(1.0 - rmse / max(baseline_rmse, 1e-12)),
            "r2": float(r2_score(test_y, prediction)),
        },
        prediction,
    )


def directional_self_report_alignment(
    reports: pd.DataFrame,
    probability: np.ndarray,
    position_column: str,
) -> dict[str, float]:
    output: dict[str, float] = {}
    primary_scores: list[float] = []
    hypotheses = [
        *SELF_REPORT_HYPOTHESES,
        *EXPLORATORY_SELF_REPORT_HYPOTHESES,
        SECONDARY_SELF_REPORT_HYPOTHESIS,
    ]
    for goal, dimension, expected_sign in hypotheses:
        subset = reports[reports["dimension"].eq(dimension)]
        positions = subset[position_column].to_numpy(dtype=np.int64)
        valid_position = (positions >= 0) & (positions < len(probability))
        subset = subset.iloc[np.flatnonzero(valid_position)]
        positions = positions[valid_position]
        rho = safe_spearman(
            probability[positions, GOALS.index(goal)],
            subset["response_scaled"].to_numpy(dtype=float),
        )
        signed_rho = float(expected_sign * rho) if np.isfinite(rho) else float("nan")
        key = f"{goal}_{dimension.lower()}"
        output[f"in_situ_alignment_{key}_rho"] = rho
        output[f"in_situ_alignment_{key}_signed_spearman"] = signed_rho
        if (goal, dimension, expected_sign) in SELF_REPORT_HYPOTHESES:
            primary_scores.append(signed_rho)
        elif (goal, dimension, expected_sign) == SECONDARY_SELF_REPORT_HYPOTHESIS:
            output[
                "in_situ_alignment_study_wellbeing_secondary_signed_spearman"
            ] = signed_rho
    output["in_situ_alignment_macro_signed_spearman"] = float(
        np.nanmean(primary_scores)
    )
    return output


def in_situ_self_report_metrics(
    reports: pd.DataFrame,
    representation: dict[str, np.ndarray],
) -> tuple[dict[str, float], np.ndarray]:
    output: dict[str, float] = {}
    goal_slot_prediction = np.full(len(reports), np.nan, dtype=float)
    representations = {
        "shared": representation["shared"],
        "goal_slot": representation["goal"],
        "shared_plus_goal": np.concatenate(
            [representation["shared"], representation["goal"]], axis=1
        ),
    }
    dimension_spearman: dict[str, list[float]] = {
        name: [] for name in representations
    }
    dimension_skill: dict[str, list[float]] = {name: [] for name in representations}
    for dimension in SELF_REPORT_ENDPOINTS:
        train = reports[
            reports["dimension"].eq(dimension) & reports["split"].eq("train")
        ]
        test = reports[
            reports["dimension"].eq(dimension) & reports["split"].eq("test")
        ]
        train_rows = train["frame_index"].to_numpy(dtype=np.int64)
        test_rows = test["frame_index"].to_numpy(dtype=np.int64)
        train_y = train["response_scaled"].to_numpy(dtype=float)
        test_y = test["response_scaled"].to_numpy(dtype=float)
        slug = dimension.lower()
        for name, values in representations.items():
            metric, prediction = fit_frozen_ridge_probe(
                values[train_rows], train_y, values[test_rows], test_y
            )
            for key, value in metric.items():
                output[f"in_situ_probe_{name}_{slug}_{key}"] = value
            if dimension in INDEPENDENT_SELF_REPORT_DIMENSIONS:
                dimension_spearman[name].append(metric["spearman"])
                dimension_skill[name].append(metric["rmse_skill"])
            if name == "goal_slot":
                goal_slot_prediction[test.index.to_numpy(dtype=np.int64)] = prediction
    for name in representations:
        output[f"in_situ_probe_{name}_macro_spearman"] = float(
            np.nanmean(dimension_spearman[name])
        )
        output[f"in_situ_probe_{name}_macro_rmse_skill"] = float(
            np.nanmean(dimension_skill[name])
        )
    output["in_situ_probe_goal_increment_spearman"] = (
        output["in_situ_probe_shared_plus_goal_macro_spearman"]
        - output["in_situ_probe_shared_macro_spearman"]
    )
    test_reports = reports[reports["split"].eq("test")]
    output.update(
        directional_self_report_alignment(
            test_reports, representation["probability"], "frame_index"
        )
    )
    test_mask = reports["split"].eq("test").to_numpy(dtype=bool)
    if not np.isfinite(goal_slot_prediction[test_mask]).all():
        raise AssertionError("A held-out in-situ report lacks a Goal-slot probe prediction.")
    return output, goal_slot_prediction[test_mask]


def confirmatory_self_report_alignment_score(
    reports: pd.DataFrame,
    probability: np.ndarray,
) -> float:
    goal, dimension, expected_sign = SELF_REPORT_HYPOTHESES[0]
    subset = reports[reports["dimension"].eq(dimension)]
    positions = subset["test_position"].to_numpy(dtype=np.int64)
    rho = safe_spearman(
        probability[positions, GOALS.index(goal)],
        subset["response_scaled"].to_numpy(dtype=float),
    )
    return float(expected_sign * rho)


def self_report_probe_score(
    reports: pd.DataFrame,
    prediction: np.ndarray,
) -> float:
    scores: list[float] = []
    for dimension in INDEPENDENT_SELF_REPORT_DIMENSIONS:
        subset = reports[reports["dimension"].eq(dimension)]
        positions = subset["report_position"].to_numpy(dtype=np.int64)
        scores.append(
            safe_spearman(
                prediction[positions],
                subset["response_scaled"].to_numpy(dtype=float),
            )
        )
    return float(np.nanmean(scores))


def cluster_bootstrap_report_score_difference(
    reports: pd.DataFrame,
    control_values: np.ndarray,
    goal_values: np.ndarray,
    scorer: Callable[[pd.DataFrame, np.ndarray], float],
    repetitions: int,
    seed: int,
) -> tuple[float, float, float, float]:
    observed = float(scorer(reports, goal_values) - scorer(reports, control_values))
    grouped = {
        pid: group.reset_index(drop=True)
        for pid, group in reports.groupby("pid", sort=False)
    }
    players = np.asarray(sorted(grouped), dtype=object)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(repetitions, dtype=float)
    for repetition in range(repetitions):
        sampled_players = rng.choice(players, size=len(players), replace=True)
        sampled = pd.concat(
            [grouped[str(pid)] for pid in sampled_players], ignore_index=True
        )
        bootstrap[repetition] = scorer(sampled, goal_values) - scorer(
            sampled, control_values
        )
    valid = bootstrap[np.isfinite(bootstrap)]
    if len(valid) == 0:
        return observed, float("nan"), float("nan"), float("nan")
    return (
        observed,
        float(np.quantile(valid, 0.025)),
        float(np.quantile(valid, 0.975)),
        float((np.sum(valid <= 0) + 1) / (len(valid) + 1)),
    )


def linear_cka(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first -= first.mean(axis=0, keepdims=True)
    second -= second.mean(axis=0, keepdims=True)
    cross = first.T @ second
    first_cov = first.T @ first
    second_cov = second.T @ second
    denominator = np.linalg.norm(first_cov, ord="fro") * np.linalg.norm(
        second_cov, ord="fro"
    )
    return float(np.linalg.norm(cross, ord="fro") ** 2 / max(denominator, 1e-12))


def stability_metrics(outputs: list[dict[str, np.ndarray]]) -> dict[str, float]:
    kappa: list[float] = []
    ari: list[float] = []
    cka: list[float] = []
    for first, second in itertools.combinations(outputs, 2):
        first_label = first["probability"].argmax(axis=1)
        second_label = second["probability"].argmax(axis=1)
        kappa.append(float(cohen_kappa_score(first_label, second_label)))
        ari.append(float(adjusted_rand_score(first_label, second_label)))
        cka.append(linear_cka(first["goal"], second["goal"]))
    if not kappa:
        return {
            "stability_pairwise_kappa_mean": np.nan,
            "stability_pairwise_kappa_low": np.nan,
            "stability_pairwise_kappa_high": np.nan,
            "stability_pairwise_ari_mean": np.nan,
            "stability_pairwise_cka_mean": np.nan,
            "stability_pairwise_cka_low": np.nan,
            "stability_pairwise_cka_high": np.nan,
        }
    return {
        "stability_pairwise_kappa_mean": float(np.mean(kappa)),
        "stability_pairwise_kappa_low": float(np.quantile(kappa, 0.025)),
        "stability_pairwise_kappa_high": float(np.quantile(kappa, 0.975)),
        "stability_pairwise_ari_mean": float(np.mean(ari)),
        "stability_pairwise_cka_mean": float(np.mean(cka)),
        "stability_pairwise_cka_low": float(np.quantile(cka, 0.025)),
        "stability_pairwise_cka_high": float(np.quantile(cka, 0.975)),
    }


def anchor_macro_f1(frame: pd.DataFrame, probability: np.ndarray) -> float:
    target = frame["semantic_anchor"].to_numpy(dtype=int)
    mask = target >= 0
    prediction = probability.argmax(axis=1)
    return float(
        f1_score(
            target[mask], prediction[mask], labels=np.arange(5), average="macro", zero_division=0
        )
    )


def semantic_macro_auc_score(frame: pd.DataFrame, probability: np.ndarray) -> float:
    return float(semantic_auc_metrics(frame, probability)["semantic_macro_auc"])


def exhaustive_semantic_mapping_test(
    frame: pd.DataFrame,
    probability: np.ndarray,
    metric: Callable[[pd.DataFrame, np.ndarray], float],
) -> dict[str, float]:
    observed = metric(frame, probability)
    values = np.asarray(
        [metric(frame, probability[:, permutation]) for permutation in itertools.permutations(range(5))],
        dtype=float,
    )
    return {
        "observed": float(observed),
        "best_permutation": float(np.nanmax(values)),
        "identity_mapping_percentile": float(np.mean(values <= observed)),
        "exact_permutation_p_value": float(np.mean(values >= observed - 1e-12)),
    }


def cluster_bootstrap_difference(
    frame: pd.DataFrame,
    first: np.ndarray,
    second: np.ndarray,
    metric: Callable[[pd.DataFrame, np.ndarray], float],
    repetitions: int,
    seed: int,
) -> tuple[float, float, float, float]:
    players = frame["pid"].to_numpy(dtype=object)
    unique_players = np.unique(players)
    player_rows = {player: np.flatnonzero(players == player) for player in unique_players}
    observed = metric(frame, second) - metric(frame, first)
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    for _ in range(repetitions):
        sampled_players = rng.choice(unique_players, size=len(unique_players), replace=True)
        rows = np.concatenate([player_rows[player] for player in sampled_players])
        sampled_frame = frame.iloc[rows].reset_index(drop=True)
        value = metric(sampled_frame, second[rows]) - metric(sampled_frame, first[rows])
        if np.isfinite(value):
            differences.append(float(value))
    values = np.asarray(differences, dtype=float)
    low, high = np.quantile(values, [0.025, 0.975])
    tail = min(int(np.sum(values <= 0)), int(np.sum(values >= 0)))
    p_value = min(1.0, 2.0 * (tail + 1) / (len(values) + 1))
    return float(observed), float(low), float(high), float(p_value)


def make_cases(
    test_frame: pd.DataFrame,
    probability: np.ndarray,
) -> pd.DataFrame:
    working = test_frame.copy().reset_index(drop=True)
    working["prediction"] = probability.argmax(axis=1)
    working["confidence"] = probability.max(axis=1)
    used_players: set[str] = set()
    rows: list[dict[str, Any]] = []
    for goal_index, goal in enumerate(GOALS):
        candidates = working[
            (working["semantic_anchor"] == goal_index)
            & (working["prediction"] == goal_index)
        ].sort_values("confidence", ascending=False)
        if candidates.empty:
            continue
        candidate = next(
            (
                row
                for _, row in candidates.iterrows()
                if str(row["pid"]) not in used_players
            ),
            candidates.iloc[0],
        )
        used_players.add(str(candidate["pid"]))
        actions = " > ".join(
            str(candidate[f"future_action_{step}"]) for step in range(2, 6)
        )
        evidence_parts = []
        if bool(candidate[f"outcome_{goal}"]):
            evidence_parts.append("matching cross-proxy outcome")
        if goal == "restore_wellbeing" and pd.notna(
            candidate["previous_wellbeing_report"]
        ):
            evidence_parts.append(
                f"recent Wellbeing {candidate['previous_wellbeing_report']:.0f}"
            )
            if bool(candidate["self_report_mask"]):
                evidence_parts.append(
                    f"follow-up Wellbeing {candidate['next_wellbeing_report']:.0f}"
                )
        if goal == "complete_task" and np.isfinite(candidate["far_progress_gain"]):
            evidence_parts.append(f"progress delta {candidate['far_progress_gain']:.3f}")
        rows.append(
            {
                "case_id": f"Case-{len(rows) + 1:03d}",
                "predicted_goal": goal,
                "confidence": float(candidate["confidence"]),
                "current_event": str(candidate["event_name"]),
                "current_job": str(candidate["current_job_name"]),
                "current_task_progress": float(candidate["task_progress"])
                if pd.notna(candidate["task_progress"])
                else np.nan,
                "future_actions_2_to_5": actions,
                "evidence": "; ".join(evidence_parts),
                "selection_rule": "highest-confidence correct semantic anchor with player uniqueness",
            }
        )
    return pd.DataFrame(rows)


def make_self_report_prediction_output(
    reports: pd.DataFrame,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    output = pd.DataFrame(
        {
            "report_id": [f"Report-{index + 1:05d}" for index in range(len(reports))],
            "anonymous_player": reports["pid"].map(
                lambda pid: hashlib.sha256(str(pid).encode("utf-8")).hexdigest()[:12]
            ),
            "dimension": reports["dimension"].astype(str),
            "report_source": reports["report_source"].astype(str),
            "response": reports["response"].to_numpy(dtype=float),
            "response_scaled": reports["response_scaled"].to_numpy(dtype=float),
            "gap_minutes": reports["gap_minutes"].to_numpy(dtype=float),
        }
    )
    for condition, values in predictions.items():
        if len(values) != len(output):
            raise AssertionError("Self-report prediction length does not match the endpoint table.")
        output[f"prediction_{condition}"] = values
    return output


def aggregate_results(
    trials: pd.DataFrame,
    stored_outputs: dict[str, list[dict[str, np.ndarray]]],
    frame: pd.DataFrame,
    in_situ_reports: pd.DataFrame,
    split: ablation.SplitIndices,
    bundle: ablation.MultiTaskBundle,
    bootstrap_repetitions: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    metric_columns = [
        "proxy_top1_accuracy",
        "proxy_macro_f1",
        "proxy_nmi",
        "anchor_top1_accuracy",
        "anchor_macro_f1",
        "anchor_nmi",
        "selective_anchor_top1",
        "selective_anchor_coverage",
        "semantic_macro_auc",
        "semantic_auc_complete_task",
        "semantic_auc_restore_wellbeing",
        "semantic_auc_take_break",
        "semantic_auc_explore_switch",
        "semantic_auc_quit_session",
        "downstream_restore_recovery_auc",
        "restore_probability_delta_spearman",
        "probe_shared_macro_f1",
        "probe_slot_macro_f1",
        "probe_shared_plus_slot_macro_f1",
        "probe_shared_plus_slot_increment_macro_f1",
    ]
    metric_columns.extend(
        sorted(
            column
            for column in trials.columns
            if column.startswith("in_situ_") and column not in metric_columns
        )
    )
    rows: list[dict[str, Any]] = []
    ensemble_probability: dict[str, np.ndarray] = {}
    ensemble_validation_probability: dict[str, np.ndarray] = {}
    ensemble_self_report_prediction: dict[str, np.ndarray] = {}
    test_frame = frame.iloc[split.test].reset_index(drop=True)
    test_reports = in_situ_reports[in_situ_reports["split"].eq("test")].reset_index(
        drop=True
    )
    test_reports["report_position"] = np.arange(len(test_reports), dtype=np.int64)
    for condition, _ in CONDITIONS:
        condition_trials = trials[trials["condition"] == condition]
        output: dict[str, Any] = {
            "condition": condition,
            "display_name": CONDITION_DISPLAY[condition],
            "evaluation_seeds": len(condition_trials),
        }
        for column in metric_columns:
            output[f"{column}_mean"] = float(condition_trials[column].mean())
            output[f"{column}_std"] = float(condition_trials[column].std(ddof=1))
        stability = stability_metrics(stored_outputs[condition])
        output.update(stability)
        probability = np.mean(
            [record["probability"] for record in stored_outputs[condition]], axis=0
        )
        validation_probability = np.mean(
            [record["validation_probability"] for record in stored_outputs[condition]], axis=0
        )
        ensemble_probability[condition] = probability
        ensemble_validation_probability[condition] = validation_probability
        report_prediction = np.mean(
            [
                record["self_report_goal_slot_prediction"]
                for record in stored_outputs[condition]
            ],
            axis=0,
        )
        ensemble_self_report_prediction[condition] = report_prediction
        threshold = float(np.quantile(validation_probability.max(axis=1), 0.75))
        ensemble_metric = evaluate_goal_output(
            frame,
            bundle,
            split.test,
            probability,
            threshold,
        )
        output.update({f"ensemble_{key}": value for key, value in ensemble_metric.items()})
        ensemble_report_metric = directional_self_report_alignment(
            test_reports,
            probability,
            "test_position",
        )
        output.update(
            {f"ensemble_{key}": value for key, value in ensemble_report_metric.items()}
        )
        output["ensemble_in_situ_probe_goal_slot_macro_spearman"] = (
            self_report_probe_score(test_reports, report_prediction)
        )
        anchor_mapping = exhaustive_semantic_mapping_test(
            test_frame, probability, anchor_macro_f1
        )
        auc_mapping = exhaustive_semantic_mapping_test(
            test_frame, probability, semantic_macro_auc_score
        )
        output.update(
            {
                f"anchor_mapping_{key}": value
                for key, value in anchor_mapping.items()
            }
        )
        output.update(
            {
                f"semantic_auc_mapping_{key}": value
                for key, value in auc_mapping.items()
            }
        )
        rows.append(output)

    result = pd.DataFrame(rows)
    goal_condition = "semantic_goal_supervised"
    goal_probability = ensemble_probability[goal_condition]
    inference: dict[str, Any] = {}
    control_conditions = [
        condition for condition, _ in CONDITIONS if condition != goal_condition
    ]
    for offset, control in enumerate(control_conditions, start=1):
        difference = cluster_bootstrap_difference(
            test_frame,
            ensemble_probability[control],
            goal_probability,
            anchor_macro_f1,
            bootstrap_repetitions,
            seed + offset,
        )
        auc_difference = cluster_bootstrap_difference(
            test_frame,
            ensemble_probability[control],
            goal_probability,
            semantic_macro_auc_score,
            bootstrap_repetitions,
            seed + 100 + offset,
        )
        seed_difference = (
            trials.loc[trials["condition"] == goal_condition, "anchor_macro_f1"].to_numpy()
            - trials.loc[trials["condition"] == control, "anchor_macro_f1"].to_numpy()
        )
        seed_auc_difference = (
            trials.loc[
                trials["condition"] == goal_condition, "semantic_macro_auc"
            ].to_numpy()
            - trials.loc[
                trials["condition"] == control, "semantic_macro_auc"
            ].to_numpy()
        )
        seed_probe_difference = (
            trials.loc[
                trials["condition"] == goal_condition, "probe_slot_macro_f1"
            ].to_numpy()
            - trials.loc[
                trials["condition"] == control, "probe_slot_macro_f1"
            ].to_numpy()
        )
        seed_report_alignment_difference = (
            trials.loc[
                trials["condition"] == goal_condition,
                "in_situ_alignment_macro_signed_spearman",
            ].to_numpy()
            - trials.loc[
                trials["condition"] == control,
                "in_situ_alignment_macro_signed_spearman",
            ].to_numpy()
        )
        seed_report_probe_difference = (
            trials.loc[
                trials["condition"] == goal_condition,
                "in_situ_probe_goal_slot_macro_spearman",
            ].to_numpy()
            - trials.loc[
                trials["condition"] == control,
                "in_situ_probe_goal_slot_macro_spearman",
            ].to_numpy()
        )
        report_difference = cluster_bootstrap_report_score_difference(
            test_reports,
            ensemble_probability[control],
            goal_probability,
            confirmatory_self_report_alignment_score,
            bootstrap_repetitions,
            seed + 200 + offset,
        )
        report_probe_difference = cluster_bootstrap_report_score_difference(
            test_reports,
            ensemble_self_report_prediction[control],
            ensemble_self_report_prediction[goal_condition],
            self_report_probe_score,
            bootstrap_repetitions,
            seed + 300 + offset,
        )
        inference[control] = {
            "goal_minus_control_anchor_macro_f1": difference[0],
            "player_bootstrap_ci_low": difference[1],
            "player_bootstrap_ci_high": difference[2],
            "player_bootstrap_p_value": difference[3],
            "seed_difference_mean": float(np.mean(seed_difference)),
            "seed_sign_flip_p_value": ablation.paired_seed_sign_flip_p_value(seed_difference),
            "goal_minus_control_semantic_macro_auc": auc_difference[0],
            "semantic_auc_player_ci_low": auc_difference[1],
            "semantic_auc_player_ci_high": auc_difference[2],
            "semantic_auc_player_p_value": auc_difference[3],
            "semantic_auc_seed_difference_mean": float(np.mean(seed_auc_difference)),
            "semantic_auc_seed_sign_flip_p_value": ablation.paired_seed_sign_flip_p_value(
                seed_auc_difference
            ),
            "goal_minus_control_far_probe_slot_macro_f1": float(
                np.mean(seed_probe_difference)
            ),
            "far_probe_seed_difference_std": float(
                np.std(seed_probe_difference, ddof=1)
                if len(seed_probe_difference) > 1
                else 0.0
            ),
            "far_probe_seed_sign_flip_p_value": ablation.paired_seed_sign_flip_p_value(
                seed_probe_difference
            ),
            "goal_minus_control_in_situ_alignment": report_difference[0],
            "in_situ_alignment_player_ci_low": report_difference[1],
            "in_situ_alignment_player_ci_high": report_difference[2],
            "in_situ_alignment_player_p_value": report_difference[3],
            "in_situ_alignment_seed_difference_mean": float(
                np.mean(seed_report_alignment_difference)
            ),
            "in_situ_alignment_seed_sign_flip_p_value": ablation.paired_seed_sign_flip_p_value(
                seed_report_alignment_difference
            ),
            "goal_minus_control_in_situ_slot_probe_spearman": float(
                np.mean(seed_report_probe_difference)
            ),
            "ensemble_goal_minus_control_in_situ_slot_probe_spearman": report_probe_difference[
                0
            ],
            "in_situ_slot_probe_player_ci_low": report_probe_difference[1],
            "in_situ_slot_probe_player_ci_high": report_probe_difference[2],
            "in_situ_slot_probe_player_p_value": report_probe_difference[3],
            "in_situ_slot_probe_seed_sign_flip_p_value": ablation.paired_seed_sign_flip_p_value(
                seed_report_probe_difference
            ),
        }
        mask = result["condition"] == control
        for key, value in inference[control].items():
            result.loc[mask, key] = value

    anchor_test = test_frame["semantic_anchor"].to_numpy(dtype=int)
    joint = (anchor_test >= 0) & bundle.intention_mask[split.test]
    proxy_ceiling = {
        "training_proxy_vs_semantic_anchor_nmi": float(
            normalized_mutual_info_score(
                bundle.intention_target[split.test][joint], anchor_test[joint]
            )
        ),
        "training_proxy_vs_semantic_anchor_ami": float(
            adjusted_mutual_info_score(
                bundle.intention_target[split.test][joint], anchor_test[joint]
            )
        ),
        "joint_test_rows": int(np.sum(joint)),
    }
    return result, {
        "inference": inference,
        "proxy_cross_consistency": proxy_ceiling,
        "ensemble_probability": ensemble_probability,
        "ensemble_self_report_prediction": ensemble_self_report_prediction,
        "test_reports": test_reports,
    }


def run_experiment(
    args: argparse.Namespace,
    goal_loss_multiplier: float,
    development_selection: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    device = ablation.select_device(args.device)
    print(f"[device] {device}")
    print("[data] loading locked clean-ablation sample")
    frame = ablation.load_action_sample(
        args.database,
        args.sample_players,
        args.player_offset,
        args.action_per_class,
        args.max_gap_minutes,
    )
    split = ablation.make_split(frame, args.split_seed)
    dataset_fingerprint = ablation.frame_fingerprint(frame)
    split_fingerprint = stable_hash_arrays(split.train, split.validation, split.test)
    if (
        args.sample_players,
        args.player_offset,
        args.action_per_class,
        args.split_seed,
    ) == (2000, 2000, 8000, 2026):
        if dataset_fingerprint != LOCKED_DATASET_SHA256:
            raise RuntimeError("Locked sample fingerprint changed.")
        if split_fingerprint != LOCKED_SPLIT_SHA256:
            raise RuntimeError("Locked split fingerprint changed.")
    print(f"[data] rows={len(frame)} players={frame['pid'].nunique()}")
    print("[data] attaching disjoint steps 6--10")
    frame, horizon_diagnostics = load_far_horizon(
        frame, args.database, args.max_gap_minutes
    )
    print("[data] attaching explicit Wellbeing reports")
    frame = attach_wellbeing_reports(frame, args.database)
    frame, target_diagnostics = build_external_targets(frame)
    print("[data] matching independent in-situ self-report endpoints")
    in_situ_reports, in_situ_diagnostics = load_in_situ_self_reports(
        frame, split, args.database
    )
    early_anchor_support = assert_external_target_support(
        frame, split, "early_semantic_anchor"
    )
    anchor_support = assert_external_target_support(frame, split, "semantic_anchor")
    far_anchor_support = assert_external_target_support(
        frame, split, "far_semantic_anchor"
    )
    target_diagnostics["early_anchor_support_by_split"] = early_anchor_support
    target_diagnostics["anchor_support_by_split"] = anchor_support
    target_diagnostics["far_anchor_support_by_split"] = far_anchor_support
    print(json.dumps({**horizon_diagnostics, **target_diagnostics}, indent=2))

    bundle = ablation.build_multitask_bundle(frame, split)
    semantic_bundle = make_semantic_bundle(bundle, frame)
    input_fingerprint = stable_hash_arrays(bundle.input_matrix)
    target_fingerprint = stable_hash_arrays(
        bundle.intention_target,
        semantic_bundle.intention_target,
        semantic_bundle.intention_mask,
        frame["semantic_anchor"].to_numpy(dtype=np.int64),
        frame["far_semantic_anchor"].to_numpy(dtype=np.int64),
    )
    shuffled_bundle, shuffle_fingerprint = make_shuffled_bundle(
        semantic_bundle, split, args.split_seed + 7919
    )
    temporal_bundle, temporal_fingerprint = make_temporal_shift_bundle(
        semantic_bundle, frame, split
    )
    future_permutation_bundle, future_permutation_fingerprint = (
        make_future_window_permutation_bundle(
            semantic_bundle,
            semantic_bundle,
            frame,
            split,
            args.split_seed + 17011,
        )
    )
    action_frequency_bundle, action_frequency_fingerprint = (
        make_action_frequency_matched_bundle(
            semantic_bundle,
            semantic_bundle,
            frame,
            split,
            args.split_seed + 27017,
        )
    )
    condition_bundle = {
        "no_goal_supervision": bundle,
        "shuffled_semantic_goal": shuffled_bundle,
        "temporal_shift_goal": temporal_bundle,
        "future_window_permutation": future_permutation_bundle,
        "action_frequency_matched_proxy": action_frequency_bundle,
        "legacy_goal_supervised": bundle,
        "semantic_goal_supervised": semantic_bundle,
    }
    condition_target_fingerprints = {
        "no_goal_supervision": stable_hash_arrays(
            bundle.intention_target, bundle.intention_mask
        ),
        "shuffled_semantic_goal": shuffle_fingerprint,
        "temporal_shift_goal": temporal_fingerprint,
        "future_window_permutation": future_permutation_fingerprint,
        "action_frequency_matched_proxy": action_frequency_fingerprint,
        "legacy_goal_supervised": stable_hash_arrays(
            bundle.intention_target, bundle.intention_mask
        ),
        "semantic_goal_supervised": stable_hash_arrays(
            semantic_bundle.intention_target, semantic_bundle.intention_mask
        ),
    }
    if args.audit_only:
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            {
                "audit_only": True,
                "dataset_sha256": dataset_fingerprint,
                "split_sha256": split_fingerprint,
                "input_sha256": input_fingerprint,
                "external_targets_sha256": target_fingerprint,
                "horizon_diagnostics": horizon_diagnostics,
                "target_diagnostics": target_diagnostics,
                "in_situ_self_report_diagnostics": in_situ_diagnostics,
            },
        )

    y = ablation.labels_to_indices(frame["action"])
    base_data = architecture.build_data_from_components(
        frame,
        split,
        bundle,
        y,
        args.max_sequence_length,
        args.split_seed,
        device,
    )
    seeds = [args.split_seed + 1009 * (index + 1) for index in range(args.evaluation_seeds)]
    trial_rows: list[dict[str, Any]] = []
    stored_outputs: dict[str, list[dict[str, np.ndarray]]] = {
        condition: [] for condition, _ in CONDITIONS
    }
    checkpoint_staging = RESULTS / ".goal_checkpoints_staging"
    if checkpoint_staging.exists():
        shutil.rmtree(checkpoint_staging)
    checkpoint_staging.mkdir(parents=True)
    candidate = replace(
        BASE_CANDIDATE,
        weight_I=BASE_CANDIDATE.weight_I * goal_loss_multiplier,
    )
    all_rows = np.arange(len(frame), dtype=np.int64)
    for condition, active_modules in CONDITIONS:
        print(f"[train] {condition}")
        condition_data = architecture.replace_multitask_bundle(
            base_data, condition_bundle[condition]
        )
        for seed in seeds:
            model, training = architecture.train_one(
                condition_data,
                candidate,
                active_modules,
                seed,
                args.epochs,
                args.evaluation_interval,
                args.patience,
            )
            representation = predict_representations(
                model, condition_data, all_rows, candidate
            )
            validation_threshold = float(
                np.quantile(representation["probability"][split.validation].max(axis=1), 0.75)
            )
            metrics = evaluate_goal_output(
                frame,
                semantic_bundle,
                split.test,
                representation["probability"][split.test],
                validation_threshold,
            )
            metrics.update(downstream_probe_metrics(frame, split, representation, seed))
            self_report_metrics, self_report_prediction = in_situ_self_report_metrics(
                in_situ_reports, representation
            )
            metrics.update(self_report_metrics)
            trial_rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "goal_loss_multiplier": goal_loss_multiplier,
                    **asdict(candidate),
                    **training,
                    **metrics,
                }
            )
            stored_outputs[condition].append(
                {
                    "probability": representation["probability"][split.test].copy(),
                    "validation_probability": representation["probability"][split.validation].copy(),
                    "goal": representation["goal"][split.test].copy(),
                    "self_report_goal_slot_prediction": self_report_prediction.copy(),
                }
            )
            if condition == "semantic_goal_supervised":
                torch.save(
                    {
                        "candidate": asdict(candidate),
                        "configuration": condition,
                        "seed": seed,
                        "state_dict": {
                            key: value.detach().cpu()
                            for key, value in model.state_dict().items()
                        },
                    },
                    checkpoint_staging / f"Goal_{seed}.pt",
                )
            print(
                f"[seed] {condition} {seed} proxy-F1={metrics['proxy_macro_f1']:.3f} "
                f"anchor-F1={metrics['anchor_macro_f1']:.3f} "
                f"semantic-AUC={metrics['semantic_macro_auc']:.3f} "
                f"report-probe={metrics['in_situ_probe_goal_slot_macro_spearman']:.3f}"
            )
            del model, representation
            if device.type == "cuda":
                torch.cuda.empty_cache()

    trials = pd.DataFrame(trial_rows)
    results, aggregate = aggregate_results(
        trials,
        stored_outputs,
        frame,
        in_situ_reports,
        split,
        semantic_bundle,
        args.bootstrap_repetitions,
        args.split_seed + 50000,
    )
    cases = make_cases(
        frame.iloc[split.test].reset_index(drop=True),
        aggregate["ensemble_probability"]["semantic_goal_supervised"],
    )
    self_report_predictions = make_self_report_prediction_output(
        aggregate["test_reports"], aggregate["ensemble_self_report_prediction"]
    )
    parameter_count = int(
        sum(parameter.numel() for parameter in architecture.TemporalIBDNetwork(
            bundle.input_matrix.shape[1], len(ablation.LABELS), candidate
        ).parameters())
    )
    metadata: dict[str, Any] = {
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "duckdb": duckdb.__version__,
        "database": str(args.database.resolve()),
        "dataset_sha256": dataset_fingerprint,
        "split_sha256": split_fingerprint,
        "input_sha256": input_fingerprint,
        "external_targets_sha256": target_fingerprint,
        "shuffle_sha256": shuffle_fingerprint,
        "condition_target_sha256": condition_target_fingerprints,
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
        "trainable_parameters": parameter_count,
        "locked_hyperparameters": asdict(candidate),
        "goal_loss_multiplier": goal_loss_multiplier,
        "development_selection": development_selection,
        "epochs": args.epochs,
        "evaluation_seeds": seeds,
        "horizon_diagnostics": horizon_diagnostics,
        "target_diagnostics": target_diagnostics,
        "in_situ_self_report_diagnostics": in_situ_diagnostics,
        "proxy_cross_consistency": aggregate["proxy_cross_consistency"],
        "inference": aggregate["inference"],
        "direct_goal_self_report_available": False,
        "available_self_report_dimensions": [
            "Wellbeing",
            "Enjoyment",
            "Focus",
            "Autonomy",
            "Immersion",
            "Competence",
            "MoodWellbeing (independent mood_reported stream)",
        ],
        "semantic_claim_scope": (
            "Convergent validation of a behavior-grounded computational Goal variable using "
            "independent in-situ human-experience reports; not direct validation of human "
            "cognitive intention."
        ),
        "leakage_boundary": (
            "Cross-source endpoint anchors and steps 6--10 are never model inputs or neural-training "
            "targets. In-situ reports are strictly later than their matched state; no held-out "
            "test-player report enters neural training, probe fitting, or model selection. "
            "Training-player reports fit only the frozen linear probes, while every neural condition "
            "retains the identical standard Belief auxiliary task."
        ),
    }
    joblib.dump(base_data["tree_model"], checkpoint_staging / "tree_prior.joblib")
    (checkpoint_staging / "metadata.json").write_text(
        json.dumps(
            {
                "candidate": asdict(candidate),
                "seeds": seeds,
                "split_sha256": split_fingerprint,
                "input_sha256": input_fingerprint,
                "goal_loss_multiplier": goal_loss_multiplier,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    checkpoint_directory = RESULTS / "goal_checkpoints"
    if checkpoint_directory.exists():
        shutil.rmtree(checkpoint_directory)
    shutil.move(str(checkpoint_staging), str(checkpoint_directory))
    return (
        results,
        trials,
        cases,
        self_report_predictions,
        metadata,
    )


def format_number(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(format_number(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def write_report(
    results: pd.DataFrame,
    trials: pd.DataFrame,
    cases: pd.DataFrame,
    metadata: dict[str, Any],
    path: Path,
) -> None:
    evidence_columns = [
        "display_name",
        "proxy_top1_accuracy_mean",
        "proxy_macro_f1_mean",
        "proxy_nmi_mean",
        "anchor_top1_accuracy_mean",
        "anchor_macro_f1_mean",
        "anchor_nmi_mean",
        "semantic_macro_auc_mean",
        "downstream_restore_recovery_auc_mean",
        "anchor_mapping_exact_permutation_p_value",
        "semantic_auc_mapping_exact_permutation_p_value",
    ]
    stability_columns = [
        "display_name",
        "stability_pairwise_kappa_mean",
        "stability_pairwise_kappa_low",
        "stability_pairwise_kappa_high",
        "stability_pairwise_cka_mean",
        "stability_pairwise_cka_low",
        "stability_pairwise_cka_high",
    ]
    probe_columns = [
        "display_name",
        "probe_shared_macro_f1_mean",
        "probe_slot_macro_f1_mean",
        "probe_shared_plus_slot_macro_f1_mean",
        "probe_shared_plus_slot_increment_macro_f1_mean",
    ]
    self_report_columns = [
        "display_name",
        "in_situ_alignment_macro_signed_spearman_mean",
        "in_situ_probe_shared_macro_spearman_mean",
        "in_situ_probe_goal_slot_macro_spearman_mean",
        "in_situ_probe_shared_plus_goal_macro_spearman_mean",
        "in_situ_probe_goal_increment_spearman_mean",
        "in_situ_alignment_study_wellbeing_secondary_signed_spearman_mean",
    ]
    outcome_columns = ["condition"] + [
        f"semantic_auc_{goal}" for goal in GOALS
    ]
    inference_frame = pd.DataFrame.from_dict(metadata["inference"], orient="index").reset_index(
        names="control"
    )
    probe_inference_rows: list[dict[str, Any]] = []
    raw_seed_p_values = {
        control: values["in_situ_slot_probe_seed_sign_flip_p_value"]
        for control, values in metadata["inference"].items()
    }
    ordered_p = sorted(raw_seed_p_values.items(), key=lambda item: item[1])
    adjusted_p: dict[str, float] = {}
    running = 0.0
    for rank, (control, p_value) in enumerate(ordered_p):
        candidate = min(1.0, (len(ordered_p) - rank) * p_value)
        running = max(running, candidate)
        adjusted_p[control] = running
    for control, values in metadata["inference"].items():
        probe_inference_rows.append(
            {
                "control": CONDITION_DISPLAY[control],
                "ensemble_goal_minus_control_spearman": values[
                    "ensemble_goal_minus_control_in_situ_slot_probe_spearman"
                ],
                "player_cluster_ci_low": values["in_situ_slot_probe_player_ci_low"],
                "player_cluster_ci_high": values["in_situ_slot_probe_player_ci_high"],
                "player_cluster_p_value": values["in_situ_slot_probe_player_p_value"],
                "paired_seed_difference_mean": values[
                    "goal_minus_control_in_situ_slot_probe_spearman"
                ],
                "seed_sign_flip_p_value": raw_seed_p_values[control],
                "holm_adjusted_seed_p_value": adjusted_p[control],
            }
        )
    development_trials = pd.DataFrame(
        metadata.get("development_selection", {}).get("trials", [])
    )
    goal_row = results[results["condition"] == "semantic_goal_supervised"].iloc[0]
    semantic_trials = trials[trials["condition"] == "semantic_goal_supervised"]
    dimension_rows: list[dict[str, Any]] = []
    for dimension in SELF_REPORT_ENDPOINTS:
        column = f"in_situ_probe_goal_slot_{dimension.lower()}_spearman"
        dimension_rows.append(
            {
                "dimension": dimension,
                "independent_primary_endpoint": dimension
                in INDEPENDENT_SELF_REPORT_DIMENSIONS,
                "goal_slot_spearman_mean": float(semantic_trials[column].mean()),
                "goal_slot_spearman_std": float(semantic_trials[column].std(ddof=1)),
            }
        )
    hypothesis_rows: list[dict[str, Any]] = []
    for goal, dimension, expected_sign in [
        *SELF_REPORT_HYPOTHESES,
        *EXPLORATORY_SELF_REPORT_HYPOTHESES,
        SECONDARY_SELF_REPORT_HYPOTHESIS,
    ]:
        key = f"in_situ_alignment_{goal}_{dimension.lower()}"
        hypothesis_rows.append(
            {
                "goal": goal,
                "self_report": dimension,
                "expected_direction": "+" if expected_sign > 0 else "-",
                "analysis_role": (
                    "confirmatory independent"
                    if (goal, dimension, expected_sign) in SELF_REPORT_HYPOTHESES
                    else "secondary non-independent"
                    if (goal, dimension, expected_sign) == SECONDARY_SELF_REPORT_HYPOTHESIS
                    else "exploratory independent"
                ),
                "rho_mean": float(semantic_trials[f"{key}_rho"].mean()),
                "signed_rho_mean": float(
                    semantic_trials[f"{key}_signed_spearman"].mean()
                ),
                "signed_rho_std": float(
                    semantic_trials[f"{key}_signed_spearman"].std(ddof=1)
                ),
            }
        )
    control_conditions = [
        condition for condition, _ in CONDITIONS if condition != "semantic_goal_supervised"
    ]
    stability_supported = (
        goal_row["stability_pairwise_kappa_mean"] >= 0.60
        and goal_row["stability_pairwise_cka_mean"] >= 0.80
    )
    anchor_supported = all(
        metadata["inference"][control]["player_bootstrap_ci_low"] > 0
        for control in control_conditions
    )
    semantic_supported = goal_row["semantic_macro_auc_mean"] > 0.60
    self_report_probe_supported = all(
        metadata["inference"][control]["in_situ_slot_probe_player_ci_low"] > 0
        and metadata["inference"][control]["in_situ_slot_probe_player_p_value"] < 0.05
        for control in control_conditions
    ) and all(value < 0.05 for value in adjusted_p.values())
    report_alignment_supported = (
        goal_row["in_situ_alignment_macro_signed_spearman_mean"] > 0
        and all(
            metadata["inference"][control]["in_situ_alignment_player_ci_low"] > 0
            for control in control_conditions
        )
    )
    restore_alignment = goal_row[
        "in_situ_alignment_study_wellbeing_secondary_signed_spearman_mean"
    ]
    computational_supported = (
        stability_supported
        and anchor_supported
        and semantic_supported
        and self_report_probe_supported
    )
    indirect_conclusion = (
        "The evidence supports a narrow computational Goal-semantics claim: the supervised Goal "
        "slot is stable, aligns with independent behavioral endpoints, and carries additional "
        "held-out human-report information beyond unsupervised and shuffled slots; its gain over "
        "the legacy Goal slot is seed-consistent but less certain at the player-population level."
        if computational_supported
        else "The evidence is mixed even for the narrow computational Goal-semantics claim."
    )
    direct_annotation_decision = "No direct human Goal labels or contemporaneous Goal self-reports are available."
    annotation_section = [
        "## Direct Human Goal Validation",
        "",
        direct_annotation_decision,
        "A purpose-built human-subject study would address a different psychological question; it is "
        "outside the empirical claim of this computational validation.\n",
    ]
    cognitive_boundary = (
        "The available questionnaire dimensions do not directly ask Goal or intention, and the sole "
        "confirmatory independent mood-report direction is not supported. The computational Goal "
        "proxy is therefore evaluated only through the four-part functional evidence chain; no "
        "psychological construct-validity or subjective-intention claim is made."
        if not report_alignment_supported
        else "The independent mood-report direction is supported, but no direct human Goal labels "
        "or contemporaneous Goal self-reports are available. The computational Goal proxy remains "
        "an operational representation, not a psychological construct-validity claim."
    )
    lines = [
        "# Goal-Semantics Validation",
        "",
        "## Claim Boundary",
        "",
        "The dataset contains repeated self-reports for Wellbeing, Enjoyment, Focus, "
        "Autonomy, Immersion, and Competence, but no direct question asking the player's "
        "current goal or intention. Accordingly, this experiment evaluates a computational, "
        "behavior-grounded Goal variable through convergent indirect evidence. It does not "
        "claim direct access to human cognitive intention.",
        "",
        f"**Indirect computational evidence:** {indirect_conclusion}",
        "",
        f"**Direct human-label boundary:** {direct_annotation_decision}",
        "",
        f"**Cognitive-intention boundary:** {cognitive_boundary}",
        "",
        "## Locked Protocol",
        "",
        f"- Dataset fingerprint: `{metadata['dataset_sha256']}`",
        f"- Split fingerprint: `{metadata['split_sha256']}`",
        f"- Rows / players: {metadata['rows']} / {metadata['players']}",
        f"- Player-disjoint split rows: {json.dumps(metadata['split_rows'])}",
        f"- Fixed trainable parameters: {metadata['trainable_parameters']}",
        f"- Fixed hyperparameters: {json.dumps(metadata['locked_hyperparameters'])}",
        f"- Selected Goal-loss multiplier: {metadata['goal_loss_multiplier']}",
        "- Goal-loss strength was selected only on eligible-player hash ranks 1--2000, "
        "which are disjoint from the formal ranks 2001--4000.",
        f"- Epochs / seeds: {metadata['epochs']} / {len(metadata['evaluation_seeds'])}",
        "- Conditions differ only in Goal supervision: no-loss unconstrained slot, random/shuffled "
        "labels, temporal shift, future-window permutation, action-frequency-matched pseudo proxy, "
        "legacy future proxy, or high-precision semantic proxy.",
        "- Confidence filtering uses the 75th percentile of validation confidence and is "
        "reported with retained test coverage.",
        "- Every supervised behavior target and every attached future horizon occurs at a "
        "strictly later timestamp; equal-timestamp event pairs are excluded.",
        f"- Leakage boundary: {metadata['leakage_boundary']}",
        "",
        "### Development Selection",
        "",
        markdown_table(development_trials)
        if not development_trials.empty
        else "Development selection details were not recorded.",
        "",
        "## Data Support",
        "",
        f"```json\n{json.dumps(metadata['horizon_diagnostics'], indent=2)}\n```",
        "",
        f"```json\n{json.dumps(metadata['target_diagnostics'], indent=2)}\n```",
        "",
        f"```json\n{json.dumps(metadata['in_situ_self_report_diagnostics'], indent=2)}\n```",
        "",
        "## Convergent Semantic Evidence",
        "",
        markdown_table(results[evidence_columns]),
        "",
        "Training-proxy metrics use action trajectories at steps 2--5. Semantic-anchor "
        "metrics use parallel endpoint/event proxies in that horizon plus the most recent "
        "explicit Wellbeing report. Semantic AUC is the mean of five one-versus-proxy AUCs; "
        "restore-wellbeing semantics are evaluated as alignment with a recent low Wellbeing "
        "report. Future recovery is reported separately as a downstream attainment outcome, "
        "because having a goal does not imply that the goal is achieved.",
        "",
        "### Outcome-wise AUC",
        "",
        markdown_table(trials[outcome_columns].groupby("condition", as_index=False).mean(numeric_only=True)),
        "",
        "## Indirect In-situ Human-report Probes",
        "",
        markdown_table(results[self_report_columns]),
        "",
        "Each questionnaire response is matched to the nearest sampled behavioral state that "
        f"occurred strictly earlier and within {IN_SITU_REPORT_MAX_GAP_MINUTES} minutes. A state "
        "contributes at most one report per dimension. Frozen Ridge probes are fitted only on "
        "training-player reports and evaluated on held-out test players; no report endpoint is "
        "used for Goal-loss selection. The primary macro averages exclude Wellbeing because a "
        "recent `study_prompt_answered` Wellbeing report participates in the restore-wellbeing proxy "
        "definition. Enjoyment, Focus, Autonomy, Immersion, Competence, and the non-overlapping "
        "`mood_reported` Wellbeing stream are independent external endpoints.",
        "",
        "### Capacity-matched Probe Inference",
        "",
        markdown_table(pd.DataFrame(probe_inference_rows)),
        "",
        "The ensemble comparison and its confidence interval use player-cluster resampling of the "
        "held-out reports. The paired-seed sign-flip test is a complementary optimization-stability "
        "check; Holm adjustment covers all prespecified capacity-matched controls. Every control-specific "
        "interval and seed-level contrast is retained, so evidence for semantic supervision is judged "
        "against the complete negative-control family rather than a single shuffled baseline.",
        "",
        "### Confirmatory And Exploratory Directional Checks",
        "",
        markdown_table(pd.DataFrame(hypothesis_rows)),
        "",
        "Positive signed rho means that a Goal probability follows the stated construct direction. "
        "The sole confirmatory directional endpoint is the inverse association between "
        "restore-wellbeing probability and the independent `mood_reported` Wellbeing stream. The "
        "seven study-prompt associations are explicitly exploratory. Restore-wellbeing versus "
        "study-prompt Wellbeing is reported separately as a non-independent sensitivity analysis.",
        "",
        "### Dimension-wise Frozen Goal-slot Probe",
        "",
        markdown_table(pd.DataFrame(dimension_rows)),
        "",
        "## Cross-Seed Stability",
        "",
        markdown_table(results[stability_columns]),
        "",
        "Kappa measures agreement of fixed semantic class predictions; linear CKA measures "
        "representational similarity of the 32-dimensional Goal slot. Intervals are the "
        "2.5th and 97.5th percentiles across all seed pairs and are descriptive.",
        "",
        "## Frozen Downstream Ablation",
        "",
        markdown_table(results[probe_columns]),
        "",
        "Identical class-balanced logistic probes are fitted on training-player steps 6--10 "
        "outcomes after neural weights are frozen. Those far-horizon outcomes never enter "
        "neural training. The capacity-matched comparison of interest is the 32-dimensional "
        "Goal slot versus the corresponding unconstrained, shuffled, temporally shifted, future-window "
        "permuted, action-frequency-matched, and legacy slots; "
        "shared and shared-plus-slot probes are retained as secondary diagnostics.",
        "",
        "## Player-Clustered Inference",
        "",
        markdown_table(inference_frame),
        "",
        f"Cross-proxy consistency: `{json.dumps(metadata['proxy_cross_consistency'])}`.",
        "",
        "## Auditable Cases",
        "",
        markdown_table(cases),
        "",
        "Cases are selected after evaluation only for interpretation. They are not used in "
        "training, model selection, threshold selection, or statistical inference.",
        "",
        *annotation_section,
        "",
        "## Interpretation",
        "",
        indirect_conclusion,
        direct_annotation_decision,
        cognitive_boundary,
        "The restore-wellbeing/Wellbeing signed alignment is "
        f"{restore_alignment:.4f}, but it is explicitly non-independent and cannot be used as the "
        "primary construct-validity result. Future recovery remains an attainment outcome rather "
        "than evidence that a cognitive goal was observed.",
        "Proxy, stability, and probe results remain functional evidence for an operational computational "
        "representation; psychological construct validity and subjective-intention inference are outside "
        "the empirical claim.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_results(results: pd.DataFrame, trials: pd.DataFrame, output: Path) -> None:
    """Quantitative-grid figure for indirect computational Goal validation."""

    palette = {
        "no_goal_supervision": "#8C8C8C",
        "shuffled_semantic_goal": "#D79A45",
        "temporal_shift_goal": "#C65A5A",
        "future_window_permutation": "#9B72AA",
        "action_frequency_matched_proxy": "#4F8C9A",
        "legacy_goal_supervised": "#6889A6",
        "semantic_goal_supervised": "#2B7A78",
    }
    order = [condition for condition, _ in CONDITIONS]
    short_labels = [str(index) for index in range(1, len(order) + 1)]
    fig, axes = plt.subplots(2, 3, figsize=(8.35, 5.8), constrained_layout=True)

    metric_names = ["anchor_macro_f1", "anchor_nmi", "semantic_macro_auc"]
    metric_labels = ["Anchor\nMacro-F1", "Anchor\nNMI", "Semantic\nmacro-AUC"]
    x = np.arange(len(metric_names))
    width = min(0.18, 0.82 / len(order))
    for offset, condition in enumerate(order):
        subset = trials[trials["condition"] == condition]
        means = [subset[metric].mean() for metric in metric_names]
        errors = [subset[metric].std(ddof=1) for metric in metric_names]
        axes[0, 0].bar(
            x + (offset - (len(order) - 1) / 2) * width,
            means,
            width,
            yerr=errors,
            capsize=2,
            color=palette[condition],
            label=f"{offset + 1}  {CONDITION_DISPLAY[condition]}",
            edgecolor="white",
            linewidth=0.4,
        )
    axes[0, 0].set_xticks(x, metric_labels)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_ylabel("Score")
    axes[0, 0].set_title("a  Convergent semantic evidence", loc="left", fontweight="bold")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        ncol=3,
        fontsize=8.0,
        loc="outside upper center",
        columnspacing=1.2,
        handletextpad=0.5,
    )

    condition_positions = np.arange(len(order))
    for position, condition in zip(condition_positions, order, strict=True):
        subset = trials[trials["condition"] == condition]
        axes[0, 1].errorbar(
            position,
            subset["in_situ_alignment_macro_signed_spearman"].mean(),
            yerr=subset["in_situ_alignment_macro_signed_spearman"].std(ddof=1),
            fmt="o",
            color=palette[condition],
            ecolor=palette[condition],
            capsize=2,
            markersize=4.5,
        )
    axes[0, 1].axhline(0, color="#777777", linestyle="--", linewidth=0.8)
    axes[0, 1].set_xticks(condition_positions, short_labels)
    axes[0, 1].set_xlabel("Condition (A legend order)")
    axes[0, 1].set_ylabel("Mean signed Spearman rho")
    axes[0, 1].set_title("b  Mood-report alignment", loc="left", fontweight="bold")

    for position, condition in zip(condition_positions, order, strict=True):
        subset = trials[trials["condition"] == condition]
        axes[0, 2].errorbar(
            position,
            subset["in_situ_probe_goal_slot_macro_spearman"].mean(),
            yerr=subset["in_situ_probe_goal_slot_macro_spearman"].std(ddof=1),
            fmt="o",
            color=palette[condition],
            ecolor=palette[condition],
            capsize=2,
            markersize=4.5,
        )
    axes[0, 2].axhline(0, color="#777777", linestyle="--", linewidth=0.8)
    axes[0, 2].set_xticks(condition_positions, short_labels)
    axes[0, 2].set_xlabel("Condition (A legend order)")
    axes[0, 2].set_ylabel("Held-out probe Spearman rho")
    axes[0, 2].set_title("c  Frozen self-report probe", loc="left", fontweight="bold")

    goal_trial = trials[trials["condition"] == "semantic_goal_supervised"]
    auc_mean = [goal_trial[f"semantic_auc_{goal}"].mean() for goal in GOALS]
    auc_std = [goal_trial[f"semantic_auc_{goal}"].std(ddof=1) for goal in GOALS]
    goal_labels = [GOAL_DISPLAY[goal] for goal in GOALS]
    y = np.arange(len(GOALS))
    axes[1, 0].errorbar(
        auc_mean,
        y,
        xerr=auc_std,
        fmt="o",
        color=palette["semantic_goal_supervised"],
        ecolor="#7DAAA8",
        capsize=2,
        markersize=4,
    )
    axes[1, 0].axvline(0.5, color="#777777", linestyle="--", linewidth=0.8)
    axes[1, 0].set_yticks(y, goal_labels)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlim(0.35, 1.0)
    axes[1, 0].set_xlabel("Proxy AUROC")
    axes[1, 0].set_title("d  Goal-specific proxy alignment", loc="left", fontweight="bold")

    stability_metrics_to_plot = [
        ("stability_pairwise_kappa_mean", "Prediction\nKappa"),
        ("stability_pairwise_cka_mean", "Latent\nCKA"),
    ]
    sx = np.arange(len(stability_metrics_to_plot))
    for offset, condition in enumerate(order):
        row = results[results["condition"] == condition].iloc[0]
        values = [row[column] for column, _ in stability_metrics_to_plot]
        axes[1, 1].bar(
            sx + (offset - (len(order) - 1) / 2) * width,
            values,
            width,
            color=palette[condition],
            edgecolor="white",
            linewidth=0.4,
        )
    axes[1, 1].set_xticks(sx, [label for _, label in stability_metrics_to_plot])
    axes[1, 1].set_ylim(-0.05, 1)
    axes[1, 1].set_ylabel("Pairwise agreement")
    axes[1, 1].set_title("e  Cross-seed stability", loc="left", fontweight="bold")

    px = np.arange(len(order))
    slot_mean = [
        trials.loc[trials["condition"] == condition, "probe_slot_macro_f1"].mean()
        for condition in order
    ]
    slot_std = [
        trials.loc[trials["condition"] == condition, "probe_slot_macro_f1"].std(ddof=1)
        for condition in order
    ]
    for position, condition, mean, error in zip(
        px, order, slot_mean, slot_std, strict=True
    ):
        axes[1, 2].errorbar(
            position,
            mean,
            yerr=error,
            fmt="o",
            color=palette[condition],
            ecolor=palette[condition],
            capsize=2,
            markersize=5,
        )
    axes[1, 2].set_xticks(px, short_labels)
    axes[1, 2].set_xlabel("Condition (A legend order)")
    axes[1, 2].set_ylabel("Far-horizon slot Macro-F1")
    axes[1, 2].set_title(
        "f  Capacity-matched far probe", loc="left", fontweight="bold"
    )

    for axis in axes.flat:
        axis.grid(axis="y", color="#E7E7E7", linewidth=0.6, zorder=0)
        axis.set_axisbelow(True)
        axis.tick_params(width=0.7, length=3)
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_outputs(
    results: pd.DataFrame,
    trials: pd.DataFrame,
    cases: pd.DataFrame,
    self_report_predictions: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    paths = {
        "results": RESULTS / "goal_validation_results.csv",
        "trials": RESULTS / "goal_validation_trials.csv",
        "cases": RESULTS / "goal_validation_cases.csv",
        "self_report_predictions": RESULTS
        / "goal_validation_self_report_predictions.parquet",
        "report": RESULTS / "goal_validation_report.md",
        "figure": RESULTS / "goal_validation",
    }
    results.to_csv(paths["results"], index=False)
    trials.to_csv(paths["trials"], index=False)
    cases.to_csv(paths["cases"], index=False)
    self_report_predictions.to_parquet(paths["self_report_predictions"], index=False)
    write_report(results, trials, cases, metadata, paths["report"])
    plot_results(results, trials, paths["figure"])
    if MPL_CACHE.exists():
        shutil.rmtree(MPL_CACHE)
    print("[done] canonical outputs")
    for path in [
        paths["results"],
        paths["trials"],
        paths["cases"],
        paths["self_report_predictions"],
        paths["report"],
        paths["figure"].with_suffix(".png"),
        paths["figure"].with_suffix(".svg"),
        paths["figure"].with_suffix(".pdf"),
    ]:
        print(f"  - {path}")


def main() -> None:
    args = parse_args()
    if args.plot_only:
        results = pd.read_csv(RESULTS / "goal_validation_results.csv")
        trials = pd.read_csv(RESULTS / "goal_validation_trials.csv")
        output = RESULTS / "goal_validation"
        plot_results(results, trials, output)
        if MPL_CACHE.exists():
            shutil.rmtree(MPL_CACHE)
        print(f"[plot-only] {output.with_suffix('.pdf')}")
        return
    if args.audit_only:
        multiplier = args.goal_loss_multiplier or 1.0
        development_selection: dict[str, Any] = {
            "skipped_for_audit_only": True,
            "selected_goal_loss_multiplier": multiplier,
        }
    elif args.goal_loss_multiplier is not None:
        multiplier = float(args.goal_loss_multiplier)
        development_selection = {
            "override": True,
            "selected_goal_loss_multiplier": multiplier,
        }
    else:
        multiplier, development_selection = select_goal_loss_multiplier(
            args, ablation.select_device(args.device)
        )
    if args.selection_only:
        print(json.dumps(development_selection, indent=2))
        print("[selection-only] no result files were written")
        return
    (
        results,
        trials,
        cases,
        self_report_predictions,
        metadata,
    ) = run_experiment(args, multiplier, development_selection)
    if args.audit_only:
        print("[audit-only] no result files were written")
        return
    write_outputs(
        results,
        trials,
        cases,
        self_report_predictions,
        metadata,
    )


if __name__ == "__main__":
    main()
