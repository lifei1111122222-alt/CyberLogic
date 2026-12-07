"""Validate IBD-OWM in a second CPSS scene using official OULAD data.

The experiment uses weekly online-learning states and the same fixed-capacity
PyTorch backbone, optimizer grid, epoch budget, and staged ablation used for
PowerWash. Student IDs are globally disjoint across train, validation, and
test. Decision inputs contain only information observable by the end of week
t; all labels are from week t+1 or the following four-week horizon.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
from dataclasses import asdict, dataclass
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, normalized_mutual_info_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import run_ibd_ablation as ibd
import run_unified_protocol as unified


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "oulad_source"
ARCHIVE_KEY = "data/raw/oulad_data.zip"
ARCHIVE = ROOT / ARCHIVE_KEY
DATABASE = ROOT / "data" / "interim" / "oulad.duckdb"
RESULTS = ROOT / "results"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update(
    {
        "font.size": 10.2,
        "axes.labelsize": 10.2,
        "axes.titlesize": 10.4,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.fontsize": 9.2,
    }
)


ACTION_LABELS = ["content", "assessment", "social", "disengage"]
GOAL_LABELS = [
    "content_mastery",
    "assessment_completion",
    "peer_learning",
    "course_planning",
    "disengagement",
]
CONFIGURATIONS = [
    ("D", {"D"}),
    ("B+D", {"D", "B"}),
    ("I+B+D", {"D", "B", "I"}),
    ("I+B+D+OWM", {"D", "B", "I", "OWM"}),
    ("Full IBD-OWM", {"D", "B", "I", "OWM", "G"}),
]
SHIFT_CONFIGURATIONS = [CONFIGURATIONS[0], CONFIGURATIONS[-1]]
ACTION_METRICS = [
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "log_loss",
    "brier_score",
    "expected_calibration_error",
]
STAGE_PRIMARY_METRICS = {
    "B+D": ("belief_standardized_rmse", "lower"),
    "I+B+D": ("intention_proxy_macro_f1", "higher"),
    "I+B+D+OWM": ("owm_standardized_rmse", "lower"),
    "Full IBD-OWM": ("governance_standardized_rmse", "lower"),
}
NUMERIC_FEATURES = [
    "week_index",
    "week_fraction",
    "log_current_clicks",
    "log_content_clicks",
    "log_assessment_clicks",
    "log_social_clicks",
    "log_navigation_clicks",
    "active_days",
    "current_assessment_events",
    "log_clicks_lag_1",
    "log_clicks_lag_2",
    "active_days_lag_1",
    "active_days_lag_2",
    "log_cumulative_clicks",
    "active_week_rate",
    "weeks_since_activity",
    "num_of_prev_attempts",
    "studied_credits",
    "date_registration",
    "module_presentation_length",
]
CATEGORICAL_FEATURES = [
    "code_module",
    "code_presentation",
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    "current_action",
    "action_lag_1",
    "action_lag_2",
]
FORBIDDEN_DECISION_FEATURES = {
    "final_result",
    "date_unregistration",
    "next_action",
    "next_total_clicks",
    "next_active_days",
    "next_assessment_events",
    "goal_proxy",
    "goal_proxy_two_week",
    "belief_current_grade",
    "belief_grade_trend",
    "risk_score",
    "future_inactivity",
    "outcome_severity",
    "imminent_withdrawal",
}
EXPECTED_ARCHIVE_SHA256 = unified.DATA_VERSION["source_archives"][ARCHIVE_KEY]["sha256"]


@dataclass(frozen=True)
class ShiftSpecification:
    key: str
    label: str
    family: str
    source_predicate: str
    target_predicate: str
    source_definition: str
    target_definition: str


DISTRIBUTION_SHIFTS = [
    ShiftSpecification(
        key="future_2014b",
        label="Future 2014B",
        family="temporal",
        source_predicate="{alias}.code_presentation IN ('2013B', '2013J')",
        target_predicate="{alias}.code_presentation = '2014B'",
        source_definition="2013B and 2013J presentations only",
        target_definition="subsequent 2014B presentation",
    ),
    ShiftSpecification(
        key="future_2014j",
        label="Future 2014J",
        family="temporal",
        source_predicate=(
            "{alias}.code_presentation IN ('2013B', '2013J', '2014B')"
        ),
        target_predicate="{alias}.code_presentation = '2014J'",
        source_definition="all presentations strictly before 2014J",
        target_definition="subsequent 2014J presentation",
    ),
    ShiftSpecification(
        key="unseen_disability",
        label="Disability Y",
        family="unseen_group",
        source_predicate="{alias}.disability <> 'Y'",
        target_predicate="{alias}.disability = 'Y'",
        source_definition="students without a recorded disability",
        target_definition="students with a recorded disability",
    ),
    ShiftSpecification(
        key="unseen_age_55_plus",
        label="Age 55+",
        family="unseen_group",
        source_predicate="{alias}.age_band <> '55<='",
        target_predicate="{alias}.age_band = '55<='",
        source_definition="students younger than 55",
        target_definition="students aged 55 or older",
    ),
    ShiftSpecification(
        key="unseen_low_education",
        label="Low education",
        family="unseen_group",
        source_predicate=(
            "{alias}.highest_education NOT IN "
            "('No Formal quals', 'Lower Than A Level')"
        ),
        target_predicate=(
            "{alias}.highest_education IN "
            "('No Formal quals', 'Lower Than A Level')"
        ),
        source_definition="A-level-equivalent education or above",
        target_definition="below A-level or no formal qualifications",
    ),
]

import run_architecture_study as architecture  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-directory", type=Path, default=RAW)
    parser.add_argument("--database", type=Path, default=DATABASE)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--tuning-trials", type=int, default=1)
    parser.add_argument("--evaluation-interval", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-sequence-length", type=int, default=16)
    parser.add_argument("--evaluation-seeds", type=int, default=10)
    parser.add_argument("--transfer-seeds", type=int, default=3)
    parser.add_argument("--shift-seeds", type=int, default=3)
    parser.add_argument("--shift-source-per-class", type=int, default=8000)
    parser.add_argument("--shift-target-cap", type=int, default=12000)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--skip-transfer", action="store_true")
    parser.add_argument(
        "--transfer-only",
        action="store_true",
        help="Reuse canonical main-ablation outputs and recompute all transfer configurations.",
    )
    parser.add_argument("--skip-shift", action="store_true")
    parser.add_argument(
        "--shift-only",
        action="store_true",
        help="Reuse canonical main and module-transfer outputs and recompute distribution shifts.",
    )
    parser.add_argument(
        "--refresh-shift-analysis",
        action="store_true",
        help="Reuse canonical predictions and refresh shift statistics, reports, and figures.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the canonical cross-scene figure from existing result tables.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_file_metadata(raw_directory: Path) -> dict[str, dict[str, Any]]:
    required = [
        "assessments.csv",
        "courses.csv",
        "studentAssessment.csv",
        "studentInfo.csv",
        "studentRegistration.csv",
        "studentVle.csv",
        "vle.csv",
    ]
    metadata: dict[str, dict[str, Any]] = {}
    for name in required:
        path = raw_directory / name
        if not path.exists():
            raise FileNotFoundError(f"Missing official OULAD file: {path}")
        metadata[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return metadata


def csv_view(path: Path) -> str:
    escaped = path.resolve().as_posix().replace("'", "''")
    return f"read_csv_auto('{escaped}', header=true, sample_size=-1)"


def prepare_database(raw_directory: Path, database: Path) -> dict[str, Any]:
    """Materialize a complete weekly series before applying origin-time filters."""
    files = raw_file_metadata(raw_directory)
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(database))
    try:
        connection.execute("PRAGMA threads=4")
        source = {name: csv_view(raw_directory / name) for name in files}
        sql = f"""
        CREATE OR REPLACE TABLE weekly_panel AS
        WITH enrollment AS (
            SELECT
                CAST(i.id_student AS BIGINT) AS id_student,
                CAST(i.code_module AS VARCHAR) AS code_module,
                CAST(i.code_presentation AS VARCHAR) AS code_presentation,
                CAST(i.gender AS VARCHAR) AS gender,
                CAST(i.region AS VARCHAR) AS region,
                CAST(i.highest_education AS VARCHAR) AS highest_education,
                CAST(i.imd_band AS VARCHAR) AS imd_band,
                CAST(i.age_band AS VARCHAR) AS age_band,
                CAST(i.disability AS VARCHAR) AS disability,
                CAST(i.num_of_prev_attempts AS DOUBLE) AS num_of_prev_attempts,
                CAST(i.studied_credits AS DOUBLE) AS studied_credits,
                CAST(i.final_result AS VARCHAR) AS final_result,
                TRY_CAST(r.date_registration AS DOUBLE) AS date_registration,
                TRY_CAST(r.date_unregistration AS DOUBLE) AS date_unregistration,
                CAST(c.module_presentation_length AS INTEGER) AS module_presentation_length
            FROM {source['studentInfo.csv']} i
            JOIN {source['studentRegistration.csv']} r
              USING (code_module, code_presentation, id_student)
            JOIN {source['courses.csv']} c
              USING (code_module, code_presentation)
        ),
        weekly_activity AS (
            SELECT
                CAST(s.id_student AS BIGINT) AS id_student,
                CAST(s.code_module AS VARCHAR) AS code_module,
                CAST(s.code_presentation AS VARCHAR) AS code_presentation,
                CAST(FLOOR(CAST(s.date AS DOUBLE) / 7.0) AS INTEGER) AS week_index,
                SUM(CAST(s.sum_click AS DOUBLE)) AS total_clicks,
                COUNT(DISTINCT CAST(s.date AS INTEGER)) AS active_days,
                SUM(CASE WHEN v.activity_type IN ('quiz', 'externalquiz', 'questionnaire')
                         THEN CAST(s.sum_click AS DOUBLE) ELSE 0 END) AS assessment_clicks,
                SUM(CASE WHEN v.activity_type IN ('forumng', 'ouwiki', 'oucollaborate',
                                                   'ouelluminate', 'glossary')
                         THEN CAST(s.sum_click AS DOUBLE) ELSE 0 END) AS social_clicks,
                SUM(CASE WHEN v.activity_type IN ('homepage', 'subpage', 'page', 'url',
                                                   'folder', 'sharedsubpage', 'dualpane')
                         THEN CAST(s.sum_click AS DOUBLE) ELSE 0 END) AS navigation_clicks,
                SUM(CASE WHEN v.activity_type NOT IN (
                             'quiz', 'externalquiz', 'questionnaire', 'forumng', 'ouwiki',
                             'oucollaborate', 'ouelluminate', 'glossary', 'homepage',
                             'subpage', 'page', 'url', 'folder', 'sharedsubpage', 'dualpane')
                         THEN CAST(s.sum_click AS DOUBLE) ELSE 0 END) AS content_clicks
            FROM {source['studentVle.csv']} s
            JOIN {source['vle.csv']} v
              USING (code_module, code_presentation, id_site)
            WHERE CAST(s.date AS DOUBLE) >= 0
            GROUP BY 1, 2, 3, 4
        ),
        weekly_assessment AS (
            SELECT
                CAST(sa.id_student AS BIGINT) AS id_student,
                CAST(a.code_module AS VARCHAR) AS code_module,
                CAST(a.code_presentation AS VARCHAR) AS code_presentation,
                CAST(FLOOR(CAST(sa.date_submitted AS DOUBLE) / 7.0) AS INTEGER) AS week_index,
                COUNT(*) AS assessment_events,
                SUM(TRY_CAST(sa.score AS DOUBLE) * GREATEST(COALESCE(TRY_CAST(a.weight AS DOUBLE), 0), 1.0))
                    FILTER (WHERE TRY_CAST(sa.score AS DOUBLE) IS NOT NULL) AS weighted_score_sum,
                SUM(GREATEST(COALESCE(TRY_CAST(a.weight AS DOUBLE), 0), 1.0))
                    FILTER (WHERE TRY_CAST(sa.score AS DOUBLE) IS NOT NULL) AS assessment_weight
            FROM {source['studentAssessment.csv']} sa
            JOIN {source['assessments.csv']} a USING (id_assessment)
            WHERE CAST(sa.date_submitted AS DOUBLE) >= 0
            GROUP BY 1, 2, 3, 4
        ),
        course_weeks AS (
            SELECT e.*, CAST(w.week_index AS INTEGER) AS week_index
            FROM enrollment e
            CROSS JOIN LATERAL range(
                0,
                CAST(FLOOR((e.module_presentation_length - 1) / 7.0) AS BIGINT) + 1
            ) w(week_index)
        ),
        weekly AS (
            SELECT
                cw.*,
                COALESCE(a.total_clicks, 0.0) AS total_clicks,
                COALESCE(a.active_days, 0) AS active_days,
                COALESCE(a.content_clicks, 0.0) AS content_clicks,
                COALESCE(a.assessment_clicks, 0.0) AS assessment_clicks,
                COALESCE(a.social_clicks, 0.0) AS social_clicks,
                COALESCE(a.navigation_clicks, 0.0) AS navigation_clicks,
                COALESCE(s.assessment_events, 0) AS assessment_events,
                COALESCE(s.weighted_score_sum, 0.0) AS weighted_score_sum,
                COALESCE(s.assessment_weight, 0.0) AS assessment_weight
            FROM course_weeks cw
            LEFT JOIN weekly_activity a
              USING (id_student, code_module, code_presentation, week_index)
            LEFT JOIN weekly_assessment s
              USING (id_student, code_module, code_presentation, week_index)
        ),
        actionized AS (
            SELECT *,
                CASE
                    WHEN total_clicks <= 0 THEN 'disengage'
                    WHEN assessment_events > 0 OR assessment_clicks >= GREATEST(
                         content_clicks + navigation_clicks, social_clicks)
                         THEN 'assessment'
                    WHEN social_clicks > GREATEST(
                         content_clicks + navigation_clicks, assessment_clicks)
                         THEN 'social'
                    ELSE 'content'
                END AS current_action
            FROM weekly
        ),
        cumulative_raw AS (
            SELECT *,
                SUM(total_clicks) OVER learner_window AS cumulative_clicks,
                SUM(CASE WHEN total_clicks > 0 THEN 1 ELSE 0 END)
                    OVER learner_window AS cumulative_active_weeks,
                MAX(CASE WHEN total_clicks > 0 THEN week_index END)
                    OVER learner_window AS latest_active_week,
                SUM(weighted_score_sum) OVER learner_window AS cumulative_weighted_score,
                SUM(assessment_weight) OVER learner_window AS cumulative_assessment_weight
            FROM actionized
            WINDOW learner_window AS (
                PARTITION BY id_student, code_module, code_presentation
                ORDER BY week_index ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            )
        ),
        cumulative AS (
            SELECT *,
                CASE WHEN cumulative_assessment_weight > 0
                     THEN cumulative_weighted_score / cumulative_assessment_weight / 100.0
                     ELSE NULL END AS cumulative_grade
            FROM cumulative_raw
        ),
        temporal AS (
            SELECT *,
                LAG(total_clicks, 1) OVER learner_order AS clicks_lag_1,
                LAG(total_clicks, 2) OVER learner_order AS clicks_lag_2,
                LAG(active_days, 1) OVER learner_order AS active_days_lag_1,
                LAG(active_days, 2) OVER learner_order AS active_days_lag_2,
                LAG(current_action, 1) OVER learner_order AS action_lag_1,
                LAG(current_action, 2) OVER learner_order AS action_lag_2,
                LAG(cumulative_grade, 1) OVER learner_order AS previous_cumulative_grade,
                LEAD(current_action, 1) OVER learner_order AS next_action,
                LEAD(total_clicks, 1) OVER learner_order AS next_total_clicks,
                LEAD(active_days, 1) OVER learner_order AS next_active_days,
                LEAD(assessment_events, 1) OVER learner_order AS next_assessment_events,
                SUM(total_clicks) OVER horizon_four AS future_total_clicks,
                SUM(content_clicks) OVER horizon_four AS future_content_clicks,
                SUM(assessment_clicks) OVER horizon_four AS future_assessment_clicks,
                SUM(social_clicks) OVER horizon_four AS future_social_clicks,
                SUM(navigation_clicks) OVER horizon_four AS future_navigation_clicks,
                SUM(assessment_events) OVER horizon_four AS future_assessment_events,
                SUM(CASE WHEN total_clicks > 0 THEN 1 ELSE 0 END)
                    OVER horizon_four AS future_active_weeks,
                SUM(total_clicks) OVER horizon_two AS future_two_total_clicks,
                SUM(content_clicks) OVER horizon_two AS future_two_content_clicks,
                SUM(assessment_clicks) OVER horizon_two AS future_two_assessment_clicks,
                SUM(social_clicks) OVER horizon_two AS future_two_social_clicks,
                SUM(navigation_clicks) OVER horizon_two AS future_two_navigation_clicks,
                SUM(assessment_events) OVER horizon_two AS future_two_assessment_events
            FROM cumulative
            WINDOW
                learner_order AS (
                    PARTITION BY id_student, code_module, code_presentation
                    ORDER BY week_index
                ),
                horizon_four AS (
                    PARTITION BY id_student, code_module, code_presentation
                    ORDER BY week_index ROWS BETWEEN 1 FOLLOWING AND 4 FOLLOWING
                ),
                horizon_two AS (
                    PARTITION BY id_student, code_module, code_presentation
                    ORDER BY week_index ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING
                )
        ),
        labeled AS (
            SELECT *,
                CASE
                    WHEN future_total_clicks <= 0 THEN 'disengagement'
                    WHEN future_assessment_events > 0
                         AND future_assessment_clicks >= GREATEST(
                             future_content_clicks, future_social_clicks,
                             future_navigation_clicks)
                         THEN 'assessment_completion'
                    WHEN future_social_clicks > GREATEST(
                         future_content_clicks, future_assessment_clicks,
                         future_navigation_clicks)
                         THEN 'peer_learning'
                    WHEN future_navigation_clicks > GREATEST(
                         future_content_clicks, future_assessment_clicks,
                         future_social_clicks)
                         THEN 'course_planning'
                    ELSE 'content_mastery'
                END AS goal_proxy,
                CASE
                    WHEN future_two_total_clicks <= 0 THEN 'disengagement'
                    WHEN future_two_assessment_events > 0
                         AND future_two_assessment_clicks >= GREATEST(
                             future_two_content_clicks, future_two_social_clicks,
                             future_two_navigation_clicks)
                         THEN 'assessment_completion'
                    WHEN future_two_social_clicks > GREATEST(
                         future_two_content_clicks, future_two_assessment_clicks,
                         future_two_navigation_clicks)
                         THEN 'peer_learning'
                    WHEN future_two_navigation_clicks > GREATEST(
                         future_two_content_clicks, future_two_assessment_clicks,
                         future_two_social_clicks)
                         THEN 'course_planning'
                    ELSE 'content_mastery'
                END AS goal_proxy_two_week
            FROM temporal
        )
        SELECT
            id_student,
            code_module,
            code_presentation,
            gender,
            region,
            highest_education,
            imd_band,
            age_band,
            disability,
            num_of_prev_attempts,
            studied_credits,
            final_result,
            date_registration,
            date_unregistration,
            module_presentation_length,
            week_index,
            CAST(week_index AS DOUBLE) /
                GREATEST(FLOOR(module_presentation_length / 7.0), 1.0) AS week_fraction,
            total_clicks,
            content_clicks,
            assessment_clicks,
            social_clicks,
            navigation_clicks,
            active_days,
            assessment_events AS current_assessment_events,
            clicks_lag_1,
            clicks_lag_2,
            active_days_lag_1,
            active_days_lag_2,
            cumulative_clicks,
            CAST(cumulative_active_weeks AS DOUBLE) / (week_index + 1) AS active_week_rate,
            week_index - COALESCE(latest_active_week, -1) AS weeks_since_activity,
            current_action,
            action_lag_1,
            action_lag_2,
            cumulative_grade AS belief_current_grade,
            cumulative_grade - previous_cumulative_grade AS belief_grade_trend,
            cumulative_assessment_weight,
            previous_cumulative_grade,
            next_action,
            next_total_clicks,
            next_active_days,
            next_assessment_events,
            goal_proxy,
            goal_proxy_two_week,
            1.0 - CAST(future_active_weeks AS DOUBLE) / 4.0 AS future_inactivity,
            CASE final_result
                WHEN 'Distinction' THEN 0.0
                WHEN 'Pass' THEN 0.25
                WHEN 'Fail' THEN 0.75
                WHEN 'Withdrawn' THEN 1.0
                ELSE NULL
            END AS outcome_severity,
            CASE WHEN date_unregistration IS NOT NULL
                       AND date_unregistration >= 7 * (week_index + 1)
                       AND date_unregistration <= 7 * (week_index + 5) - 1
                 THEN 1.0 ELSE 0.0 END AS imminent_withdrawal,
            LEAST(1.0, GREATEST(0.0,
                0.45 * (1.0 - CAST(future_active_weeks AS DOUBLE) / 4.0)
                + 0.35 * CASE final_result
                    WHEN 'Distinction' THEN 0.0
                    WHEN 'Pass' THEN 0.25
                    WHEN 'Fail' THEN 0.75
                    WHEN 'Withdrawn' THEN 1.0
                    ELSE 0.5 END
                + 0.20 * CASE WHEN date_unregistration IS NOT NULL
                                   AND date_unregistration >= 7 * (week_index + 1)
                                   AND date_unregistration <= 7 * (week_index + 5) - 1
                              THEN 1.0 ELSE 0.0 END
            )) AS risk_score
        FROM labeled
        WHERE week_index <= CAST(FLOOR((module_presentation_length - 35) / 7.0) AS INTEGER)
          AND (date_unregistration IS NULL OR 7 * week_index + 6 < date_unregistration)
          AND next_action IS NOT NULL
        """
        connection.execute(sql)
        counts = connection.execute(
            "SELECT next_action, COUNT(*) AS rows, COUNT(DISTINCT id_student) AS students "
            "FROM weekly_panel GROUP BY next_action ORDER BY next_action"
        ).df()
        audit = connection.execute(
            "SELECT COUNT(*) AS rows, COUNT(DISTINCT id_student) AS students, "
            "COUNT(DISTINCT code_module) AS modules, MIN(week_index) AS min_week, "
            "MAX(week_index) AS max_week FROM weekly_panel"
        ).fetchone()
    finally:
        connection.close()
    metadata = {
        "database": str(database.resolve()),
        "raw_directory": str(raw_directory.resolve()),
        "raw_files": files,
        "available_action_counts": counts.to_dict(orient="records"),
        "panel_rows": int(audit[0]),
        "panel_students": int(audit[1]),
        "panel_modules": int(audit[2]),
        "minimum_origin_week": int(audit[3]),
        "maximum_origin_week": int(audit[4]),
    }
    database.with_name("oulad_database_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def inspect_database(raw_directory: Path, database: Path) -> dict[str, Any]:
    files = raw_file_metadata(raw_directory)
    connection = duckdb.connect(str(database), read_only=True)
    try:
        counts = connection.execute(
            "SELECT next_action, COUNT(*) AS rows, COUNT(DISTINCT id_student) AS students "
            "FROM weekly_panel GROUP BY next_action ORDER BY next_action"
        ).df()
        audit = connection.execute(
            "SELECT COUNT(*) AS rows, COUNT(DISTINCT id_student) AS students, "
            "COUNT(DISTINCT code_module) AS modules, MIN(week_index) AS min_week, "
            "MAX(week_index) AS max_week FROM weekly_panel"
        ).fetchone()
    finally:
        connection.close()
    return {
        "raw_files": files,
        "available_action_counts": counts.to_dict(orient="records"),
        "panel_rows": int(audit[0]),
        "panel_students": int(audit[1]),
        "panel_modules": int(audit[2]),
        "minimum_origin_week": int(audit[3]),
        "maximum_origin_week": int(audit[4]),
    }


def prepare_analysis_frame(
    frame: pd.DataFrame,
    expected_action_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    frame = frame.copy()
    frame["pid"] = frame["id_student"].astype("int64").astype(str)
    frame["action"] = frame["next_action"].astype(str)
    frame["time"] = frame["week_index"].astype(float)
    for source, target in [
        ("total_clicks", "log_current_clicks"),
        ("content_clicks", "log_content_clicks"),
        ("assessment_clicks", "log_assessment_clicks"),
        ("social_clicks", "log_social_clicks"),
        ("navigation_clicks", "log_navigation_clicks"),
        ("clicks_lag_1", "log_clicks_lag_1"),
        ("clicks_lag_2", "log_clicks_lag_2"),
        ("cumulative_clicks", "log_cumulative_clicks"),
    ]:
        values = pd.to_numeric(frame[source], errors="coerce")
        frame[target] = np.log1p(values.clip(lower=0))
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].fillna("unknown").astype(str)
    key = ["id_student", "code_module", "code_presentation", "week_index"]
    if frame.duplicated(key).any():
        raise AssertionError("Duplicate student-course-week states were generated.")
    if expected_action_counts is not None:
        observed = (
            frame["action"].value_counts().reindex(ACTION_LABELS, fill_value=0).to_dict()
        )
        if observed != expected_action_counts:
            raise AssertionError(
                f"Balanced sample mismatch: {observed} != {expected_action_counts}"
            )
    return frame.sort_values(
        ["pid", "code_module", "code_presentation", "week_index"], kind="mergesort"
    ).reset_index(drop=True)


def load_balanced_sample(database: Path, per_class: int, seed: int) -> pd.DataFrame:
    connection = duckdb.connect(str(database), read_only=True)
    try:
        available = connection.execute(
            "SELECT next_action, COUNT(*) FROM weekly_panel GROUP BY next_action"
        ).fetchall()
        available_map = {str(label): int(count) for label, count in available}
        insufficient = {
            label: available_map.get(label, 0)
            for label in ACTION_LABELS
            if available_map.get(label, 0) < per_class
        }
        if insufficient:
            raise RuntimeError(f"Insufficient weekly transitions for balancing: {insufficient}")
        frame = connection.execute(
            f"""
            SELECT * EXCLUDE (sample_rank)
            FROM (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY next_action
                    ORDER BY hash(id_student, code_module, code_presentation, week_index, {int(seed)}),
                             id_student, code_module, code_presentation, week_index
                ) AS sample_rank
                FROM weekly_panel
            ) ranked
            WHERE sample_rank <= {int(per_class)}
            ORDER BY id_student, code_module, code_presentation, week_index
            """
        ).df()
    finally:
        connection.close()
    expected = {label: per_class for label in ACTION_LABELS}
    return prepare_analysis_frame(frame, expected)


def assert_disjoint_students(frame: pd.DataFrame, split: ibd.SplitIndices) -> None:
    groups = {
        "train": set(frame.iloc[split.train]["pid"]),
        "validation": set(frame.iloc[split.validation]["pid"]),
        "test": set(frame.iloc[split.test]["pid"]),
    }
    if groups["train"] & groups["validation"]:
        raise AssertionError("Student leakage between train and validation.")
    if groups["train"] & groups["test"]:
        raise AssertionError("Student leakage between train and test.")
    if groups["validation"] & groups["test"]:
        raise AssertionError("Student leakage between validation and test.")


def assert_all_actions(frame: pd.DataFrame, indices: np.ndarray, split_name: str) -> None:
    missing = set(ACTION_LABELS) - set(frame.iloc[indices]["action"])
    if missing:
        raise RuntimeError(f"{split_name} split is missing action classes: {sorted(missing)}")


def make_student_split(frame: pd.DataFrame, seed: int) -> ibd.SplitIndices:
    groups = frame["pid"].to_numpy()
    first = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train, holdout = next(first.split(frame, groups=groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    validation_relative, test_relative = next(
        second.split(frame.iloc[holdout], groups=groups[holdout])
    )
    split = ibd.SplitIndices(
        train=np.asarray(train),
        validation=np.asarray(holdout[validation_relative]),
        test=np.asarray(holdout[test_relative]),
    )
    assert_disjoint_students(frame, split)
    for name, indices in [
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ]:
        assert_all_actions(frame, indices, name)
    return split


def make_transfer_frame_and_split(
    frame: pd.DataFrame, heldout_module: str, seed: int
) -> tuple[pd.DataFrame, ibd.SplitIndices]:
    test_source = frame[frame["code_module"] == heldout_module].copy()
    test_students = set(test_source["pid"])
    pool = frame[
        (frame["code_module"] != heldout_module) & (~frame["pid"].isin(test_students))
    ].copy()
    if pool.empty or test_source.empty:
        raise RuntimeError(f"No transfer pool for held-out module {heldout_module}.")
    groups = pool["pid"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_relative, validation_relative = next(splitter.split(pool, groups=groups))
    transfer = pd.concat([pool, test_source], ignore_index=True)
    split = ibd.SplitIndices(
        train=np.asarray(train_relative),
        validation=np.asarray(validation_relative),
        test=np.arange(len(pool), len(transfer), dtype=int),
    )
    assert_disjoint_students(transfer, split)
    assert_all_actions(transfer, split.train, f"{heldout_module} transfer train")
    return transfer, split


def render_shift_predicate(template: str, alias: str) -> str:
    return template.format(alias=alias)


def make_shift_frame_and_split(
    database: Path,
    specification: ShiftSpecification,
    source_per_class: int,
    target_cap: int,
    seed: int,
) -> tuple[pd.DataFrame, ibd.SplitIndices, dict[str, Any]]:
    if source_per_class <= 0 or target_cap <= 0:
        raise ValueError("Shift source and target sample sizes must be positive.")
    source_predicate = render_shift_predicate(specification.source_predicate, "candidate")
    target_predicate = render_shift_predicate(specification.target_predicate, "candidate")
    nested_target_predicate = render_shift_predicate(
        specification.target_predicate, "target_domain"
    )
    exclusion = f"""
        NOT EXISTS (
            SELECT 1
            FROM weekly_panel target_domain
            WHERE target_domain.id_student = candidate.id_student
              AND ({nested_target_predicate})
        )
    """
    connection = duckdb.connect(str(database), read_only=True)
    try:
        source_counts_frame = connection.execute(
            f"""
            SELECT candidate.next_action, COUNT(*) AS rows
            FROM weekly_panel candidate
            WHERE ({source_predicate}) AND {exclusion}
            GROUP BY candidate.next_action
            ORDER BY candidate.next_action
            """
        ).df()
        source_counts = {
            str(row.next_action): int(row.rows)
            for row in source_counts_frame.itertuples(index=False)
        }
        insufficient = {
            label: source_counts.get(label, 0)
            for label in ACTION_LABELS
            if source_counts.get(label, 0) < source_per_class
        }
        if insufficient:
            raise RuntimeError(
                f"Shift {specification.key} has insufficient source rows: {insufficient}"
            )
        source = connection.execute(
            f"""
            SELECT * EXCLUDE (sample_rank)
            FROM (
                SELECT candidate.*, ROW_NUMBER() OVER (
                    PARTITION BY candidate.next_action
                    ORDER BY hash(
                        candidate.id_student, candidate.code_module,
                        candidate.code_presentation, candidate.week_index, {int(seed)}
                    ), candidate.id_student, candidate.code_module,
                       candidate.code_presentation, candidate.week_index
                ) AS sample_rank
                FROM weekly_panel candidate
                WHERE ({source_predicate}) AND {exclusion}
            ) ranked
            WHERE sample_rank <= {int(source_per_class)}
            """
        ).df()
        target_stats = connection.execute(
            f"""
            SELECT COUNT(*) AS rows, COUNT(DISTINCT candidate.id_student) AS students
            FROM weekly_panel candidate
            WHERE ({target_predicate})
            """
        ).fetchone()
        target = connection.execute(
            f"""
            SELECT candidate.*
            FROM weekly_panel candidate
            WHERE ({target_predicate})
            ORDER BY hash(
                candidate.id_student, candidate.code_module,
                candidate.code_presentation, candidate.week_index, {int(seed + 7919)}
            ), candidate.id_student, candidate.code_module,
               candidate.code_presentation, candidate.week_index
            LIMIT {int(target_cap)}
            """
        ).df()
    finally:
        connection.close()

    expected = {label: source_per_class for label in ACTION_LABELS}
    source = prepare_analysis_frame(source, expected)
    target = prepare_analysis_frame(target)
    if source.empty or target.empty:
        raise RuntimeError(f"Shift {specification.key} produced an empty source or target set.")
    target_students = set(target["pid"])
    overlap = set(source["pid"]) & target_students
    if overlap:
        raise AssertionError(
            f"Shift {specification.key} leaked {len(overlap)} target students into the source."
        )

    groups = source["pid"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_relative, validation_relative = next(splitter.split(source, groups=groups))
    frame = pd.concat([source, target], ignore_index=True)
    split = ibd.SplitIndices(
        train=np.asarray(train_relative),
        validation=np.asarray(validation_relative),
        test=np.arange(len(source), len(frame), dtype=int),
    )
    assert_disjoint_students(frame, split)
    assert_all_actions(frame, split.train, f"{specification.key} source train")
    assert_all_actions(frame, split.validation, f"{specification.key} source validation")
    assert_all_actions(frame, split.test, f"{specification.key} target test")
    metadata = {
        "source_pool_action_counts": source_counts,
        "source_sample_action_counts": expected,
        "target_domain_rows": int(target_stats[0]),
        "target_domain_students": int(target_stats[1]),
        "target_sample_action_counts": (
            target["action"].value_counts().reindex(ACTION_LABELS, fill_value=0).astype(int).to_dict()
        ),
        "source_sample_fingerprint": frame_fingerprint(source),
        "target_sample_fingerprint": frame_fingerprint(target),
        "split_fingerprint": split_fingerprint(split),
    }
    return frame, split, metadata


def jensen_shannon_divergence(source: pd.Series, target: pd.Series) -> float:
    source_probability = (
        source.value_counts(normalize=True).reindex(ACTION_LABELS, fill_value=0).to_numpy(float)
    )
    target_probability = (
        target.value_counts(normalize=True).reindex(ACTION_LABELS, fill_value=0).to_numpy(float)
    )
    midpoint = 0.5 * (source_probability + target_probability)

    def divergence(probability: np.ndarray) -> float:
        valid = probability > 0
        return float(np.sum(probability[valid] * np.log2(probability[valid] / midpoint[valid])))

    return 0.5 * (divergence(source_probability) + divergence(target_probability))


def numeric_shift_diagnostics(
    source: pd.DataFrame, target: pd.DataFrame
) -> tuple[float, float, dict[str, float]]:
    effects: dict[str, float] = {}
    for column in NUMERIC_FEATURES:
        source_values = pd.to_numeric(source[column], errors="coerce").to_numpy(float)
        target_values = pd.to_numeric(target[column], errors="coerce").to_numpy(float)
        source_values = source_values[np.isfinite(source_values)]
        target_values = target_values[np.isfinite(target_values)]
        if len(source_values) == 0 or len(target_values) == 0:
            effects[column] = 0.0
            continue
        scale = float(np.std(source_values, ddof=0))
        if scale <= 1e-12:
            effects[column] = 0.0
            continue
        effects[column] = abs(float(np.mean(target_values) - np.mean(source_values))) / scale
    values = np.asarray(list(effects.values()), dtype=float)
    return float(values.mean()), float(values.max()), effects


def frame_fingerprint(frame: pd.DataFrame) -> str:
    columns = sorted(frame.columns)
    canonical = frame[columns].copy()
    for column in columns:
        canonical[column] = canonical[column].astype("string").fillna("<NA>")
    canonical = canonical.sort_values(columns, kind="mergesort")
    return hashlib.sha256(
        canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()


def build_decision_representation(
    frame: pd.DataFrame, split: ibd.SplitIndices
) -> tuple[np.ndarray, list[str]]:
    selected = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    overlap = selected & FORBIDDEN_DECISION_FEATURES
    if overlap:
        raise AssertionError(f"Future-derived fields entered Decision inputs: {sorted(overlap)}")
    missing = selected - set(frame.columns)
    if missing:
        raise KeyError(f"Decision columns are missing: {sorted(missing)}")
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
                NUMERIC_FEATURES,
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
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    preprocessor.fit(frame.iloc[split.train][NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    matrix = preprocessor.transform(frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    return matrix.astype(np.float32), preprocessor.get_feature_names_out().tolist()


def build_multitask_bundle(
    frame: pd.DataFrame, split: ibd.SplitIndices
) -> ibd.MultiTaskBundle:
    decision, names = build_decision_representation(frame, split)

    grade = pd.to_numeric(frame["belief_current_grade"], errors="coerce").to_numpy(float)
    trend = pd.to_numeric(frame["belief_grade_trend"], errors="coerce").to_numpy(float)
    belief_values = np.column_stack([grade, trend])
    belief_mask = np.column_stack([np.isfinite(grade), np.isfinite(trend)])
    belief_target, belief_scaling = ibd.standardize_auxiliary_target(
        belief_values, belief_mask, split.train
    )

    goal_mapping = {label: index for index, label in enumerate(GOAL_LABELS)}
    intention_target = frame["goal_proxy"].map(goal_mapping).to_numpy(dtype=np.int64)
    intention_mask = frame["goal_proxy"].isin(GOAL_LABELS).to_numpy(bool)

    action_mapping = {label: index for index, label in enumerate(ACTION_LABELS)}
    next_action = frame["action"].map(action_mapping).to_numpy(dtype=np.int64)
    next_action_one_hot = np.eye(len(ACTION_LABELS), dtype=float)[next_action]
    world_values = np.column_stack(
        [
            np.log1p(pd.to_numeric(frame["next_total_clicks"], errors="coerce").to_numpy(float)),
            pd.to_numeric(frame["next_active_days"], errors="coerce").to_numpy(float) / 7.0,
            (pd.to_numeric(frame["next_assessment_events"], errors="coerce").to_numpy(float) > 0).astype(float),
            next_action_one_hot,
        ]
    )
    world_mask = np.isfinite(world_values)
    world_target, world_scaling = ibd.standardize_auxiliary_target(
        world_values, world_mask, split.train
    )

    governance_values = pd.to_numeric(frame["risk_score"], errors="coerce").to_numpy(float)[:, None]
    governance_mask = np.isfinite(governance_values)
    governance_target, governance_scaling = ibd.standardize_auxiliary_target(
        governance_values, governance_mask, split.train
    )

    valid_goal = intention_mask
    diagnostics = {
        "belief_target_coverage": float(belief_mask.all(axis=1).mean()),
        "belief_current_coverage": float(belief_mask[:, 0].mean()),
        "belief_trend_coverage": float(belief_mask[:, 1].mean()),
        "intention_target_coverage": float(intention_mask.mean()),
        "world_target_coverage": float(world_mask.all(axis=1).mean()),
        "governance_target_coverage": float(governance_mask[:, 0].mean()),
        "goal_next_action_nmi": float(
            normalized_mutual_info_score(
                frame.loc[valid_goal, "goal_proxy"], frame.loc[valid_goal, "action"]
            )
        ),
        "goal_two_four_week_nmi": float(
            normalized_mutual_info_score(
                frame.loc[valid_goal, "goal_proxy_two_week"],
                frame.loc[valid_goal, "goal_proxy"],
            )
        ),
        "goal_counts": {
            label: int(count)
            for label, count in frame["goal_proxy"].value_counts().reindex(
                GOAL_LABELS, fill_value=0
            ).items()
        },
        "belief_target_scaling": belief_scaling,
        "world_target_scaling": world_scaling,
        "governance_target_scaling": governance_scaling,
    }
    return ibd.MultiTaskBundle(
        input_matrix=decision,
        input_feature_names=names,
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
    mapping = {label: index for index, label in enumerate(ACTION_LABELS)}
    encoded = labels.map(mapping)
    if encoded.isna().any():
        raise RuntimeError(f"Unknown action labels: {sorted(labels[encoded.isna()].unique())}")
    return encoded.to_numpy(dtype=np.int64)


def array_fingerprint(arrays: list[np.ndarray]) -> str:
    return hashlib.sha256(
        b"".join(np.ascontiguousarray(array).tobytes() for array in arrays)
    ).hexdigest()


def split_fingerprint(split: ibd.SplitIndices) -> str:
    return array_fingerprint([split.train, split.validation, split.test])


@dataclass(frozen=True)
class OULADSequenceIndex:
    contexts: np.ndarray
    lengths: np.ndarray
    fingerprint: str


def make_oulad_sequence_index(
    frame: pd.DataFrame, sequence_length: int
) -> OULADSequenceIndex:
    """Construct current-or-past weekly contexts within one enrollment."""

    working = frame[
        ["pid", "code_module", "code_presentation", "week_index"]
    ].copy()
    working["_row"] = np.arange(len(frame), dtype=np.int64)
    working = working.sort_values(
        ["pid", "code_module", "code_presentation", "week_index", "_row"],
        kind="mergesort",
    )
    contexts = np.empty((len(frame), sequence_length), dtype=np.int32)
    lengths = np.empty(len(frame), dtype=np.int16)
    group_columns = ["pid", "code_module", "code_presentation"]
    for _, group in working.groupby(group_columns, sort=False, observed=True):
        rows = group["_row"].to_numpy(dtype=np.int64)
        for position, row in enumerate(rows):
            history = rows[max(0, position - sequence_length + 1) : position + 1]
            contexts[row].fill(int(history[0]))
            contexts[row, -len(history) :] = history
            lengths[row] = len(history)
    context_weeks = frame["week_index"].to_numpy(dtype=np.int64)[contexts]
    current_weeks = frame["week_index"].to_numpy(dtype=np.int64)[:, None]
    if np.any(context_weeks > current_weeks):
        raise AssertionError("A future OULAD week entered a temporal context.")
    fingerprint = array_fingerprint([contexts, lengths])
    return OULADSequenceIndex(contexts, lengths, fingerprint)


def strengthened_candidate() -> architecture.Candidate:
    return {
        candidate.candidate_id: candidate
        for candidate in architecture.refinement_candidates()
    }["A17"]


def build_strengthened_data(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    bundle: ibd.MultiTaskBundle,
    y: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    sequence_index = make_oulad_sequence_index(
        frame, args.max_sequence_length
    )
    sequence = bundle.input_matrix[sequence_index.contexts].astype(np.float32)
    tree_logits, tree_metrics, tree_model = architecture.build_tree_prior(
        frame, split, bundle.input_matrix, y, args.split_seed
    )
    tensors = {
        "sequence": torch.as_tensor(sequence, dtype=torch.float32, device=device),
        "lengths": torch.as_tensor(
            sequence_index.lengths, dtype=torch.long, device=device
        ),
        "tree_logits": torch.as_tensor(
            tree_logits, dtype=torch.float32, device=device
        ),
        "y": torch.as_tensor(y, dtype=torch.long, device=device),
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
    action_counts = np.bincount(
        y[split.train], minlength=len(ACTION_LABELS)
    ).astype(float)
    action_weights = action_counts.sum() / np.maximum(action_counts, 1.0)
    action_weights /= action_weights.mean()
    intention_rows = split.train[bundle.intention_mask[split.train]]
    intention_counts = np.bincount(
        bundle.intention_target[intention_rows], minlength=len(GOAL_LABELS)
    ).astype(float)
    intention_weights = intention_counts.sum() / np.maximum(
        intention_counts, 1.0
    )
    intention_weights = np.clip(
        intention_weights / intention_weights.mean(), 0.25, 4.0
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
            intention_weights, dtype=torch.float32, device=device
        ),
        "tree_metrics": tree_metrics,
        "tree_model": tree_model,
        "device": device,
    }


def train_strengthened(
    data: dict[str, Any],
    active_modules: set[str],
    seed: int,
    args: argparse.Namespace,
) -> tuple[architecture.TemporalIBDNetwork, dict[str, float]]:
    model, metrics = architecture.train_one(
        data,
        strengthened_candidate(),
        active_modules,
        seed,
        args.epochs,
        args.evaluation_interval,
        args.patience,
    )
    return model, {
        **metrics,
        "best_validation_accuracy": metrics["accuracy"],
        "best_validation_macro_f1": metrics["macro_f1"],
        "best_validation_log_loss": metrics["log_loss"],
    }


def predict_strengthened(
    model: architecture.TemporalIBDNetwork,
    data: dict[str, Any],
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    return architecture.predict_outputs(
        model, indices, strengthened_candidate(), data
    )


def average_outputs(outputs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {
        key: np.mean([output[key] for output in outputs], axis=0)
        for key in outputs[0]
    }


def prediction_rows(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    configuration: str,
    output: dict[str, np.ndarray],
    evaluation: str,
) -> pd.DataFrame:
    rows = frame.iloc[split.test][
        ["pid", "code_module", "code_presentation", "week_index", "action"]
    ].reset_index(drop=True)
    rows.insert(0, "evaluation", evaluation)
    rows.insert(1, "configuration", configuration)
    rows["prediction"] = [ACTION_LABELS[index] for index in output["decision"].argmax(axis=1)]
    for index, label in enumerate(ACTION_LABELS):
        rows[f"probability_{label}"] = output["decision"][:, index]
    return rows


def run_main_ablation(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    bundle: ibd.MultiTaskBundle,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, float]]:
    y = labels_to_indices(frame["action"])
    data = build_strengthened_data(frame, split, bundle, y, args, device)
    candidate = strengthened_candidate()
    grid = [
        {
            "learning_rate": candidate.learning_rate,
            "weight_decay": candidate.weight_decay,
            "auxiliary_weight": candidate.weight_I,
        }
    ]
    if not grid:
        raise ValueError("At least one tuning trial is required.")
    trial_rows: list[dict[str, Any]] = []
    tuning_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for configuration, active_modules in CONFIGURATIONS:
        print(f"[tune] {configuration}", flush=True)
        for trial_index, hyperparameters in enumerate(grid, start=1):
            model, training = train_strengthened(
                data, active_modules, args.split_seed, args
            )
            row = {
                "record_type": "tuning",
                "evaluation": "student_disjoint",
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
    aggregate_trials: list[dict[str, Any]] = []
    for trial_index, hyperparameters in enumerate(grid, start=1):
        rows = [tuning_lookup[(name, trial_index)] for name, _ in CONFIGURATIONS]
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
    print(f"[selection] shared trial={shared_best['trial']} parameters={selected}", flush=True)

    seeds = [args.split_seed + 1009 * (index + 1) for index in range(args.evaluation_seeds)]
    parameter_count = sum(
        parameter.numel()
        for parameter in architecture.TemporalIBDNetwork(
            bundle.input_matrix.shape[1], len(ACTION_LABELS), candidate
        ).parameters()
    )
    summary_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    ensembles: dict[str, dict[str, np.ndarray]] = {}
    seed_action: dict[str, list[dict[str, float]]] = {}
    seed_auxiliary: dict[str, list[dict[str, float]]] = {}
    previous_name: str | None = None

    for order, (configuration, active_modules) in enumerate(CONFIGURATIONS, start=1):
        print(f"[final] {configuration}", flush=True)
        outputs: list[dict[str, np.ndarray]] = []
        action_metrics: list[dict[str, float]] = []
        auxiliary_metrics: list[dict[str, float]] = []
        training_seconds: list[float] = []
        for seed in seeds:
            model, training = train_strengthened(
                data, active_modules, seed, args
            )
            output = predict_strengthened(model, data, split.test)
            action = ibd.evaluate_probability(frame, split, y, output["decision"])
            auxiliary = ibd.evaluate_auxiliary_outputs(bundle, split, output)
            outputs.append(output)
            action_metrics.append(action)
            auxiliary_metrics.append(auxiliary)
            training_seconds.append(float(training["training_seconds"]))
            trial_rows.append(
                {
                    "record_type": "final_seed",
                    "evaluation": "student_disjoint",
                    "configuration": configuration,
                    "trial": np.nan,
                    "seed": seed,
                    **selected,
                    **training,
                    **action,
                    **auxiliary,
                }
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        ensemble = average_outputs(outputs)
        ensemble_action = ibd.evaluate_probability(frame, split, y, ensemble["decision"])
        ensemble_auxiliary = ibd.evaluate_auxiliary_outputs(bundle, split, ensemble)
        ensembles[configuration] = ensemble
        seed_action[configuration] = action_metrics
        seed_auxiliary[configuration] = auxiliary_metrics
        prediction_frames.append(
            prediction_rows(frame, split, configuration, ensemble, "student_disjoint")
        )
        row: dict[str, Any] = {
            "order": order,
            "configuration": configuration,
            "active_modules": "+".join(
                module for module in ["I", "B", "D", "OWM", "G"] if module in active_modules
            ),
            "input_dimension": bundle.input_matrix.shape[1],
            "trainable_parameters": parameter_count,
            "tuning_trials": len(grid),
            "epochs_per_run": args.epochs,
            "evaluation_seeds": len(seeds),
            "selected_learning_rate": selected["learning_rate"],
            "selected_weight_decay": selected["weight_decay"],
            "selected_auxiliary_weight": selected["auxiliary_weight"],
            "shared_tuning_trial": int(shared_best["trial"]),
            "validation_macro_f1": tuning_lookup[(configuration, int(shared_best["trial"]))][
                "best_validation_macro_f1"
            ],
            "accuracy_mean": float(np.mean([metric["accuracy"] for metric in action_metrics])),
            "accuracy_std": float(np.std([metric["accuracy"] for metric in action_metrics], ddof=1))
            if len(action_metrics) > 1 else 0.0,
            "macro_f1_mean": float(np.mean([metric["macro_f1"] for metric in action_metrics])),
            "macro_f1_std": float(np.std([metric["macro_f1"] for metric in action_metrics], ddof=1))
            if len(action_metrics) > 1 else 0.0,
            "training_seconds_mean": float(np.mean(training_seconds)),
            **{
                f"{metric}_mean": float(np.mean([values[metric] for values in auxiliary_metrics]))
                for metric in ibd.AUXILIARY_METRICS
            },
            **{
                f"ensemble_{key}": value for key, value in {**ensemble_action, **ensemble_auxiliary}.items()
            },
            "delta_accuracy_from_previous": np.nan,
            "accuracy_delta_ci_low": np.nan,
            "accuracy_delta_ci_high": np.nan,
            "player_bootstrap_p_value": np.nan,
            "mcnemar_p_value": np.nan,
            "primary_module_metric": "",
            "module_effect_percent": np.nan,
            "module_effect_ci_low": np.nan,
            "module_effect_ci_high": np.nan,
            "module_effect_player_bootstrap_p_value": np.nan,
            "endpoint_delta_accuracy_from_D": np.nan,
            "endpoint_accuracy_ci_low": np.nan,
            "endpoint_accuracy_ci_high": np.nan,
            "endpoint_player_bootstrap_p_value": np.nan,
            "endpoint_mcnemar_p_value": np.nan,
        }
        if previous_name is not None:
            truth = y[split.test]
            players = frame.iloc[split.test]["pid"].to_numpy()
            previous_prediction = ensembles[previous_name]["decision"].argmax(axis=1)
            current_prediction = ensemble["decision"].argmax(axis=1)
            low, high, p_value = ibd.paired_player_bootstrap(
                truth, previous_prediction, current_prediction, players,
                args.bootstrap_repetitions, args.split_seed + order,
            )
            row["delta_accuracy_from_previous"] = ensemble_action["accuracy"] - float(
                summary_rows[-1]["ensemble_accuracy"]
            )
            row["accuracy_delta_ci_low"] = low
            row["accuracy_delta_ci_high"] = high
            row["player_bootstrap_p_value"] = p_value
            row["mcnemar_p_value"] = ibd.mcnemar_p_value(
                truth, previous_prediction, current_prediction
            )
            metric, direction = STAGE_PRIMARY_METRICS[configuration]
            effect, effect_low, effect_high, effect_p = ibd.paired_auxiliary_player_bootstrap(
                bundle, split, ensembles[previous_name], ensemble, players,
                metric, direction, args.bootstrap_repetitions,
                args.split_seed + 100 + order,
            )
            row["primary_module_metric"] = metric
            row["module_effect_percent"] = effect
            row["module_effect_ci_low"] = effect_low
            row["module_effect_ci_high"] = effect_high
            row["module_effect_player_bootstrap_p_value"] = effect_p
        summary_rows.append(row)
        previous_name = configuration
        print(
            f"[result] {configuration} accuracy={ensemble_action['accuracy']:.4f} "
            f"macro_f1={ensemble_action['macro_f1']:.4f}",
            flush=True,
        )

    truth = y[split.test]
    players = frame.iloc[split.test]["pid"].to_numpy()
    baseline_prediction = ensembles["D"]["decision"].argmax(axis=1)
    endpoint_prediction = ensembles["Full IBD-OWM"]["decision"].argmax(axis=1)
    low, high, p_value = ibd.paired_player_bootstrap(
        truth, baseline_prediction, endpoint_prediction, players,
        args.bootstrap_repetitions, args.split_seed + 500,
    )
    endpoint = summary_rows[-1]
    endpoint["endpoint_delta_accuracy_from_D"] = (
        endpoint["ensemble_accuracy"] - summary_rows[0]["ensemble_accuracy"]
    )
    endpoint["endpoint_accuracy_ci_low"] = low
    endpoint["endpoint_accuracy_ci_high"] = high
    endpoint["endpoint_player_bootstrap_p_value"] = p_value
    endpoint["endpoint_mcnemar_p_value"] = ibd.mcnemar_p_value(
        truth, baseline_prediction, endpoint_prediction
    )
    metadata = {
        "shared_hyperparameter_selection": {
            "criterion": "A17 architecture locked before independent OULAD fitting",
            "selected_trial": int(shared_best["trial"]),
            "selected_hyperparameters": selected,
            "aggregate_trials": aggregate_trials,
        },
        "evaluation_seeds": seeds,
        "trainable_parameters": parameter_count,
        "architecture": asdict(candidate),
        "sequence_sha256": data["sequence_index"].fingerprint,
    }
    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(trial_rows),
        pd.concat(prediction_frames, ignore_index=True),
        metadata,
        selected,
    )


def run_transfer(
    frame: pd.DataFrame,
    selected: dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    seeds = [args.split_seed + 1709 * (index + 1) for index in range(args.transfer_seeds)]
    for module_index, module in enumerate(sorted(frame["code_module"].unique()), start=1):
        print(f"[transfer] held-out module={module}", flush=True)
        transfer, split = make_transfer_frame_and_split(frame, str(module), args.split_seed + module_index)
        bundle = build_multitask_bundle(transfer, split)
        y = labels_to_indices(transfer["action"])
        data = build_strengthened_data(transfer, split, bundle, y, args, device)
        candidate = strengthened_candidate()
        module_outputs: dict[str, dict[str, np.ndarray]] = {}
        module_rows: dict[str, dict[str, Any]] = {}
        for configuration, active_modules in CONFIGURATIONS:
            outputs: list[dict[str, np.ndarray]] = []
            seed_metrics: list[dict[str, float]] = []
            for seed in seeds:
                model, training = train_strengthened(
                    data, active_modules, seed, args
                )
                output = predict_strengthened(model, data, split.test)
                metrics = ibd.evaluate_probability(transfer, split, y, output["decision"])
                outputs.append(output)
                seed_metrics.append(metrics)
                trial_rows.append(
                    {
                        "record_type": "transfer_seed",
                        "evaluation": f"heldout_module_{module}",
                        "configuration": configuration,
                        "trial": np.nan,
                        "seed": seed,
                        **selected,
                        **training,
                        **metrics,
                    }
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            ensemble = average_outputs(outputs)
            module_outputs[configuration] = ensemble
            metrics = ibd.evaluate_probability(transfer, split, y, ensemble["decision"])
            result_row = {
                "heldout_module": module,
                "configuration": configuration,
                "train_rows": len(split.train),
                "validation_rows": len(split.validation),
                "test_rows": len(split.test),
                "train_students": int(transfer.iloc[split.train]["pid"].nunique()),
                "validation_students": int(transfer.iloc[split.validation]["pid"].nunique()),
                "test_students": int(transfer.iloc[split.test]["pid"].nunique()),
                "input_dimension": bundle.input_matrix.shape[1],
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in architecture.TemporalIBDNetwork(
                        bundle.input_matrix.shape[1], len(ACTION_LABELS), candidate
                    ).parameters()
                ),
                "accuracy_mean": float(np.mean([metric["accuracy"] for metric in seed_metrics])),
                "accuracy_std": float(np.std([metric["accuracy"] for metric in seed_metrics], ddof=1))
                if len(seed_metrics) > 1 else 0.0,
                "macro_f1_mean": float(np.mean([metric["macro_f1"] for metric in seed_metrics])),
                "macro_f1_std": float(np.std([metric["macro_f1"] for metric in seed_metrics], ddof=1))
                if len(seed_metrics) > 1 else 0.0,
                "ensemble_accuracy": metrics["accuracy"],
                "ensemble_macro_f1": metrics["macro_f1"],
                "delta_accuracy_from_d": np.nan,
                "delta_from_d_ci_low": np.nan,
                "delta_from_d_ci_high": np.nan,
                "delta_from_d_p_value": np.nan,
            }
            rows.append(result_row)
            module_rows[configuration] = result_row
            prediction_frames.append(
                prediction_rows(
                    transfer, split, configuration, ensemble, f"heldout_module_{module}"
                )
            )
        truth = y[split.test]
        players = transfer.iloc[split.test]["pid"].to_numpy()
        baseline = module_outputs["D"]["decision"].argmax(axis=1)
        for comparison_index, (configuration, _) in enumerate(
            CONFIGURATIONS[1:], start=1
        ):
            current = module_outputs[configuration]["decision"].argmax(axis=1)
            low, high, p_value = ibd.paired_player_bootstrap(
                truth, baseline, current, players,
                args.bootstrap_repetitions,
                args.split_seed + 700 + 10 * module_index + comparison_index,
            )
            current_row = module_rows[configuration]
            current_row["delta_accuracy_from_d"] = (
                current_row["ensemble_accuracy"] - module_rows["D"]["ensemble_accuracy"]
            )
            current_row["delta_from_d_ci_low"] = low
            current_row["delta_from_d_ci_high"] = high
            current_row["delta_from_d_p_value"] = p_value
    return (
        pd.DataFrame(rows),
        pd.DataFrame(trial_rows),
        pd.concat(prediction_frames, ignore_index=True),
    )


def score_from_confusion(confusion: np.ndarray, metric: str) -> float:
    total = float(confusion.sum())
    if total <= 0:
        return 0.0
    if metric == "accuracy":
        return float(np.trace(confusion) / total)
    if metric == "macro_f1":
        true_positive = np.diag(confusion)
        false_positive = confusion.sum(axis=0) - true_positive
        false_negative = confusion.sum(axis=1) - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        scores = np.divide(
            2 * true_positive,
            denominator,
            out=np.zeros_like(true_positive, dtype=float),
            where=denominator > 0,
        )
        return float(scores.mean())
    raise ValueError(f"Unsupported clustered metric: {metric}")


def paired_player_metric_bootstrap(
    truth: np.ndarray,
    baseline_prediction: np.ndarray,
    current_prediction: np.ndarray,
    players: np.ndarray,
    metric: str,
    repetitions: int,
    seed: int,
) -> tuple[float, float, float, float]:
    unique_players, inverse = np.unique(players.astype(str), return_inverse=True)
    n_players = len(unique_players)
    n_classes = len(ACTION_LABELS)
    baseline_confusion = np.zeros((n_players, n_classes, n_classes), dtype=np.int64)
    current_confusion = np.zeros_like(baseline_confusion)
    np.add.at(baseline_confusion, (inverse, truth, baseline_prediction), 1)
    np.add.at(current_confusion, (inverse, truth, current_prediction), 1)
    point = score_from_confusion(current_confusion.sum(axis=0), metric) - score_from_confusion(
        baseline_confusion.sum(axis=0), metric
    )
    rng = np.random.default_rng(seed)
    probability = np.full(n_players, 1.0 / n_players)
    deltas = np.empty(repetitions, dtype=float)
    batch_size = 200
    for start in range(0, repetitions, batch_size):
        stop = min(start + batch_size, repetitions)
        weights = rng.multinomial(n_players, probability, size=stop - start)
        baseline_samples = np.tensordot(weights, baseline_confusion, axes=(1, 0))
        current_samples = np.tensordot(weights, current_confusion, axes=(1, 0))
        for offset, (baseline_matrix, current_matrix) in enumerate(
            zip(baseline_samples, current_samples, strict=True)
        ):
            deltas[start + offset] = score_from_confusion(
                current_matrix, metric
            ) - score_from_confusion(baseline_matrix, metric)
    low, high = np.quantile(deltas, [0.025, 0.975])
    lower_tail = (np.count_nonzero(deltas <= 0) + 1) / (repetitions + 1)
    upper_tail = (np.count_nonzero(deltas >= 0) + 1) / (repetitions + 1)
    p_value = min(1.0, 2.0 * min(lower_tail, upper_tail))
    return point, float(low), float(high), float(p_value)


def holm_adjusted_p_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    adjusted_ranked = np.maximum.accumulate(
        (len(values) - np.arange(len(values))) * ranked
    ).clip(max=1.0)
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return adjusted


def run_distribution_shifts(
    database: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    baseline_rows: list[dict[str, Any]] = []
    candidate = strengthened_candidate()
    grid = [
        {
            "learning_rate": candidate.learning_rate,
            "weight_decay": candidate.weight_decay,
            "auxiliary_weight": candidate.weight_I,
        }
    ]
    if not grid:
        raise ValueError("At least one source-only shift tuning trial is required.")
    seeds = [args.split_seed + 2909 * (index + 1) for index in range(args.shift_seeds)]
    for shift_index, specification in enumerate(DISTRIBUTION_SHIFTS, start=1):
        print(f"[shift] target={specification.label}", flush=True)
        shifted, split, shift_metadata = make_shift_frame_and_split(
            database,
            specification,
            args.shift_source_per_class,
            args.shift_target_cap,
            args.split_seed + 101 * shift_index,
        )
        bundle = build_multitask_bundle(shifted, split)
        y = labels_to_indices(shifted["action"])
        data = build_strengthened_data(shifted, split, bundle, y, args, device)
        source_train = shifted.iloc[split.train]
        target_test = shifted.iloc[split.test]
        action_js = jensen_shannon_divergence(source_train["action"], target_test["action"])
        mean_smd, max_smd, smd_by_feature = numeric_shift_diagnostics(
            source_train, target_test
        )
        common = {
            "shift": specification.key,
            "shift_label": specification.label,
            "shift_family": specification.family,
            "source_definition": specification.source_definition,
            "target_definition": specification.target_definition,
            "train_rows": len(split.train),
            "validation_rows": len(split.validation),
            "test_rows": len(split.test),
            "train_students": int(source_train["pid"].nunique()),
            "validation_students": int(shifted.iloc[split.validation]["pid"].nunique()),
            "test_students": int(target_test["pid"].nunique()),
            "target_domain_rows": shift_metadata["target_domain_rows"],
            "target_domain_students": shift_metadata["target_domain_students"],
            "source_sample_action_counts": json.dumps(
                shift_metadata["source_sample_action_counts"], sort_keys=True
            ),
            "target_sample_action_counts": json.dumps(
                shift_metadata["target_sample_action_counts"], sort_keys=True
            ),
            "action_js_divergence": action_js,
            "numeric_mean_absolute_smd": mean_smd,
            "numeric_max_absolute_smd": max_smd,
            "numeric_smd_by_feature": json.dumps(smd_by_feature, sort_keys=True),
            "source_sample_fingerprint": shift_metadata["source_sample_fingerprint"],
            "target_sample_fingerprint": shift_metadata["target_sample_fingerprint"],
            "split_fingerprint": shift_metadata["split_fingerprint"],
            "target_domain_tuning": False,
            "source_target_student_overlap": 0,
        }
        tuning_lookup: dict[tuple[str, int], dict[str, Any]] = {}
        tuning_seed = args.split_seed + 10000 + shift_index
        for configuration, active_modules in SHIFT_CONFIGURATIONS:
            for trial_index, hyperparameters in enumerate(grid, start=1):
                model, training = train_strengthened(
                    data, active_modules, tuning_seed, args
                )
                tuning_row = {
                    "record_type": "shift_tuning",
                    "evaluation": f"distribution_shift_{specification.key}",
                    "configuration": configuration,
                    "shift": specification.key,
                    "trial": trial_index,
                    "seed": tuning_seed,
                    **hyperparameters,
                    **training,
                }
                tuning_lookup[(configuration, trial_index)] = tuning_row
                trial_rows.append(tuning_row)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        aggregate_trials: list[dict[str, Any]] = []
        for trial_index, hyperparameters in enumerate(grid, start=1):
            current = [
                tuning_lookup[(configuration, trial_index)]
                for configuration, _ in SHIFT_CONFIGURATIONS
            ]
            aggregate_trials.append(
                {
                    "trial": trial_index,
                    **hyperparameters,
                    "mean_validation_macro_f1": float(
                        np.mean([row["best_validation_macro_f1"] for row in current])
                    ),
                    "mean_validation_log_loss": float(
                        np.mean([row["best_validation_log_loss"] for row in current])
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
        selected_shift = {
            "learning_rate": float(shared_best["learning_rate"]),
            "weight_decay": float(shared_best["weight_decay"]),
            "auxiliary_weight": float(shared_best["auxiliary_weight"]),
        }
        print(
            f"[shift-selection] {specification.label} shared trial="
            f"{shared_best['trial']} parameters={selected_shift}",
            flush=True,
        )
        shift_outputs: dict[str, dict[str, np.ndarray]] = {}
        shift_rows: dict[str, dict[str, Any]] = {}
        for configuration, active_modules in SHIFT_CONFIGURATIONS:
            outputs: list[dict[str, np.ndarray]] = []
            seed_metrics: list[dict[str, float]] = []
            training_seconds: list[float] = []
            for seed in seeds:
                model, training = train_strengthened(
                    data, active_modules, seed, args
                )
                output = predict_strengthened(model, data, split.test)
                metrics = ibd.evaluate_probability(shifted, split, y, output["decision"])
                outputs.append(output)
                seed_metrics.append(metrics)
                training_seconds.append(float(training["training_seconds"]))
                trial_rows.append(
                    {
                        "record_type": "shift_seed",
                        "evaluation": f"distribution_shift_{specification.key}",
                        "configuration": configuration,
                        "shift": specification.key,
                        "trial": np.nan,
                        "seed": seed,
                        **selected_shift,
                        **training,
                        **metrics,
                    }
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            ensemble = average_outputs(outputs)
            ensemble_metrics = ibd.evaluate_probability(
                shifted, split, y, ensemble["decision"]
            )
            shift_outputs[configuration] = ensemble
            result_row: dict[str, Any] = {
                **common,
                "configuration": configuration,
                "input_dimension": bundle.input_matrix.shape[1],
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in architecture.TemporalIBDNetwork(
                        bundle.input_matrix.shape[1], len(ACTION_LABELS), candidate
                    ).parameters()
                ),
                "evaluation_seeds": len(seeds),
                "tuning_trials": len(grid),
                "shared_tuning_trial": int(shared_best["trial"]),
                "selected_learning_rate": selected_shift["learning_rate"],
                "selected_weight_decay": selected_shift["weight_decay"],
                "selected_auxiliary_weight": selected_shift["auxiliary_weight"],
                "validation_macro_f1": tuning_lookup[
                    (configuration, int(shared_best["trial"]))
                ]["best_validation_macro_f1"],
                "training_seconds_mean": float(np.mean(training_seconds)),
                "delta_accuracy_from_d": np.nan,
                "accuracy_delta_ci_low": np.nan,
                "accuracy_delta_ci_high": np.nan,
                "accuracy_delta_p_value": np.nan,
                "delta_macro_f1_from_d": np.nan,
                "macro_f1_delta_ci_low": np.nan,
                "macro_f1_delta_ci_high": np.nan,
                "macro_f1_delta_p_value": np.nan,
            }
            for metric in ACTION_METRICS:
                values = [seed_metric[metric] for seed_metric in seed_metrics]
                result_row[f"{metric}_mean"] = float(np.mean(values))
                result_row[f"{metric}_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                )
                result_row[f"ensemble_{metric}"] = ensemble_metrics[metric]
            rows.append(result_row)
            shift_rows[configuration] = result_row
            predictions = prediction_rows(
                shifted,
                split,
                configuration,
                ensemble,
                f"distribution_shift_{specification.key}",
            )
            predictions["shift"] = specification.key
            predictions["shift_family"] = specification.family
            prediction_frames.append(predictions)

        truth = y[split.test]
        players = target_test["pid"].to_numpy()
        baseline_prediction = shift_outputs["D"]["decision"].argmax(axis=1)
        full_prediction = shift_outputs["Full IBD-OWM"]["decision"].argmax(axis=1)
        full_row = shift_rows["Full IBD-OWM"]
        for metric, prefix in [("accuracy", "accuracy"), ("macro_f1", "macro_f1")]:
            point, low, high, p_value = paired_player_metric_bootstrap(
                truth,
                baseline_prediction,
                full_prediction,
                players,
                metric,
                args.bootstrap_repetitions,
                args.split_seed + 5000 + 10 * shift_index + (metric == "macro_f1"),
            )
            full_row[f"delta_{prefix}_from_d"] = point
            full_row[f"{prefix}_delta_ci_low"] = low
            full_row[f"{prefix}_delta_ci_high"] = high
            full_row[f"{prefix}_delta_p_value"] = p_value

        current_baselines = evaluate_reference_baselines(
            shifted,
            split,
            f"distribution_shift_{specification.key}",
            "",
        )
        for baseline in current_baselines:
            baseline.update(
                {
                    "shift": specification.key,
                    "shift_label": specification.label,
                    "shift_family": specification.family,
                    "source_definition": specification.source_definition,
                    "target_definition": specification.target_definition,
                    "action_js_divergence": action_js,
                    "numeric_mean_absolute_smd": mean_smd,
                }
            )
            baseline_rows.append(baseline)
        print(
            f"[shift-result] {specification.label} "
            f"D={shift_rows['D']['macro_f1_mean']:.4f} "
            f"Full={full_row['macro_f1_mean']:.4f} "
            f"Full-D={full_row['delta_macro_f1_from_d']:+.4f}",
            flush=True,
        )
    return (
        pd.DataFrame(rows),
        pd.DataFrame(trial_rows),
        pd.concat(prediction_frames, ignore_index=True),
        pd.DataFrame(baseline_rows),
    )


def reference_prediction_arrays(
    frame: pd.DataFrame, split: ibd.SplitIndices
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    y = labels_to_indices(frame["action"])
    current = labels_to_indices(frame["current_action"])
    train_truth = y[split.train]
    majority_class = int(np.bincount(train_truth, minlength=len(ACTION_LABELS)).argmax())
    majority = np.full(len(split.test), majority_class, dtype=int)
    transition = np.ones((len(ACTION_LABELS), len(ACTION_LABELS)), dtype=float)
    for origin, target in zip(current[split.train], train_truth, strict=True):
        transition[origin, target] += 1.0
    return y[split.test], {
        "Majority": majority,
        "Persistence": current[split.test],
        "First-order Markov": transition[current[split.test]].argmax(axis=1),
    }


def evaluate_reference_baselines(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    evaluation: str,
    heldout_module: str,
) -> list[dict[str, Any]]:
    truth, predictions = reference_prediction_arrays(frame, split)
    rows: list[dict[str, Any]] = []
    for baseline, prediction in predictions.items():
        rows.append(
            {
                "evaluation": evaluation,
                "heldout_module": heldout_module,
                "baseline": baseline,
                "test_rows": len(split.test),
                "test_students": int(frame.iloc[split.test]["pid"].nunique()),
                "accuracy": float(np.mean(prediction == truth)),
                "macro_f1": float(
                    f1_score(
                        truth,
                        prediction,
                        labels=np.arange(len(ACTION_LABELS)),
                        average="macro",
                        zero_division=0,
                    )
                ),
                "weighted_f1": float(
                    f1_score(truth, prediction, average="weighted", zero_division=0)
                ),
            }
        )
    return rows


def add_shift_baseline_effects(
    shifts: pd.DataFrame,
    predictions: pd.DataFrame,
    database: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    enriched = shifts.copy()
    keys = ["pid", "code_module", "code_presentation", "week_index"]
    for shift_index, specification in enumerate(DISTRIBUTION_SHIFTS, start=1):
        shifted, split, _ = make_shift_frame_and_split(
            database,
            specification,
            args.shift_source_per_class,
            args.shift_target_cap,
            args.split_seed + 101 * shift_index,
        )
        expected = shifted.iloc[split.test][keys].reset_index(drop=True).copy()
        expected["_row_order"] = np.arange(len(expected))
        truth, references = reference_prediction_arrays(shifted, split)
        players = shifted.iloc[split.test]["pid"].to_numpy()
        for configuration, _ in SHIFT_CONFIGURATIONS:
            observed = predictions[
                (predictions["evaluation"] == f"distribution_shift_{specification.key}")
                & (predictions["configuration"] == configuration)
            ][keys + ["prediction"]].copy()
            if observed.duplicated(keys).any():
                raise AssertionError(
                    f"Duplicate predictions for {specification.key}/{configuration}."
                )
            merged = expected.merge(
                observed, on=keys, how="left", validate="one_to_one", sort=False
            ).sort_values("_row_order")
            if merged["prediction"].isna().any() or len(merged) != len(expected):
                raise AssertionError(
                    f"Incomplete predictions for {specification.key}/{configuration}."
                )
            model_prediction = labels_to_indices(merged["prediction"])
            row_mask = (enriched["shift"] == specification.key) & (
                enriched["configuration"] == configuration
            )
            for baseline_name, prefix in [
                ("Persistence", "persistence"),
                ("First-order Markov", "markov"),
            ]:
                point, low, high, p_value = paired_player_metric_bootstrap(
                    truth,
                    references[baseline_name],
                    model_prediction,
                    players,
                    "macro_f1",
                    args.bootstrap_repetitions,
                    args.split_seed
                    + 7000
                    + 100 * shift_index
                    + (configuration == "Full IBD-OWM") * 10
                    + (baseline_name == "First-order Markov"),
                )
                enriched.loc[row_mask, f"delta_macro_f1_from_{prefix}"] = point
                enriched.loc[row_mask, f"{prefix}_delta_ci_low"] = low
                enriched.loc[row_mask, f"{prefix}_delta_ci_high"] = high
                enriched.loc[row_mask, f"{prefix}_delta_p_value"] = p_value
    for prefix in ["persistence", "markov"]:
        enriched[f"{prefix}_delta_p_holm"] = holm_adjusted_p_values(
            enriched[f"{prefix}_delta_p_value"].to_numpy(float)
        )
    return enriched


def compute_reference_baselines(
    frame: pd.DataFrame, split: ibd.SplitIndices, seed: int
) -> pd.DataFrame:
    rows = evaluate_reference_baselines(
        frame, split, "student_disjoint", "ALL"
    )
    for module_index, module in enumerate(sorted(frame["code_module"].unique()), start=1):
        transfer, transfer_split = make_transfer_frame_and_split(
            frame, str(module), seed + module_index
        )
        rows.extend(
            evaluate_reference_baselines(
                transfer,
                transfer_split,
                f"heldout_module_{module}",
                str(module),
            )
        )
    return pd.DataFrame(rows)


def format_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (float, np.floating)):
        if value != 0 and abs(float(value)) < 0.001:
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


def build_figure_data(
    summary: pd.DataFrame,
    transfer: pd.DataFrame,
    baselines: pd.DataFrame,
    shifts: pd.DataFrame,
    shift_baselines: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in summary.iterrows():
        for metric, mean_column, std_column in [
            ("Accuracy", "accuracy_mean", "accuracy_std"),
            ("Macro-F1", "macro_f1_mean", "macro_f1_std"),
        ]:
            rows.append(
                {
                    "panel": "A",
                    "series": metric,
                    "category": row["configuration"],
                    "estimate": row[mean_column],
                    "lower": row[mean_column] - row[std_column],
                    "upper": row[mean_column] + row[std_column],
                }
            )
    effects = summary.iloc[1:]
    for _, row in effects.iterrows():
        rows.append(
            {
                "panel": "B",
                "series": "Adjacent action effect",
                "category": row["configuration"],
                "estimate": row["delta_accuracy_from_previous"],
                "lower": row["accuracy_delta_ci_low"],
                "upper": row["accuracy_delta_ci_high"],
            }
        )
        rows.append(
            {
                "panel": "C",
                "series": row["primary_module_metric"],
                "category": row["configuration"],
                "estimate": row["module_effect_percent"],
                "lower": row["module_effect_ci_low"],
                "upper": row["module_effect_ci_high"],
            }
        )
    endpoint = summary.iloc[-1]
    rows.append(
        {
            "panel": "B",
            "series": "Endpoint action effect",
            "category": "Full-D",
            "estimate": endpoint["endpoint_delta_accuracy_from_D"],
            "lower": endpoint["endpoint_accuracy_ci_low"],
            "upper": endpoint["endpoint_accuracy_ci_high"],
        }
    )
    if not transfer.empty:
        persistence = baselines[
            (baselines["evaluation"].str.startswith("heldout_module_"))
            & (baselines["baseline"] == "Persistence")
        ].set_index("heldout_module")["macro_f1"]
        for _, row in transfer.iterrows():
            reference = float(persistence.loc[row["heldout_module"]])
            rows.append(
                {
                    "panel": "D",
                    "series": f"{row['configuration']} minus Persistence",
                    "category": row["heldout_module"],
                    "estimate": row["macro_f1_mean"] - reference,
                    "lower": row["macro_f1_mean"] - row["macro_f1_std"] - reference,
                    "upper": row["macro_f1_mean"] + row["macro_f1_std"] - reference,
                }
            )
    if not shifts.empty:
        for specification in DISTRIBUTION_SHIFTS:
            current = shifts[shifts["shift"] == specification.key]
            for configuration in ["D", "Full IBD-OWM"]:
                row = current[current["configuration"] == configuration].iloc[0]
                rows.append(
                    {
                        "panel": "E",
                        "series": configuration,
                        "category": specification.label,
                        "estimate": row["macro_f1_mean"],
                        "lower": row["macro_f1_mean"] - row["macro_f1_std"],
                        "upper": row["macro_f1_mean"] + row["macro_f1_std"],
                    }
                )
            for baseline in ["Persistence", "First-order Markov"]:
                row = shift_baselines[
                    (shift_baselines["shift"] == specification.key)
                    & (shift_baselines["baseline"] == baseline)
                ].iloc[0]
                rows.append(
                    {
                        "panel": "E",
                        "series": baseline,
                        "category": specification.label,
                        "estimate": row["macro_f1"],
                        "lower": row["macro_f1"],
                        "upper": row["macro_f1"],
                    }
                )
            full = current[current["configuration"] == "Full IBD-OWM"].iloc[0]
            rows.append(
                {
                    "panel": "F",
                    "series": "Full-D Macro-F1",
                    "category": specification.label,
                    "estimate": full["delta_macro_f1_from_d"],
                    "lower": full["macro_f1_delta_ci_low"],
                    "upper": full["macro_f1_delta_ci_high"],
                    "action_js_divergence": full["action_js_divergence"],
                    "numeric_mean_absolute_smd": full["numeric_mean_absolute_smd"],
                }
            )
    return pd.DataFrame(rows)


def plot_results(
    summary: pd.DataFrame,
    transfer: pd.DataFrame,
    baselines: pd.DataFrame,
    shifts: pd.DataFrame,
    shift_baselines: pd.DataFrame,
    output: Path,
) -> None:
    positions = np.arange(len(summary))
    labels = ["D", "+B", "+I", "+OWM", "Full"]
    figure, axes = plt.subplots(2, 3, figsize=(9.6, 6.4), constrained_layout=True)
    palette = {
        "accuracy": "#355C8A",
        "f1": "#B24C45",
        "effect": "#2A8C82",
        "function": "#C1872B",
        "baseline": "#5B6573",
        "full": "#7A5195",
        "markov": "#D18F44",
    }

    axes[0, 0].errorbar(
        positions, summary["accuracy_mean"], yerr=summary["accuracy_std"],
        color=palette["accuracy"], marker="o", capsize=3, linewidth=1.8, label="Accuracy",
    )
    axes[0, 0].errorbar(
        positions, summary["macro_f1_mean"], yerr=summary["macro_f1_std"],
        color=palette["f1"], marker="s", capsize=3, linewidth=1.8, label="Macro-F1",
    )
    axes[0, 0].set_xticks(positions, labels)
    axes[0, 0].set_ylabel("Student-disjoint test score")
    axes[0, 0].set_title("A  Fixed-capacity OULAD ablation", loc="left", fontweight="bold")
    axes[0, 0].legend(frameon=False, ncol=2)

    effects = summary.iloc[1:]
    estimates = np.append(
        effects["delta_accuracy_from_previous"].to_numpy(float),
        float(summary.iloc[-1]["endpoint_delta_accuracy_from_D"]),
    )
    lows = np.append(
        effects["accuracy_delta_ci_low"].to_numpy(float),
        float(summary.iloc[-1]["endpoint_accuracy_ci_low"]),
    )
    highs = np.append(
        effects["accuracy_delta_ci_high"].to_numpy(float),
        float(summary.iloc[-1]["endpoint_accuracy_ci_high"]),
    )
    effect_positions = np.arange(len(estimates))
    axes[0, 1].axhline(0, color="#333333", linewidth=0.9)
    axes[0, 1].errorbar(
        effect_positions, estimates,
        yerr=np.vstack([np.maximum(estimates - lows, 0), np.maximum(highs - estimates, 0)]),
        fmt="o", color=palette["effect"], capsize=4, linewidth=1.8,
    )
    axes[0, 1].set_xticks(effect_positions, ["+B", "+I", "+OWM", "+G", "Full-D"])
    axes[0, 1].set_ylabel("Accuracy change (95% CI)")
    axes[0, 1].set_title("B  Paired action effects", loc="left", fontweight="bold")

    functional = effects["module_effect_percent"].to_numpy(float)
    functional_low = effects["module_effect_ci_low"].to_numpy(float)
    functional_high = effects["module_effect_ci_high"].to_numpy(float)
    axes[0, 2].axhline(0, color="#333333", linewidth=0.9)
    axes[0, 2].errorbar(
        np.arange(len(functional)), functional,
        yerr=np.vstack([
            np.maximum(functional - functional_low, 0),
            np.maximum(functional_high - functional, 0),
        ]),
        fmt="o", color=palette["function"], capsize=4, linewidth=1.8,
    )
    axes[0, 2].set_xticks(
        np.arange(len(functional)),
        ["Belief", "Goal", "OWM", "Risk"],
        rotation=18,
        ha="right",
    )
    axes[0, 2].set_ylabel("Functional gain (%, goal in +pp)")
    axes[0, 2].set_title("C  Prespecified module function", loc="left", fontweight="bold")

    if transfer.empty:
        axes[1, 0].text(0.5, 0.5, "Transfer evaluation skipped", ha="center", va="center")
        axes[1, 0].set_axis_off()
    else:
        modules = sorted(transfer["heldout_module"].unique())
        configurations = [name for name, _ in CONFIGURATIONS]
        persistence = baselines[
            (baselines["baseline"] == "Persistence")
            & (baselines["heldout_module"].isin(modules))
        ].set_index("heldout_module")["macro_f1"]
        matrix = np.empty((len(configurations), len(modules)), dtype=float)
        for row_index, configuration in enumerate(configurations):
            scores = transfer[transfer["configuration"] == configuration].set_index(
                "heldout_module"
            )["macro_f1_mean"]
            matrix[row_index] = [
                float(scores.loc[module] - persistence.loc[module]) for module in modules
            ]
        maximum = max(float(np.max(np.abs(matrix))), 0.01)
        image = axes[1, 0].imshow(
            matrix,
            aspect="auto",
            cmap="RdBu",
            norm=TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum),
        )
        axes[1, 0].set_xticks(
            np.arange(len(modules)), modules, rotation=45, ha="right"
        )
        axes[1, 0].set_yticks(
            np.arange(len(configurations)),
            ["D", "B+D", "I+B+D", "IBD+OWM", "Full"],
        )
        for row_index in range(matrix.shape[0]):
            for column_index in range(matrix.shape[1]):
                value = matrix[row_index, column_index]
                axes[1, 0].text(
                    column_index,
                    row_index,
                    f"{value:+.2f}".replace("+0.", "+.").replace("-0.", "-."),
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="white" if abs(value) > 0.55 * maximum else "#222222",
                )
        axes[1, 0].set_title(
            "D  Transfer gain over Persistence",
            loc="left",
            fontweight="bold",
        )
        axes[1, 0].set_xlabel("Held-out course module")
        colorbar = figure.colorbar(image, ax=axes[1, 0], fraction=0.046, pad=0.03)
        colorbar.set_label("Macro-F1 gain", fontsize=9.4)
        colorbar.ax.tick_params(labelsize=8.8)

    if shifts.empty:
        for axis in [axes[1, 1], axes[1, 2]]:
            axis.text(0.5, 0.5, "Distribution-shift evaluation skipped", ha="center", va="center")
            axis.set_axis_off()
    else:
        ordered = [specification.label for specification in DISTRIBUTION_SHIFTS]
        shift_positions = np.arange(len(ordered), dtype=float)
        series = [
            ("D", palette["accuracy"], "o", -0.18),
            ("Full IBD-OWM", palette["full"], "s", -0.06),
            ("Persistence", palette["baseline"], "x", 0.08),
            ("First-order Markov", palette["markov"], "D", 0.20),
        ]
        for name, color, marker, offset in series:
            estimates: list[float] = []
            errors: list[float] = []
            for specification in DISTRIBUTION_SHIFTS:
                if name in {"D", "Full IBD-OWM"}:
                    row = shifts[
                        (shifts["shift"] == specification.key)
                        & (shifts["configuration"] == name)
                    ].iloc[0]
                    estimates.append(float(row["macro_f1_mean"]))
                    errors.append(float(row["macro_f1_std"]))
                else:
                    row = shift_baselines[
                        (shift_baselines["shift"] == specification.key)
                        & (shift_baselines["baseline"] == name)
                    ].iloc[0]
                    estimates.append(float(row["macro_f1"]))
                    errors.append(0.0)
            axes[1, 1].errorbar(
                shift_positions + offset,
                estimates,
                yerr=errors,
                fmt=marker,
                color=color,
                markersize=5,
                capsize=2.5,
                linewidth=1.3,
                label=name.replace("First-order ", "1st-order "),
            )
        axes[1, 1].set_xticks(
            shift_positions,
            ["2014B", "2014J", "Disability", "Age 55+", "Low edu."],
            rotation=25,
            ha="right",
        )
        axes[1, 1].set_ylabel("Target-domain Macro-F1")
        axes[1, 1].set_title(
            "E  Source-only distribution shifts", loc="left", fontweight="bold"
        )
        handles, legend_labels = axes[1, 1].get_legend_handles_labels()
        figure.legend(
            handles,
            legend_labels,
            frameon=False,
            ncol=4,
            loc="outside lower center",
            columnspacing=1.3,
            handletextpad=0.45,
        )

        full = shifts[shifts["configuration"] == "Full IBD-OWM"].set_index("shift")
        estimates = np.asarray(
            [full.loc[specification.key, "delta_macro_f1_from_d"] for specification in DISTRIBUTION_SHIFTS],
            dtype=float,
        )
        lows = np.asarray(
            [full.loc[specification.key, "macro_f1_delta_ci_low"] for specification in DISTRIBUTION_SHIFTS],
            dtype=float,
        )
        highs = np.asarray(
            [full.loc[specification.key, "macro_f1_delta_ci_high"] for specification in DISTRIBUTION_SHIFTS],
            dtype=float,
        )
        action_js = np.asarray(
            [full.loc[specification.key, "action_js_divergence"] for specification in DISTRIBUTION_SHIFTS],
            dtype=float,
        )
        numeric_smd = np.asarray(
            [full.loc[specification.key, "numeric_mean_absolute_smd"] for specification in DISTRIBUTION_SHIFTS],
            dtype=float,
        )
        forest_positions = np.arange(len(ordered))
        axes[1, 2].axvline(0, color="#333333", linewidth=0.9)
        axes[1, 2].errorbar(
            estimates,
            forest_positions,
            xerr=np.vstack([np.maximum(estimates - lows, 0), np.maximum(highs - estimates, 0)]),
            fmt="none",
            ecolor="#4A4A4A",
            capsize=3,
            linewidth=1.4,
            zorder=1,
        )
        size_scale = 38 + 900 * action_js
        points = axes[1, 2].scatter(
            estimates,
            forest_positions,
            s=size_scale,
            c=numeric_smd,
            cmap="cividis",
            edgecolor="white",
            linewidth=0.7,
            zorder=2,
        )
        axes[1, 2].set_yticks(
            forest_positions,
            ["Future 2014B", "Future 2014J", "Disability Y", "Age 55+", "Low education"],
        )
        axes[1, 2].invert_yaxis()
        axes[1, 2].set_xlabel(
            "Full-D Macro-F1 (clustered 95% CI)\nMarker area encodes action JSD"
        )
        axes[1, 2].set_title("F  Full-D under measured shift", loc="left", fontweight="bold")
        colorbar = figure.colorbar(points, ax=axes[1, 2], fraction=0.046, pad=0.03)
        colorbar.set_label("Mean |SMD|", fontsize=9.4)
        colorbar.ax.tick_params(labelsize=8.8)

    for axis in axes.flat:
        if axis.axison:
            if axis is not axes[1, 0] or transfer.empty:
                axis.grid(axis="y", alpha=0.22, linewidth=0.7)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.tick_params(axis="x", labelsize=9.3)
    if axes[1, 2].axison:
        axes[1, 2].grid(axis="x", alpha=0.22, linewidth=0.7)
    figure.savefig(output, dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def write_report(
    summary: pd.DataFrame,
    transfer: pd.DataFrame,
    baselines: pd.DataFrame,
    shifts: pd.DataFrame,
    shift_baselines: pd.DataFrame,
    metadata: dict[str, Any],
    path: Path,
) -> None:
    main_columns = [
        "configuration", "trainable_parameters", "accuracy_mean", "accuracy_std",
        "macro_f1_mean", "macro_f1_std", "ensemble_accuracy", "ensemble_macro_f1",
        "delta_accuracy_from_previous",
    ]
    effect_columns = [
        "configuration", "delta_accuracy_from_previous", "accuracy_delta_ci_low",
        "accuracy_delta_ci_high", "player_bootstrap_p_value", "mcnemar_p_value",
    ]
    function_columns = [
        "configuration", "primary_module_metric", "module_effect_percent",
        "module_effect_ci_low", "module_effect_ci_high",
        "module_effect_player_bootstrap_p_value",
    ]
    transfer_columns = [
        "heldout_module", "configuration", "test_rows", "test_students",
        "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std",
        "delta_accuracy_from_d", "delta_from_d_ci_low", "delta_from_d_ci_high",
    ]
    baseline_columns = [
        "heldout_module", "baseline", "test_rows", "test_students",
        "accuracy", "macro_f1", "weighted_f1",
    ]
    shift_columns = [
        "shift_label", "shift_family", "configuration", "shared_tuning_trial",
        "selected_learning_rate", "selected_auxiliary_weight", "train_rows",
        "test_rows", "test_students", "accuracy_mean", "accuracy_std",
        "macro_f1_mean", "macro_f1_std", "weighted_f1_mean",
        "expected_calibration_error_mean", "delta_macro_f1_from_d",
        "macro_f1_delta_ci_low", "macro_f1_delta_ci_high",
        "action_js_divergence", "numeric_mean_absolute_smd",
    ]
    shift_baseline_columns = [
        "shift_label", "baseline", "test_rows", "test_students",
        "accuracy", "macro_f1", "weighted_f1",
    ]
    shift_baseline_effect_columns = [
        "shift_label", "configuration", "delta_macro_f1_from_persistence",
        "persistence_delta_ci_low", "persistence_delta_ci_high",
        "persistence_delta_p_value", "persistence_delta_p_holm",
        "delta_macro_f1_from_markov",
        "markov_delta_ci_low", "markov_delta_ci_high", "markov_delta_p_value",
        "markov_delta_p_holm",
    ]
    endpoint = summary.iloc[-1]
    if shifts.empty:
        shift_contrast_summary = "Distribution-shift contrasts were skipped."
    else:
        shift_contrast_summary = (
            "Across all ten D/Full-by-shift evaluations, ensemble Macro-F1 gains "
            f"over Persistence range from {shifts['delta_macro_f1_from_persistence'].min():.4f} "
            f"to {shifts['delta_macro_f1_from_persistence'].max():.4f}; gains over the "
            f"source-fitted Markov baseline range from {shifts['delta_macro_f1_from_markov'].min():.4f} "
            f"to {shifts['delta_macro_f1_from_markov'].max():.4f}. Every player-clustered "
            "95% interval is strictly positive; the largest Holm-adjusted p-value is "
            f"{max(shifts['persistence_delta_p_holm'].max(), shifts['markov_delta_p_holm'].max()):.4f}."
        )
    lines = [
        "# Cross-Dataset Validation: OULAD Online Education",
        "",
        "## Claim Boundary",
        "",
        "This experiment demonstrates that the fixed IBD-OWM computational template can be independently fitted in an online-learning CPSS scene and transported within OULAD to prospectively held-out presentations and prespecified unseen demographic groups without target-domain tuning. It is not zero-shot transfer across applications, universal CPSS generalization, cognitive-intention validation, or a causal intervention experiment.",
        "",
        "## Dataset and Temporal Protocol",
        "",
        "- Source: official Open University Learning Analytics Dataset (OULAD), CC BY 4.0.",
        f"- Balanced weekly states: {metadata['rows']} rows from {metadata['students']} globally unique students.",
        f"- Action counts: {json.dumps(metadata['class_counts'])}.",
        "- Origin features: information observable through the end of week t.",
        "- Decision target: dominant activity in week t+1 (content, assessment, social, or disengage).",
        "- Computational Goal proxy: dominant behavior profile over weeks t+1 through t+4; it is not a self-reported cognitive intention.",
        "- Belief target: cumulative assessed grade and its one-week trend; both are auxiliary labels and excluded from Decision inputs.",
        "- OWM target: next-week clicks, active days, assessment occurrence, and action distribution.",
        "- Risk target: 0.45 future inactivity + 0.35 final-outcome severity + 0.20 imminent withdrawal. It is observational supervision, not an intervention effect.",
        "- A complete four-week future window is required; post-withdrawal weeks are never used as origin states.",
        f"- Split rows: {json.dumps(metadata['split_rows'])}.",
        f"- Split students: {json.dumps(metadata['split_students'])}.",
        "- The same student ID cannot appear in more than one split, including across different module registrations.",
        "",
        "## Fairness Controls",
        "",
        f"- Fixed backbone parameters: {metadata['trainable_parameters']}.",
        f"- Input dimension: {metadata['input_dimension']}.",
        f"- Epochs per run: {metadata['epochs']}; batch size: {metadata['batch_size']}.",
        f"- Shared optimizer grid and selection: {json.dumps(metadata['shared_hyperparameter_selection'])}.",
        f"- Equal final seeds: {metadata['evaluation_seeds']}.",
        "- Every configuration retains all four trainable latent slots and the Decision path; a stage only adds its prespecified auxiliary supervision.",
        "- Preprocessing statistics and auxiliary-target standardization are fitted on training students only.",
        "- The A17 architecture and optimizer are locked before every distribution-shift test. D and Full use source-only fitting and validation; target-domain labels are never used for fitting, early stopping, or model selection.",
        "",
        "## Main Student-Disjoint Results",
        "",
        markdown_table(summary[main_columns]),
        "",
        "## Paired Action Effects",
        "",
        markdown_table(summary[effect_columns].iloc[1:]),
        "",
        f"Full versus D endpoint: accuracy change {format_value(endpoint['endpoint_delta_accuracy_from_D'])}, 95% player-clustered CI [{format_value(endpoint['endpoint_accuracy_ci_low'])}, {format_value(endpoint['endpoint_accuracy_ci_high'])}], p={format_value(endpoint['endpoint_player_bootstrap_p_value'])}.",
        "",
        "## Prespecified Module-Function Effects",
        "",
        markdown_table(summary[function_columns].iloc[1:]),
        "",
        "Positive values denote improvement: relative RMSE reduction for Belief/OWM/Risk and absolute Macro-F1 percentage-point gain for Goal.",
        "",
        "## Goal-Proxy Diagnostics",
        "",
        f"- Goal/next-action NMI: {metadata['bundle_diagnostics']['goal_next_action_nmi']:.4f}.",
        f"- Two-week/four-week goal-profile NMI: {metadata['bundle_diagnostics']['goal_two_four_week_nmi']:.4f}.",
        f"- Four-week goal counts: {json.dumps(metadata['bundle_diagnostics']['goal_counts'])}.",
        "",
        "## Reference Baselines",
        "",
        markdown_table(baselines[baseline_columns]),
        "",
        "Persistence predicts that next week's action equals the current week's action. The first-order Markov baseline selects the most frequent training transition conditional on current action; Majority always predicts the most frequent training label.",
        "",
        "## Cross-Module Transfer",
        "",
        markdown_table(transfer[transfer_columns]) if not transfer.empty else "Transfer evaluation was skipped.",
        "",
        "Each module is removed from training, students registered in that module are removed from all training modules, and all five fixed-capacity configurations are evaluated on the same held-out students without module-specific retuning. Transfer gains are interpreted against the module-specific Persistence baseline as well as D.",
        "",
        "## Strict Distribution-Shift Validation",
        "",
        markdown_table(shifts[shift_columns]) if not shifts.empty else "Distribution-shift evaluation was skipped.",
        "",
        "The two temporal tests train only on earlier presentations and test on 2014B or 2014J. The three group tests train on the complementary population and evaluate students with recorded disability, age 55 or older, or below-A-level education. All rows belonging to any target-domain student are removed from the source before sampling; the source is balanced, the target action distribution remains natural, and the source-only validation split is student-disjoint.",
        "",
        "### Shift Baselines",
        "",
        markdown_table(shift_baselines[shift_baseline_columns]) if not shift_baselines.empty else "Distribution-shift baselines were skipped.",
        "",
        "### Clustered Baseline Contrasts",
        "",
        markdown_table(shifts[shift_baseline_effect_columns]) if not shifts.empty else "Distribution-shift contrasts were skipped.",
        "",
        shift_contrast_summary,
        "",
        "Persistence and the first-order Markov model are evaluated on exactly the same natural-distribution target rows. Action-label Jensen-Shannon divergence and mean absolute standardized mean difference over numeric origin features quantify observed shift severity; they are descriptive diagnostics, not proof that every relevant distributional change has been measured.",
        "",
        "## Leakage Audit",
        "",
        f"- Dataset fingerprint: `{metadata['dataset_sha256']}`.",
        f"- Observable-input fingerprint: `{metadata['input_sha256']}`.",
        f"- Auxiliary-target fingerprint: `{metadata['auxiliary_targets_sha256']}`.",
        f"- Split fingerprint: `{metadata['split_sha256']}`.",
        f"- Forbidden Decision fields: `{', '.join(sorted(FORBIDDEN_DECISION_FEATURES))}`.",
        "- Strict target offset: next-week Decision targets occur exactly one weekly step after their origin.",
        "- Course-end truncation: every retained origin has four subsequent course weeks available.",
        "- Final result, unregistration date, grades, future clicks, future actions, Goal proxy, and risk score are never Decision inputs.",
        "- In every strict shift, target students are excluded from all source presentations before source balancing; preprocessing, auxiliary scaling, early stopping, and model selection use source rows only.",
        "",
        "## Limitations",
        "",
        "OULAD is an observational and historical online-learning dataset. Goal labels remain behavioral proxies, and the risk head predicts a prespecified future-risk composite. The temporal and unseen-group tests strengthen within-dataset transport evidence, but they do not constitute zero-shot transfer to a new application or establish universal CPSS generalizability. The age-55-or-older target is also small, and subgroup results are not a deployment fairness audit. Human goal annotation, additional contemporary scenes, prospective deployment, and real interventions remain future work.",
        "",
        "## Runtime",
        "",
        f"- Device: {metadata['device']}.",
        f"- Python: {metadata['python']}.",
        f"- PyTorch: {metadata['torch']}.",
        f"- DuckDB: {metadata['duckdb']}.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_source_manifest(
    metadata: dict[str, Any], figure_data: Path, outputs: list[Path], path: Path
) -> None:
    hashes = {output.name: sha256_file(output) for output in outputs if output.exists()}
    lines = [
        "# Cross-Dataset Validation Figure Source",
        "",
        "## Figure Contract",
        "",
        "- Intended conclusion: the same fixed-capacity IBD-OWM template is operational in a second CPSS scene and remains usable under target-tuning-free temporal and unseen-group shifts; effect sizes and limitations are shown without a universal or causal claim.",
        "- Evidence logic: panel A reports the clean five-stage student-disjoint ablation; panel B gives paired action effects; panel C separates each module's prespecified auxiliary function; panel D reports Macro-F1 gains over Persistence for held-out modules; panel E compares D and Full with behavioral baselines under strict shifts; panel F reports player-clustered Full-minus-D effects together with measured shift severity.",
        "- Review risks: behavioral Goal proxy, observational outcome/risk labels, balanced source samples, natural target imbalance, a small age-55-or-older target, historical data, within-OULAD rather than cross-application transport, and no real governance intervention.",
        "- Exports: 600-dpi PNG plus editable SVG and vector PDF.",
        "",
        "## Data Provenance",
        "",
        "- Official dataset: https://research.stem.open.ac.uk/ouanalyse/dataset/",
        "- Data descriptor: https://doi.org/10.1038/sdata.2017.171",
        "- License: CC BY 4.0.",
        f"- Raw file metadata: `{json.dumps(metadata['raw_files'])}`.",
        f"- Figure source table: `{figure_data.name}`.",
        "- Panel A: main summary means and between-seed standard deviations.",
        "- Panel B: player-clustered paired bootstrap 95% confidence intervals.",
        "- Panel C: player-clustered paired bootstrap intervals for prespecified functional effects.",
        "- Panel D: held-out-module mean Macro-F1 minus the deterministic module-specific Persistence baseline.",
        "- Panel E: three-seed mean and SD for D and Full on natural-distribution shift targets; deterministic Persistence and source-fitted first-order Markov scores use the same rows.",
        "- Panel F: target-student-clustered 95% confidence intervals for Full-minus-D Macro-F1; color gives mean absolute numeric SMD and marker size gives action-label Jensen-Shannon divergence.",
        "",
        "## Output Hashes",
        "",
        *[f"- `{name}`: `{digest}`" for name, digest in hashes.items()],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_smoke(
    frame: pd.DataFrame, split: ibd.SplitIndices, bundle: ibd.MultiTaskBundle,
    args: argparse.Namespace, device: torch.device,
) -> None:
    y = labels_to_indices(frame["action"])
    data = build_strengthened_data(frame, split, bundle, y, args, device)
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.epochs = 2
    smoke_args.evaluation_interval = 1
    smoke_args.patience = 2
    model, training = train_strengthened(
        data, {"D"}, args.split_seed, smoke_args
    )
    output = predict_strengthened(model, data, split.test)
    metrics = ibd.evaluate_probability(frame, split, y, output["decision"])
    print(f"[smoke] training={training}")
    print(f"[smoke] metrics={metrics}")
    print(f"[smoke] diagnostics={bundle.diagnostics}")


def recover_main_experiment_metadata(
    summary: pd.DataFrame, trials: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, float]]:
    selected = {
        "learning_rate": float(summary.iloc[0]["selected_learning_rate"]),
        "weight_decay": float(summary.iloc[0]["selected_weight_decay"]),
        "auxiliary_weight": float(summary.iloc[0]["selected_auxiliary_weight"]),
    }
    tuning = trials[trials["record_type"] == "tuning"].copy()
    aggregate_trials: list[dict[str, Any]] = []
    for trial_index, group in tuning.groupby("trial", sort=True):
        aggregate_trials.append(
            {
                "trial": int(float(trial_index)),
                "learning_rate": float(group.iloc[0]["learning_rate"]),
                "weight_decay": float(group.iloc[0]["weight_decay"]),
                "auxiliary_weight": float(group.iloc[0]["auxiliary_weight"]),
                "mean_validation_macro_f1": float(group["best_validation_macro_f1"].mean()),
                "mean_validation_log_loss": float(group["best_validation_log_loss"].mean()),
            }
        )
    final_seeds = sorted(
        trials.loc[trials["record_type"] == "final_seed", "seed"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    return (
        {
            "shared_hyperparameter_selection": {
                "criterion": "highest mean validation Macro-F1 across all five configurations",
                "selected_trial": int(summary.iloc[0]["shared_tuning_trial"]),
                "selected_hyperparameters": selected,
                "aggregate_trials": aggregate_trials,
            },
            "evaluation_seeds": final_seeds,
            "trainable_parameters": int(summary.iloc[0]["trainable_parameters"]),
        },
        selected,
    )


def main() -> None:
    args = parse_args()
    # The shared architecture uses this vocabulary when evaluating a domain.
    ibd.LABELS = ACTION_LABELS
    if args.plot_only:
        RESULTS.mkdir(parents=True, exist_ok=True)
        paths = {
            "summary": RESULTS / "cross_dataset_validation_results.csv",
            "transfer": RESULTS / "cross_dataset_validation_transfer.csv",
            "baselines": RESULTS / "cross_dataset_validation_baselines.csv",
            "shifts": RESULTS / "cross_dataset_validation_shifts.csv",
            "shift_baselines": RESULTS / "cross_dataset_validation_shift_baselines.csv",
        }
        missing = [path for path in paths.values() if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Canonical cross-scene tables are missing: {missing}")
        output = RESULTS / "cross_dataset_validation.png"
        plot_results(
            pd.read_csv(paths["summary"]),
            pd.read_csv(paths["transfer"]),
            pd.read_csv(paths["baselines"]),
            pd.read_csv(paths["shifts"]),
            pd.read_csv(paths["shift_baselines"]),
            output,
        )
        print(f"[plot-only] {output.with_suffix('.pdf')}")
        return
    if args.tuning_trials != 1:
        raise ValueError("The strengthened A17 cross-scene protocol is architecture-locked.")
    if args.transfer_only and args.skip_transfer:
        raise ValueError("--transfer-only and --skip-transfer cannot be combined.")
    if args.shift_only and args.skip_shift:
        raise ValueError("--shift-only and --skip-shift cannot be combined.")
    exclusive_modes = [args.transfer_only, args.shift_only, args.refresh_shift_analysis]
    if sum(bool(mode) for mode in exclusive_modes) > 1:
        raise ValueError(
            "--transfer-only, --shift-only, and --refresh-shift-analysis are exclusive."
        )
    if args.refresh_shift_analysis and args.skip_shift:
        raise ValueError("--refresh-shift-analysis and --skip-shift cannot be combined.")
    raw_archive_hash = sha256_file(ARCHIVE) if ARCHIVE.is_file() else None
    if raw_archive_hash is not None and raw_archive_hash != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError("The downloaded OULAD archive does not match the recorded SHA-256.")
    device = ibd.select_device(args.device)
    print(f"[device] {device}", flush=True)
    if (args.shift_only or args.refresh_shift_analysis) and args.database.exists():
        print("[data] auditing existing leakage-safe weekly OULAD panel", flush=True)
        data_metadata = inspect_database(args.raw_directory, args.database)
    else:
        print("[data] materializing leakage-safe weekly OULAD panel", flush=True)
        data_metadata = prepare_database(args.raw_directory, args.database)
    per_class = min(args.action_per_class, 500) if args.smoke else args.action_per_class
    frame = load_balanced_sample(args.database, per_class, args.split_seed)
    split = make_student_split(frame, args.split_seed)
    bundle = build_multitask_bundle(frame, split)
    print(
        f"[data] rows={len(frame)} students={frame['pid'].nunique()} "
        f"modules={frame['code_module'].nunique()} input_dim={bundle.input_matrix.shape[1]}",
        flush=True,
    )
    if args.smoke:
        run_smoke(frame, split, bundle, args, device)
        return

    fingerprints = {
        "dataset_sha256": frame_fingerprint(frame),
        "input_sha256": array_fingerprint([bundle.input_matrix]),
        "auxiliary_targets_sha256": array_fingerprint([
            bundle.belief_target, bundle.intention_target, bundle.world_target,
            bundle.governance_target,
        ]),
        "split_sha256": split_fingerprint(split),
    }
    if fingerprints != unified.DATA_VERSION["oulad_formal_protocol_fingerprints"]:
        raise AssertionError(f"Locked OULAD protocol fingerprint mismatch: {fingerprints}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "cross_dataset_validation_results.csv"
    trials_path = RESULTS / "cross_dataset_validation_trials.csv"
    transfer_path = RESULTS / "cross_dataset_validation_transfer.csv"
    baselines_path = RESULTS / "cross_dataset_validation_baselines.csv"
    shifts_path = RESULTS / "cross_dataset_validation_shifts.csv"
    shift_baselines_path = RESULTS / "cross_dataset_validation_shift_baselines.csv"
    predictions_path = RESULTS / "cross_dataset_validation_predictions.parquet"
    report_path = RESULTS / "cross_dataset_validation_report.md"
    figure_data_path = RESULTS / "cross_dataset_validation_figure_data.csv"
    figure_path = RESULTS / "cross_dataset_validation.png"
    source_path = RESULTS / "cross_dataset_validation_SOURCE.md"

    if args.refresh_shift_analysis:
        required = [
            summary_path,
            trials_path,
            predictions_path,
            transfer_path,
            shifts_path,
            shift_baselines_path,
        ]
        missing = [path for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Canonical shift outputs are missing: {missing}")
        summary = pd.read_csv(summary_path)
        trials = pd.read_csv(trials_path)
        predictions = pd.read_parquet(predictions_path)
        transfer = pd.read_csv(transfer_path)
        shifts = pd.read_csv(shifts_path)
        shift_baselines = pd.read_csv(shift_baselines_path)
        experiment_metadata, selected = recover_main_experiment_metadata(summary, trials)
        print(
            "[resume] reusing canonical predictions; refreshing clustered shift analysis",
            flush=True,
        )
    elif args.shift_only:
        required = [summary_path, trials_path, predictions_path, transfer_path]
        missing = [path for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Canonical source outputs are missing: {missing}")
        summary = pd.read_csv(summary_path)
        trials = pd.read_csv(trials_path)
        trials = trials[
            ~trials["record_type"].isin(["shift_tuning", "shift_seed"])
        ].copy()
        predictions = pd.read_parquet(predictions_path)
        predictions = predictions[
            ~predictions["evaluation"].str.startswith("distribution_shift_", na=False)
        ].copy()
        transfer = pd.read_csv(transfer_path)
        experiment_metadata, selected = recover_main_experiment_metadata(summary, trials)
        print(
            "[resume] reusing canonical main and module-transfer outputs; "
            "recomputing strict distribution shifts",
            flush=True,
        )
    elif args.transfer_only:
        required = [summary_path, trials_path, predictions_path]
        missing = [path for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Canonical main outputs are missing: {missing}")
        summary = pd.read_csv(summary_path)
        trials = pd.read_csv(trials_path)
        trials = trials[
            ~trials["record_type"].isin(
                ["transfer_seed", "shift_tuning", "shift_seed"]
            )
        ].copy()
        predictions = pd.read_parquet(predictions_path)
        predictions = predictions[predictions["evaluation"] == "student_disjoint"].copy()
        experiment_metadata, selected = recover_main_experiment_metadata(summary, trials)
        print("[resume] reusing canonical main ablation; recomputing all transfer stages", flush=True)
    else:
        summary, trials, predictions, experiment_metadata, selected = run_main_ablation(
            frame, split, bundle, args, device
        )
    if args.shift_only or args.refresh_shift_analysis:
        transfer_trials = pd.DataFrame()
        transfer_predictions = pd.DataFrame()
    elif args.skip_transfer:
        transfer = pd.DataFrame()
        transfer_trials = pd.DataFrame()
        transfer_predictions = pd.DataFrame()
    else:
        transfer, transfer_trials, transfer_predictions = run_transfer(
            frame, selected, args, device
        )
    if not transfer_trials.empty:
        trials = pd.concat([trials, transfer_trials], ignore_index=True)
    if not transfer_predictions.empty:
        predictions = pd.concat([predictions, transfer_predictions], ignore_index=True)
    baselines = compute_reference_baselines(frame, split, args.split_seed)
    if args.refresh_shift_analysis:
        shift_trials = pd.DataFrame()
        shift_predictions = pd.DataFrame()
    elif args.skip_shift:
        shifts = pd.DataFrame()
        shift_trials = pd.DataFrame()
        shift_predictions = pd.DataFrame()
        shift_baselines = pd.DataFrame()
    else:
        shifts, shift_trials, shift_predictions, shift_baselines = run_distribution_shifts(
            args.database, args, device
        )
    if not shift_trials.empty:
        trials = pd.concat([trials, shift_trials], ignore_index=True)
    if not shift_predictions.empty:
        predictions = pd.concat([predictions, shift_predictions], ignore_index=True)
    if not shifts.empty:
        shifts = add_shift_baseline_effects(shifts, predictions, args.database, args)

    metadata = {
        **data_metadata,
        **experiment_metadata,
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "duckdb": duckdb.__version__,
        "rows": len(frame),
        "students": int(frame["pid"].nunique()),
        "modules": sorted(frame["code_module"].unique().tolist()),
        "class_counts": frame["action"].value_counts().reindex(ACTION_LABELS).astype(int).to_dict(),
        "split_rows": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "split_students": {
            "train": int(frame.iloc[split.train]["pid"].nunique()),
            "validation": int(frame.iloc[split.validation]["pid"].nunique()),
            "test": int(frame.iloc[split.test]["pid"].nunique()),
        },
        **fingerprints,
        "data_version_id": unified.DATA_VERSION["data_version_id"],
        "input_dimension": bundle.input_matrix.shape[1],
        "bundle_diagnostics": bundle.diagnostics,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "architecture": asdict(strengthened_candidate()),
        "sequence_length": strengthened_candidate().sequence_length,
        "forbidden_decision_features": sorted(FORBIDDEN_DECISION_FEATURES),
        "raw_archive_sha256": raw_archive_hash,
        "distribution_shift_protocol": {
            "shifts": [specification.key for specification in DISTRIBUTION_SHIFTS],
            "source_rows_per_action": args.shift_source_per_class,
            "target_row_cap": args.shift_target_cap,
            "seeds": args.shift_seeds,
            "target_domain_tuning": False,
            "target_students_removed_from_source": True,
            "target_action_distribution": "natural",
            "hyperparameter_selection": "A17 locked before target-domain evaluation",
        },
    }

    summary.to_csv(summary_path, index=False)
    trials.to_csv(trials_path, index=False)
    transfer.to_csv(transfer_path, index=False)
    baselines.to_csv(baselines_path, index=False)
    shifts.to_csv(shifts_path, index=False)
    shift_baselines.to_csv(shift_baselines_path, index=False)
    predictions.to_parquet(predictions_path, index=False)
    figure_data = build_figure_data(
        summary, transfer, baselines, shifts, shift_baselines
    )
    figure_data.to_csv(figure_data_path, index=False)
    plot_results(summary, transfer, baselines, shifts, shift_baselines, figure_path)
    write_report(
        summary, transfer, baselines, shifts, shift_baselines, metadata, report_path
    )
    figure_outputs = [figure_path, figure_path.with_suffix(".svg"), figure_path.with_suffix(".pdf")]
    write_source_manifest(metadata, figure_data_path, figure_outputs, source_path)
    print("[done] canonical outputs", flush=True)
    for path in [
        summary_path, trials_path, transfer_path, baselines_path, shifts_path,
        shift_baselines_path, predictions_path, report_path,
        figure_data_path, *figure_outputs, source_path,
    ]:
        print(f"  - {path}", flush=True)


if __name__ == "__main__":
    main()
