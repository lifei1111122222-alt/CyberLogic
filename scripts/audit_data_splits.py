"""Reproducible player-isolation and temporal-leakage audit."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_belief_validation as belief


DATABASE = ROOT / "data" / "interim" / "powerwash.duckdb"
PREDICTIONS = ROOT / "results" / "belief_validation_predictions.parquet"
REPORT = ROOT / "results" / "data_leakage_audit.md"
ACTION_PER_CLASS = 8000
MAX_ACTION_GAP_MINUTES = 720
SPLIT_SEED = 2026


def player_hash(players: set[str]) -> str:
    payload = "\n".join(sorted(players)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def player_set(frame: pd.DataFrame) -> set[str]:
    return set(frame["pid"].astype(str))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def action_time_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    origin = pd.to_datetime(frame["time"], errors="coerce")
    target = pd.to_datetime(frame["next_time"], errors="coerce")
    gap = (target - origin).dt.total_seconds()
    require(origin.notna().all() and target.notna().all(), "Missing action timestamps.")
    require((gap > 0).all(), "An action target is not strictly later than its origin.")
    require(
        (gap <= MAX_ACTION_GAP_MINUTES * 60).all(),
        "An action target exceeds the locked horizon.",
    )
    return {
        "rows": int(len(frame)),
        "players": int(frame["pid"].nunique()),
        "non_strict_targets": int((gap <= 0).sum()),
        "min_gap_seconds": float(gap.min()),
        "max_gap_seconds": float(gap.max()),
    }


def psychology_time_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    origin = pd.to_datetime(frame["time"], errors="coerce")
    target = pd.to_datetime(frame["next_survey_time_same_dimension"], errors="coerce")
    previous = pd.to_datetime(frame["previous_same_dim_time"], errors="coerce")
    gap = (target - origin).dt.total_seconds()
    require(origin.notna().all() and target.notna().all(), "Missing survey timestamps.")
    require((gap > 0).all(), "A psychological target is not strictly future.")
    require(
        (gap <= belief.PSYCHOLOGY_MAX_GAP_DAYS * 86400).all(),
        "A psychological target exceeds the exact 30-day horizon.",
    )
    has_previous = previous.notna()
    require(
        (previous[has_previous] < origin[has_previous]).all(),
        "A previous same-dimension report is not strictly historical.",
    )
    require(
        not frame.duplicated(["pid", "psychological_dimension", "time"]).any(),
        "Duplicate psychological origins remain.",
    )
    current = frame["psychological_score"].to_numpy(dtype=float)
    observed = frame["observed_psychological_score"].to_numpy(dtype=float)
    require(np.array_equal(current, observed), "Current score is not the origin self-report.")
    expected_delta = (
        frame["next_score_same_dimension"].to_numpy(dtype=float) - current
    )
    require(
        np.allclose(frame["score_delta"], expected_delta, rtol=0.0, atol=1e-12),
        "Psychological target delta is inconsistent.",
    )
    return {
        "rows": int(len(frame)),
        "players": int(frame["pid"].nunique()),
        "non_strict_targets": int((gap <= 0).sum()),
        "non_historical_previous": int((previous[has_previous] >= origin[has_previous]).sum()),
        "min_gap_seconds": float(gap.min()),
        "max_gap_seconds": float(gap.max()),
    }


def independent_target_check(frame: pd.DataFrame) -> dict[str, int]:
    keys = frame[
        [
            "pid",
            "psychological_dimension",
            "time",
            "psychological_score",
            "next_survey_time_same_dimension",
            "next_score_same_dimension",
        ]
    ].copy()
    selected_players = keys[["pid"]].drop_duplicates()
    con = duckdb.connect(str(DATABASE), read_only=True)
    try:
        con.register("audit_keys", keys)
        con.register("audit_players", selected_players)
        result = con.execute(
            """
            WITH raw_unique AS (
                SELECT
                    e.pid,
                    e.psychological_dimension,
                    e.time,
                    min(e.observed_psychological_score) AS score,
                    count(*) AS source_rows,
                    count(DISTINCT e.observed_psychological_score) AS distinct_scores
                FROM cyber_event_stream e
                INNER JOIN audit_players p USING (pid)
                WHERE e.observed_psychological_score IS NOT NULL
                GROUP BY e.pid, e.psychological_dimension, e.time
            ),
            strict_sequence AS (
                SELECT
                    *,
                    LEAD(time) OVER (
                        PARTITION BY pid, psychological_dimension ORDER BY time
                    ) AS strict_next_time,
                    LEAD(score) OVER (
                        PARTITION BY pid, psychological_dimension ORDER BY time
                    ) AS strict_next_score
                FROM raw_unique
            )
            SELECT
                count(*) AS checked_rows,
                count(*) FILTER (
                    WHERE s.pid IS NULL
                       OR k.psychological_score IS DISTINCT FROM s.score
                       OR k.next_survey_time_same_dimension IS DISTINCT FROM s.strict_next_time
                       OR k.next_score_same_dimension IS DISTINCT FROM s.strict_next_score
                ) AS target_mismatches,
                coalesce(sum(s.source_rows - 1), 0) AS duplicate_source_rows,
                count(*) FILTER (WHERE s.distinct_scores > 1) AS conflicting_origin_scores
            FROM audit_keys k
            LEFT JOIN strict_sequence s
              ON k.pid = s.pid
             AND k.psychological_dimension = s.psychological_dimension
             AND k.time = s.time
            """
        ).fetchone()
    finally:
        con.close()
    output = {
        "checked_rows": int(result[0]),
        "target_mismatches": int(result[1]),
        "duplicate_source_rows": int(result[2]),
        "conflicting_origin_scores": int(result[3]),
    }
    require(output["target_mismatches"] == 0, "Independent survey-target reconstruction failed.")
    require(output["conflicting_origin_scores"] == 0, "Conflicting survey origins detected.")
    return output


def split_row(name: str, frame: pd.DataFrame, indices: np.ndarray) -> dict[str, int | str]:
    subset = frame.iloc[indices]
    return {
        "protocol": name,
        "rows": int(len(indices)),
        "players": int(subset["pid"].nunique()),
        "player_sha256": player_hash(player_set(subset)),
    }


def predictions_audit(formal: pd.DataFrame) -> tuple[list[dict[str, int | str]], dict[str, int]]:
    require(PREDICTIONS.exists(), f"Missing formal predictions: {PREDICTIONS}")
    predictions = pd.read_parquet(PREDICTIONS)
    required = {
        "pid",
        "time",
        "psychological_dimension",
        "next_survey_time_same_dimension",
        "next_score_same_dimension",
        "score_delta",
        "fold",
    }
    require(required <= set(predictions), "Formal predictions omit auditable target fields.")
    require(len(predictions) == len(formal), "Prediction and formal-cohort row counts differ.")
    require(player_set(predictions) == player_set(formal), "Prediction player set differs.")
    require(
        predictions.groupby("pid")["fold"].nunique().max() == 1,
        "A formal player occurs in multiple OOF test folds.",
    )
    require(set(predictions["fold"].unique()) == {1, 2, 3, 4, 5}, "Unexpected folds.")
    time_summary = psychology_time_summary(predictions)
    prediction_columns = [column for column in predictions if column.startswith("predicted_")]
    numeric_predictions = predictions[prediction_columns].select_dtypes(include=[np.number])
    require(np.isfinite(numeric_predictions.to_numpy()).all(), "Non-finite formal prediction.")
    folds: list[dict[str, int | str]] = []
    all_players = player_set(predictions)
    for fold in sorted(predictions["fold"].unique()):
        test_players = player_set(predictions.loc[predictions["fold"].eq(fold)])
        train_players = all_players - test_players
        require(not train_players & test_players, f"Player leakage in formal fold {fold}.")
        folds.append(
            {
                "protocol": f"Belief formal fold {int(fold)} test",
                "rows": int(predictions["fold"].eq(fold).sum()),
                "players": int(len(test_players)),
                "player_sha256": player_hash(test_players),
            }
        )
    return folds, {key: int(value) if isinstance(value, (int, np.integer)) else value for key, value in time_summary.items()}


def main() -> None:
    print("[audit] loading strict behavior cohorts")
    behavior_development = belief.ablation.load_action_sample(
        DATABASE, 2000, 0, ACTION_PER_CLASS, MAX_ACTION_GAP_MINUTES
    )
    behavior_formal = belief.ablation.load_action_sample(
        DATABASE, 2000, 2000, ACTION_PER_CLASS, MAX_ACTION_GAP_MINUTES
    )
    print("[audit] loading strict psychology cohorts")
    psychology_development = belief.load_psychology_cohort(DATABASE, 2000, 4000)
    psychology_formal = belief.load_psychology_cohort(DATABASE, 3000, 6000)

    cohorts = {
        "Behavior development": (behavior_development, "1--2000"),
        "Behavior formal": (behavior_formal, "2001--4000"),
        "Psychology development": (psychology_development, "4001--6000"),
        "Psychology formal": (psychology_formal, "6001--9000"),
    }
    cohort_sets = {name: player_set(frame) for name, (frame, _) in cohorts.items()}
    intersections: list[tuple[str, str, int]] = []
    names = list(cohort_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = len(cohort_sets[left] & cohort_sets[right])
            intersections.append((left, right, overlap))
            require(overlap == 0, f"Cohort overlap: {left} and {right} share {overlap} players.")

    action_temporal = {
        "Behavior development": action_time_summary(behavior_development),
        "Behavior formal": action_time_summary(behavior_formal),
    }
    psychology_temporal = {
        "Psychology development": psychology_time_summary(psychology_development),
        "Psychology formal": psychology_time_summary(psychology_formal),
    }
    independent = independent_target_check(psychology_formal)

    split_rows: list[dict[str, int | str]] = []
    behavior_split = belief.ablation.make_split(behavior_formal, SPLIT_SEED)
    behavior_split_sets: list[set[str]] = []
    for split_name, indices in [
        ("Behavior formal train", behavior_split.train),
        ("Behavior formal validation", behavior_split.validation),
        ("Behavior formal test", behavior_split.test),
    ]:
        split_rows.append(split_row(split_name, behavior_formal, indices))
        behavior_split_sets.append(player_set(behavior_formal.iloc[indices]))
    require(
        not behavior_split_sets[0] & behavior_split_sets[1]
        and not behavior_split_sets[0] & behavior_split_sets[2]
        and not behavior_split_sets[1] & behavior_split_sets[2],
        "Behavior train/validation/test players overlap.",
    )

    prepared_behavior = belief.prepare_action_frame(behavior_development)
    goal_target, goal_valid, _ = belief.build_goal_proxy(prepared_behavior)
    del goal_target
    valid_rows = np.flatnonzero(goal_valid)
    encoder_train_relative, encoder_validation_relative = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=belief.SEED).split(
            prepared_behavior.iloc[valid_rows], groups=prepared_behavior.iloc[valid_rows]["pid"]
        )
    )
    encoder_train = valid_rows[encoder_train_relative]
    encoder_validation = valid_rows[encoder_validation_relative]
    split_rows.extend(
        [
            split_row("Goal encoder train", prepared_behavior, encoder_train),
            split_row("Goal encoder validation", prepared_behavior, encoder_validation),
        ]
    )
    require(
        not player_set(prepared_behavior.iloc[encoder_train])
        & player_set(prepared_behavior.iloc[encoder_validation]),
        "Goal encoder train/validation players overlap.",
    )

    psych_train, psych_validation = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=belief.SEED).split(
            psychology_development, groups=psychology_development["pid"]
        )
    )
    split_rows.extend(
        [
            split_row("Belief tuning train", psychology_development, psych_train),
            split_row("Belief tuning validation", psychology_development, psych_validation),
        ]
    )
    require(
        not player_set(psychology_development.iloc[psych_train])
        & player_set(psychology_development.iloc[psych_validation]),
        "Belief tuning train/validation players overlap.",
    )

    formal_fold_rows, prediction_temporal = predictions_audit(psychology_formal)
    split_rows.extend(formal_fold_rows)

    decision_features = set(
        belief.ablation.DECISION_NUMERIC + belief.ablation.DECISION_CATEGORICAL
    )
    belief_features = set(belief.STATE_NUMERIC + belief.STATE_CATEGORICAL)
    require(
        not decision_features & belief.ablation.FORBIDDEN_DECISION_FEATURES,
        "A future field entered the behavior-model input.",
    )
    require(
        not belief_features & belief.FORBIDDEN_BELIEF_FEATURES,
        "A future field entered the Belief-model input.",
    )

    lines = [
        "# Data Split and Temporal Leakage Audit",
        "",
        "**Status: PASS.** All enforced player and time-order assertions succeeded.",
        "",
        "## Mutually exclusive player protocol",
        "",
        "| Cohort | Eligible-player hash ranks | Rows | Actual players | Player-set SHA-256 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name, (frame, ranks) in cohorts.items():
        players = cohort_sets[name]
        lines.append(
            f"| {name} | {ranks} | {len(frame):,} | {len(players):,} | `{player_hash(players)}` |"
        )
    lines.extend(
        [
            "",
            "The labels behavior and psychology describe the experiment in which a player is used, "
            "not two source datasets: every psychology row is anchored in the same telemetry event "
            "stream. The hash-rank allocation above prevents any player from serving in more than one "
            "development/formal cohort.",
            "",
            "| Cohort pair | Shared players |",
            "| --- | ---: |",
        ]
    )
    for left, right, overlap in intersections:
        lines.append(f"| {left} / {right} | {overlap} |")

    lines.extend(
        [
            "",
            "## Player-isolated splits",
            "",
            "| Split | Rows | Players | Player-set SHA-256 |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for row in split_rows:
        lines.append(
            f"| {row['protocol']} | {row['rows']:,} | {row['players']:,} | "
            f"`{row['player_sha256']}` |"
        )
    lines.extend(
        [
            "",
            "The behavior experiment uses a fixed player-disjoint train/validation/test split. "
            "Belief hyperparameters use only psychology-development players. Formal Belief results "
            "are five-fold player-grouped OOF estimates: each player is tested in exactly one fold and "
            "is absent from that fold's training set.",
            "",
            "## Strict temporal checks",
            "",
            "| Cohort/artifact | Rows | Non-strict targets | Minimum gap (s) | Maximum gap (s) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in {**action_temporal, **psychology_temporal}.items():
        lines.append(
            f"| {name} | {row['rows']:,} | {row['non_strict_targets']} | "
            f"{row['min_gap_seconds']:.0f} | {row['max_gap_seconds']:.0f} |"
        )
    lines.append(
        f"| Formal prediction Parquet | {prediction_temporal['rows']:,} | "
        f"{prediction_temporal['non_strict_targets']} | "
        f"{prediction_temporal['min_gap_seconds']:.0f} | "
        f"{prediction_temporal['max_gap_seconds']:.0f} |"
    )
    lines.extend(
        [
            "",
            f"Independent raw-event reconstruction checked {independent['checked_rows']:,} formal "
            f"psychology targets and found {independent['target_mismatches']} mismatches. Each target "
            "is the next distinct-time report from the same player and psychological dimension. The "
            "current self-report is available at the prediction origin; the predicted target is the "
            "strictly later report. Previous-report features, when present, are strictly earlier.",
            "",
            "Behavior transitions now require `next_time > time`; equal-timestamp events are excluded "
            "because their within-second order is not identifiable. Psychology targets require "
            f"`next_survey_time > time` and an exact elapsed gap of at most "
            f"{belief.PSYCHOLOGY_MAX_GAP_DAYS} days.",
            "",
            "## Feature boundary",
            "",
            f"- Behavior observable inputs: {len(decision_features)} declared fields; intersection "
            f"with forbidden future fields: 0.",
            f"- Belief observable inputs: {len(belief_features)} declared fields; intersection with "
            f"forbidden target/future fields: 0.",
            "- All imputers, encoders, scalers, and model parameters are fitted on the corresponding "
            "training players only. Psychological dimensions use a prespecified six-value vocabulary, "
            "not categories learned from a test fold.",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[audit] PASS: {REPORT}")


if __name__ == "__main__":
    main()
