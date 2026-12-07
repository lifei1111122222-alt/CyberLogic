"""Build the canonical PowerWash DuckDB view from the public cleaned archive.

The public OSF release contains event-specific CSV tables.  The experiment
runners consume one normalized ``cyber_event_stream`` view, so this script is
the single documented bridge between the release and the locked protocol.
It does not alter the downloaded CSV files or create a second copy of them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW = ROOT / "data" / "raw" / "powerwash_source" / "data"
DEFAULT_DATABASE = ROOT / "data" / "interim" / "powerwash.duckdb"

EVENT_TABLES = [
    "demographics",
    "study_prompt_answered",
    "mood_reported",
    "player_logged_in",
    "game_saved",
    "study_reward_claimed",
    "study_reward_unlocked",
    "update_current_state",
    "subtask_completed",
    "task_completed",
    "job_started",
    "job_resumed",
    "job_exited",
    "job_completed",
    "item_purchased",
    "exited_game",
]
SURVEY_TABLES = {"study_prompt_answered", "mood_reported"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-directory", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    return parser.parse_args()


def sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_view(path: Path) -> str:
    # The cleaned archive is heterogeneous, so DuckDB's typed CSV reader is
    # used once per source table and the normalized view casts its contract.
    return (
        f"read_csv_auto('{sql_path(path)}', header=true, "
        "sample_size=100000, union_by_name=true)"
    )


def column_or_null(table: str, column: str, cast: str) -> str:
    # Source tables are intentionally heterogeneous; missing fields are NULL
    # rather than fabricated observations.
    available = {
        "demographics": {"pid"},
        "study_prompt_answered": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CurrentJobName", "CurrentGameMode", "LevelProgressionAmount",
            "CurrentSessionLength", "LastStudyPromptType", "response",
        },
        "mood_reported": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CurrentJobName", "CurrentGameMode", "LevelProgressionAmount",
            "CurrentSessionLength", "LastStudyPromptType", "response",
        },
        "player_logged_in": {"pid", "EventName", "Time", "Time_utc"},
        "game_saved": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CumulativeTimeSpentInLevel", "CurrentJobName", "CurrentGameMode",
            "CurrentPosition", "CurrentSessionLength", "LevelProgressionAmount",
        },
        "study_reward_claimed": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CurrentJobName", "CurrentGameMode", "CurrentSessionLength",
            "LastStudyPromptType", "LevelProgressionAmount",
        },
        "study_reward_unlocked": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CurrentJobName", "CurrentGameMode", "CurrentSessionLength",
            "LastStudyPromptType", "LevelProgressionAmount",
        },
        "update_current_state": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CurrentPosition", "CurrentSessionLength", "IsIdleInGame",
            "LevelProgressionAmount",
        },
        "subtask_completed": {
            "pid", "EventName", "Time", "Time_utc", "CurrentGameMode",
            "CurrentPosition", "LevelProgressionAmount",
        },
        "task_completed": {
            "pid", "EventName", "Time", "Time_utc", "CurrentGameMode",
            "CurrentPosition", "LevelProgressionAmount",
        },
        "job_started": {
            "pid", "EventName", "Time", "Time_utc", "CurrentJobName",
            "CurrentGameMode", "CurrentSessionLength",
        },
        "job_resumed": {
            "pid", "EventName", "Time", "Time_utc", "CurrentJobName",
            "CurrentGameMode", "CurrentSessionLength", "LevelProgressionAmount",
        },
        "job_exited": {
            "pid", "EventName", "Time", "Time_utc", "CurrentJobName",
            "CurrentGameMode", "CurrentSessionLength", "LevelProgressionAmount",
        },
        "job_completed": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CurrentGameMode", "CurrentSessionLength",
        },
        "item_purchased": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CurrentJobName",
        },
        "exited_game": {
            "pid", "EventName", "Time", "Time_utc", "CampaignProgressionAmount",
            "CurrentJobName", "CurrentGameMode", "CurrentSessionLength",
            "LevelProgressionAmount",
        },
    }
    if column not in available[table]:
        return f"NULL::{cast}"
    return f'TRY_CAST("{column}" AS {cast})'


def normalized_select(table: str) -> str:
    survey_score = (
        'TRY_CAST("response" AS DOUBLE)' if table in SURVEY_TABLES else "NULL::DOUBLE"
    )
    survey_dimension = (
        'TRY_CAST("LastStudyPromptType" AS VARCHAR)'
        if table in SURVEY_TABLES
        else "NULL::VARCHAR"
    )
    return f"""
        SELECT
            TRY_CAST("pid" AS VARCHAR) AS pid,
            '{table}'::VARCHAR AS source_table,
            {column_or_null(table, 'EventName', 'VARCHAR')} AS event_name,
            {column_or_null(table, 'Time', 'TIMESTAMP')} AS time,
            {column_or_null(table, 'Time_utc', 'TIMESTAMP')} AS time_utc,
            {column_or_null(table, 'CurrentSessionLength', 'DOUBLE')} AS playtime_min,
            {column_or_null(table, 'LevelProgressionAmount', 'DOUBLE')} AS task_progress,
            {column_or_null(table, 'CampaignProgressionAmount', 'DOUBLE')} AS campaign_progress,
            {column_or_null(table, 'CurrentJobName', 'VARCHAR')} AS current_job_name,
            {column_or_null(table, 'CurrentGameMode', 'VARCHAR')} AS current_game_mode,
            {column_or_null(table, 'CurrentPosition', 'VARCHAR')} AS current_position,
            {column_or_null(table, 'IsIdleInGame', 'VARCHAR')} AS is_idle_in_game_raw,
            {survey_score} AS observed_psychological_score,
            {survey_score} AS psychological_score,
            {survey_dimension} AS psychological_dimension
        FROM "{table}"
    """


def build_database(raw_directory: Path, database: Path) -> dict[str, object]:
    missing = [name for name in EVENT_TABLES if not (raw_directory / f"{name}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing PowerWash source tables: {', '.join(missing)}")

    database.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(database))
    try:
        connection.execute("PRAGMA threads=4")
        for table in EVENT_TABLES:
            connection.execute(
                f'CREATE OR REPLACE VIEW "{table}" AS '
                f"SELECT * FROM {source_view(raw_directory / (table + '.csv'))}"
            )
        union_sql = "\nUNION ALL\n".join(normalized_select(table) for table in EVENT_TABLES)
        connection.execute(f"CREATE OR REPLACE VIEW cyber_event_stream AS {union_sql}")
        summary = connection.execute(
            """
            SELECT
                COUNT(*)::BIGINT AS rows,
                COUNT(DISTINCT pid)::BIGINT AS players,
                COUNT(*) FILTER (WHERE psychological_score IS NOT NULL)::BIGINT AS psychological_rows,
                MIN(time) AS first_time,
                MAX(time) AS last_time
            FROM cyber_event_stream
            """
        ).fetchone()
    finally:
        connection.close()

    files = {
        name: {
            "bytes": (raw_directory / f"{name}.csv").stat().st_size,
            "sha256": sha256_file(raw_directory / f"{name}.csv"),
        }
        for name in EVENT_TABLES
    }
    return {
        "database": str(database.resolve()),
        "raw_directory": str(raw_directory.resolve()),
        "source_files": files,
        "cyber_event_stream": {
            "rows": int(summary[0]),
            "players": int(summary[1]),
            "psychological_rows": int(summary[2]),
            "first_time": str(summary[3]),
            "last_time": str(summary[4]),
        },
        "normalization": {
            "playtime_min": "CurrentSessionLength",
            "task_progress": "LevelProgressionAmount",
            "campaign_progress": "CampaignProgressionAmount",
            "psychological_score": "response on study_prompt_answered and mood_reported",
            "future_values": "not materialized in the source view; derived by experiment runners",
        },
    }


def main() -> None:
    args = parse_args()
    metadata = build_database(args.raw_directory, args.database)
    metadata_path = args.database.with_name("powerwash_database_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
