"""Run the canonical model-based Governance validation experiment.

The experiment is deliberately limited to model-internal counterfactual
rollouts. It does not estimate a real-world causal intervention effect.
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import duckdb
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from scipy.optimize import minimize_scalar
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_ibd_ablation as ibd
import run_architecture_study as architecture

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


OUTPUTS = {
    "summary": RESULTS / "governance_validation_results.csv",
    "sensitivity": RESULTS / "governance_validation_sensitivity.csv",
    "weight_profiles": RESULTS / "governance_validation_weight_profiles.csv",
    "weight_regions": RESULTS / "governance_validation_weight_regions.csv",
    "calibration": RESULTS / "governance_validation_calibration.csv",
    "rollouts": RESULTS / "governance_validation_rollouts.parquet",
    "report": RESULTS / "governance_validation_report.md",
    "source": RESULTS / "governance_validation_SOURCE.md",
    "png": RESULTS / "governance_validation.png",
    "svg": RESULTS / "governance_validation.svg",
    "pdf": RESULTS / "governance_validation.pdf",
}

LEGACY_OUTPUTS = [
    RESULTS / "governance_simulation.csv",
    RESULTS / "supplement_governance_ablation.csv",
    RESULTS / "table3_governance_intervention.csv",
    RESULTS / "figures" / "governance_policy_comparison.png",
    RESULTS / "figures" / "supplement_governance_ablation.png",
]

POLICIES = ["time_guard", "reward_tilt", "combined"]
POLICY_LABELS = {
    "baseline": "No intervention",
    "time_guard": "Time guard",
    "reward_tilt": "Reward tilt",
    "combined": "Combined",
}
COLORS = {
    "time_guard": "#0072B2",
    "reward_tilt": "#E69F00",
    "combined": "#009E73",
}
MODEL_SEED_BASE = 3035
MODEL_SEED_STEP = 1009
REWARD_ODDS_MULTIPLIERS = {
    "continue": 0.45,
    "pause": 2.20,
    "quit": 1.25,
    "switch_task": 1.15,
}
RISK_COMPONENT_COLUMNS = ["time_risk", "wellbeing_risk", "stagnation_risk"]
WEIGHT_GRID_STEP = 0.01


@dataclass(frozen=True)
class RiskDefinition:
    time_weight: float = 0.45
    wellbeing_weight: float = 0.35
    stagnation_weight: float = 0.20
    time_onset_min: float = 60.0
    time_span_min: float = 120.0
    psych_low: float = 0.0
    psych_high: float = 1000.0
    progress_reference: float = 0.08
    completion_threshold: float = 0.99

    def validate(self) -> None:
        weights = np.array(
            [self.time_weight, self.wellbeing_weight, self.stagnation_weight],
            dtype=float,
        )
        if np.any(weights < 0) or not math.isclose(float(weights.sum()), 1.0, abs_tol=1e-9):
            raise ValueError("Risk weights must be non-negative and sum to one.")
        if self.time_span_min <= 0:
            raise ValueError("The playtime normalization span must be positive.")
        if self.psych_high <= self.psych_low:
            raise ValueError("The psychological-score bounds must be ordered.")
        if self.progress_reference <= 0:
            raise ValueError("The progress normalization reference must be positive.")
        if not 0 < self.completion_threshold <= 1:
            raise ValueError("The task-completion threshold must lie in (0,1].")


@dataclass
class OutcomeRegressor:
    model: HistGradientBoostingRegressor | None
    constant: float
    lower: float
    upper: float

    def predict(self, design: np.ndarray) -> np.ndarray:
        if self.model is None:
            output = np.full(len(design), self.constant, dtype=float)
        else:
            output = self.model.predict(design)
        return np.clip(output, self.lower, self.upper)


@dataclass
class ProgressGainModel:
    occurrence: HistGradientBoostingClassifier
    magnitude: HistGradientBoostingRegressor | None
    constant_magnitude: float
    calibration_factor: float
    upper: float

    def predict(self, design: np.ndarray) -> np.ndarray:
        class_index = int(np.flatnonzero(self.occurrence.classes_ == 1)[0])
        probability = self.occurrence.predict_proba(design)[:, class_index]
        if self.magnitude is None:
            magnitude = np.full(len(design), self.constant_magnitude, dtype=float)
        else:
            magnitude = np.exp(self.magnitude.predict(design))
        expected = probability * magnitude * self.calibration_factor
        return np.clip(expected, 0.0, self.upper)


@dataclass
class TransitionModels:
    progress: ProgressGainModel
    psychological: OutcomeRegressor
    metrics: dict[str, dict[str, float]]


@dataclass
class StrengthenedEnsemble:
    models: list[architecture.TemporalIBDNetwork]
    candidate: architecture.Candidate
    data: dict[str, Any]

    def indexed_outputs(self, indices: np.ndarray) -> dict[str, np.ndarray]:
        outputs = [
            architecture.predict_outputs(model, indices, self.candidate, self.data)
            for model in self.models
        ]
        return {
            key: np.mean([output[key] for output in outputs], axis=0)
            for key in outputs[0]
        }

    def dynamic_outputs(
        self,
        sequence: np.ndarray,
        lengths: np.ndarray,
        current_matrix: np.ndarray,
    ) -> dict[str, np.ndarray]:
        tree_probability = self.data["tree_model"].predict_proba(current_matrix)
        tree_logits = architecture.probability_to_centered_logits(tree_probability)
        outputs = [
            architecture.predict_arrays(
                model,
                sequence,
                lengths,
                tree_logits,
                self.candidate,
                self.data["device"],
            )
            for model in self.models
        ]
        return {
            key: np.mean([output[key] for output in outputs], axis=0)
            for key in outputs[0]
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ibd.DATA)
    parser.add_argument("--sample-players", type=int, default=2000)
    parser.add_argument("--player-offset", type=int, default=2000)
    parser.add_argument("--action-per-class", type=int, default=8000)
    parser.add_argument("--max-gap-minutes", type=int, default=720)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--model-seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--evaluation-interval", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-sequence-length", type=int, default=16)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--monte-carlo-replicates", type=int, default=8)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the canonical governance figure from existing result tables.",
    )
    return parser.parse_args()


def clean_current_outputs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    for path in OUTPUTS.values():
        if path.exists():
            path.unlink()


def remove_legacy_outputs() -> None:
    for path in LEGACY_OUTPUTS:
        if path.exists():
            path.unlink()


def make_decision_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ibd.DECISION_NUMERIC,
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
                ibd.DECISION_CATEGORICAL,
            ),
        ]
    )


def stable_hash(values: Iterable[Any]) -> str:
    payload = "|".join("<NA>" if pd.isna(value) else str(value) for value in values)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_fingerprint(split: ibd.SplitIndices) -> str:
    return hashlib.sha256(
        split.train.tobytes() + split.validation.tobytes() + split.test.tobytes()
    ).hexdigest()


def load_natural_action_priors(
    database: Path,
    player_ids: Iterable[str],
    max_gap_minutes: int,
) -> dict[str, float]:
    """Estimate unsampled action prevalence using training players only."""

    players = pd.DataFrame({"pid": sorted({str(value) for value in player_ids})})
    if players.empty:
        raise RuntimeError("Natural action priors require at least one training player.")
    query = f"""
    WITH source_events AS (
        SELECT
            CAST(event.pid AS VARCHAR) AS pid,
            event.event_name,
            event.current_job_name,
            event.time,
            hash(
                event.pid,
                event.source_table,
                event.event_name,
                event.time,
                event.time_utc,
                event.playtime_min,
                event.task_progress,
                event.campaign_progress,
                event.current_job_name,
                event.current_game_mode,
                event.current_position,
                event.is_idle_in_game_raw,
                event.observed_psychological_score,
                event.psychological_score,
                event.psychological_dimension
            ) AS source_event_key
        FROM cyber_event_stream AS event
        INNER JOIN training_players AS player
            ON CAST(event.pid AS VARCHAR) = player.pid
    ),
    ordered AS (
        SELECT
            *,
            LEAD(event_name) OVER event_window AS next_event_name,
            LEAD(current_job_name) OVER event_window AS next_job_name,
            LEAD(time) OVER event_window AS next_time
        FROM source_events
        WINDOW event_window AS (
            PARTITION BY pid
            ORDER BY time, source_event_key
        )
    ),
    transitions AS (
        SELECT
            CASE
                WHEN next_event_name = 'exited_game' THEN 'quit'
                WHEN next_event_name = 'job_exited' THEN 'pause'
                WHEN next_event_name IN ('job_started', 'job_resumed')
                     AND COALESCE(next_job_name, '') <> COALESCE(current_job_name, '')
                    THEN 'switch_task'
                ELSE 'continue'
            END AS action
        FROM ordered
        WHERE next_time > time
          AND next_time <= time + INTERVAL '{int(max_gap_minutes)} minutes'
    )
    SELECT action, COUNT(*) AS n
    FROM transitions
    GROUP BY action
    ORDER BY action
    """
    connection = duckdb.connect(str(database), read_only=True)
    try:
        connection.register("training_players", players)
        counts = connection.execute(query).df().set_index("action")["n"]
    finally:
        connection.close()
    counts = counts.reindex(ibd.LABELS, fill_value=0).astype(float)
    if (counts <= 0).any():
        raise RuntimeError(f"Natural prior has an empty action: {counts.to_dict()}")
    prior = counts / counts.sum()
    return {label: float(prior[label]) for label in ibd.LABELS}


def fit_full_models(
    frame: pd.DataFrame,
    bundle: ibd.MultiTaskBundle,
    target: np.ndarray,
    split: ibd.SplitIndices,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[StrengthenedEnsemble, list[dict[str, float]], list[int]]:
    candidate = {
        item.candidate_id: item for item in architecture.refinement_candidates()
    }["A17"]
    data = architecture.build_data_from_components(
        frame,
        split,
        bundle,
        target,
        args.max_sequence_length,
        args.split_seed,
        device,
    )
    models: list[architecture.TemporalIBDNetwork] = []
    training_rows: list[dict[str, float]] = []
    seeds = [MODEL_SEED_BASE + MODEL_SEED_STEP * index for index in range(args.model_seeds)]
    for position, seed in enumerate(seeds, start=1):
        print(f"[model] Full IBD-OWM seed {position}/{len(seeds)}: {seed}")
        model, metrics = architecture.train_one(
            data,
            candidate,
            {"D", "B", "I", "OWM", "G"},
            seed,
            args.epochs,
            args.evaluation_interval,
            args.patience,
        )
        model.eval()
        models.append(model)
        training_rows.append({"seed": float(seed), **metrics})
    return StrengthenedEnsemble(models, candidate, data), training_rows, seeds


def fit_action_temperature(
    ensemble: StrengthenedEnsemble,
    bundle: ibd.MultiTaskBundle,
    split: ibd.SplitIndices,
    target: np.ndarray,
) -> dict[str, float]:
    probability = ensemble.indexed_outputs(split.validation)["decision"]
    truth = target[split.validation]

    def objective(temperature: float) -> float:
        log_probability = np.log(np.clip(probability, 1e-12, 1.0)) / temperature
        log_probability -= log_probability.max(axis=1, keepdims=True)
        calibrated = np.exp(log_probability)
        calibrated /= calibrated.sum(axis=1, keepdims=True)
        return float(log_loss(truth, calibrated, labels=np.arange(len(ibd.LABELS))))

    result = minimize_scalar(objective, bounds=(0.25, 5.0), method="bounded")
    if not result.success:
        raise RuntimeError(f"Temperature scaling failed: {result.message}")
    return {
        "temperature": float(result.x),
        "validation_log_loss_before": objective(1.0),
        "validation_log_loss_after": float(result.fun),
    }


def calibrate_action_probabilities(
    probabilities: np.ndarray,
    temperature: float,
    natural_priors: dict[str, float],
) -> np.ndarray:
    """Apply validation temperature scaling and case-control prior correction."""

    log_probability = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    effective_training_prior = 1.0 / len(ibd.LABELS)
    prior_ratio = np.array(
        [natural_priors[label] / effective_training_prior for label in ibd.LABELS],
        dtype=float,
    )
    log_probability += np.log(prior_ratio)[None, :]
    log_probability -= log_probability.max(axis=1, keepdims=True)
    calibrated = np.exp(log_probability)
    return normalize_probabilities(calibrated)


def safe_correlation(first: np.ndarray, second: np.ndarray, method: str) -> float:
    mask = np.isfinite(first) & np.isfinite(second)
    first = first[mask]
    second = second[mask]
    if len(first) < 3 or np.std(first) < 1e-12 or np.std(second) < 1e-12:
        return float("nan")
    if method == "pearson":
        return float(pearsonr(first, second).statistic)
    return float(spearmanr(first, second).statistic)


def build_calibration(
    frame: pd.DataFrame,
    bundle: ibd.MultiTaskBundle,
    split: ibd.SplitIndices,
    ensemble: StrengthenedEnsemble,
) -> tuple[pd.DataFrame, dict[str, float]]:
    test = split.test
    mask = bundle.governance_mask[test, 0]
    rows = test[mask]
    predicted_standardized = ensemble.indexed_outputs(rows)["governance"][:, 0]
    scaling = bundle.diagnostics["governance_target_scaling"]
    mean = float(scaling["mean"][0])
    scale = float(scaling["scale"][0])
    observed = bundle.governance_target[rows, 0] * scale + mean
    predicted = predicted_standardized * scale + mean
    predicted = np.clip(predicted, 0.0, 1.0)
    calibration = frame.iloc[rows][["pid", "time", "playtime_min", "task_progress"]].copy()
    calibration["observed_risk"] = observed
    calibration["predicted_risk"] = predicted
    ranks = calibration["predicted_risk"].rank(method="first")
    calibration["calibration_bin"] = pd.qcut(ranks, q=10, labels=False) + 1
    metrics = {
        "n_rows": float(len(calibration)),
        "n_players": float(calibration["pid"].nunique()),
        "rmse": float(math.sqrt(mean_squared_error(observed, predicted))),
        "mae": float(mean_absolute_error(observed, predicted)),
        "r2": float(r2_score(observed, predicted)),
        "pearson_r": safe_correlation(observed, predicted, "pearson"),
        "spearman_r": safe_correlation(observed, predicted, "spearman"),
    }
    return calibration.reset_index(drop=True), metrics


def action_one_hot(actions: np.ndarray) -> np.ndarray:
    mapping = {label: index for index, label in enumerate(ibd.LABELS)}
    output = np.zeros((len(actions), len(ibd.LABELS)), dtype=np.float32)
    for row, action in enumerate(actions):
        output[row, mapping[str(action)]] = 1.0
    return output


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(math.sqrt(mean_squared_error(target, prediction))),
        "mae": float(mean_absolute_error(target, prediction)),
        "r2": float(r2_score(target, prediction)),
        "zero_baseline_rmse": float(math.sqrt(mean_squared_error(target, np.zeros_like(target)))),
    }


def fit_outcome_regressor(
    design: np.ndarray,
    target: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
) -> tuple[OutcomeRegressor, dict[str, float]]:
    train_target = np.asarray(target[train], dtype=float)
    lower = float(np.quantile(train_target, 0.005))
    upper = float(np.quantile(train_target, 0.995))
    if math.isclose(lower, upper, abs_tol=1e-12):
        constant = float(np.median(train_target))
        regressor = OutcomeRegressor(None, constant, lower, upper)
    else:
        clipped = np.clip(train_target, lower, upper)
        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=140,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=0.1,
            early_stopping=True,
            random_state=seed,
        )
        model.fit(design[train], clipped)
        regressor = OutcomeRegressor(model, float(np.median(clipped)), lower, upper)
    prediction = regressor.predict(design[test])
    metrics = regression_metrics(np.asarray(target[test], dtype=float), prediction)
    metrics.update({"clip_lower": lower, "clip_upper": upper})
    return regressor, metrics


def fit_progress_gain_model(
    design: np.ndarray,
    target: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
) -> tuple[ProgressGainModel, dict[str, float]]:
    train_target = np.asarray(target[train], dtype=float)
    occurrence_target = (train_target > 0).astype(int)
    occurrence = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=140,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=0.1,
        early_stopping=True,
        random_state=seed,
    )
    occurrence.fit(design[train], occurrence_target)
    positive_rows = train[train_target > 0]
    positive_target = np.asarray(target[positive_rows], dtype=float)
    lower = float(np.quantile(positive_target, 0.005))
    upper = float(np.quantile(positive_target, 0.995))
    clipped_positive = np.clip(positive_target, lower, upper)
    constant_magnitude = float(np.median(clipped_positive))
    if len(positive_rows) < 200 or np.std(np.log(clipped_positive)) < 1e-10:
        magnitude_model = None
    else:
        magnitude_model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=140,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=0.1,
            early_stopping=True,
            random_state=seed + 1,
        )
        magnitude_model.fit(design[positive_rows], np.log(clipped_positive))
    uncalibrated = ProgressGainModel(
        occurrence=occurrence,
        magnitude=magnitude_model,
        constant_magnitude=constant_magnitude,
        calibration_factor=1.0,
        upper=upper,
    )
    raw_train_prediction = uncalibrated.predict(design[train])
    denominator = float(raw_train_prediction.mean())
    calibration_factor = (
        float(np.clip(train_target.mean() / denominator, 0.25, 4.0))
        if denominator > 1e-12
        else 1.0
    )
    model = ProgressGainModel(
        occurrence=occurrence,
        magnitude=magnitude_model,
        constant_magnitude=constant_magnitude,
        calibration_factor=calibration_factor,
        upper=upper,
    )
    prediction = model.predict(design[test])
    metrics = regression_metrics(np.asarray(target[test], dtype=float), prediction)
    metrics.update(
        {
            "train_positive_rate": float(occurrence_target.mean()),
            "test_positive_rate": float((np.asarray(target[test]) > 0).mean()),
            "positive_magnitude_lower": lower,
            "positive_magnitude_upper": upper,
            "calibration_factor": calibration_factor,
            "predicted_test_gain_mean": float(prediction.mean()),
        }
    )
    return model, metrics


def fit_transition_models(
    frame: pd.DataFrame,
    matrix: np.ndarray,
    split: ibd.SplitIndices,
    psych_low: float,
    psych_high: float,
    seed: int,
) -> TransitionModels:
    actions = frame["action"].to_numpy(dtype=object)
    design = np.column_stack([matrix, action_one_hot(actions)]).astype(np.float32)
    progress_target = np.maximum(
        pd.to_numeric(frame["progress_delta"], errors="coerce").fillna(0).to_numpy(float),
        0.0,
    )
    current_psych = pd.to_numeric(frame["psychological_score"], errors="coerce").to_numpy(float)
    next_psych = pd.to_numeric(frame["next_psychological_score"], errors="coerce").to_numpy(float)
    psych_span = psych_high - psych_low
    psychological_target = (next_psych - current_psych) / psych_span
    psychological_target[~np.isfinite(psychological_target)] = 0.0
    progress, progress_metrics = fit_progress_gain_model(
        design, progress_target, split.train, split.test, seed
    )
    psychological, psychological_metrics = fit_outcome_regressor(
        design, psychological_target, split.train, split.test, seed + 1
    )
    return TransitionModels(
        progress=progress,
        psychological=psychological,
        metrics={"progress_delta": progress_metrics, "psychological_delta": psychological_metrics},
    )


def training_progress_reference(
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    quantile: float = 0.95,
) -> float:
    current = pd.to_numeric(frame["task_progress"], errors="coerce").to_numpy(float)
    future = pd.to_numeric(
        frame["future_task_progress_horizon"], errors="coerce"
    ).to_numpy(float)
    gain = np.maximum(future - current, 0.0)
    train_gain = gain[split.train]
    positive = train_gain[np.isfinite(train_gain) & (train_gain > 0)]
    if len(positive) < 100:
        raise RuntimeError("Too few positive training progress gains for normalization.")
    return float(np.quantile(positive, quantile))


def observed_risk_components(
    frame: pd.DataFrame,
    rows: np.ndarray,
    definition: RiskDefinition,
) -> pd.DataFrame:
    """Construct observed four-step components without using test-fitted values."""

    selected = frame.iloc[np.asarray(rows, dtype=np.int64)]
    future_playtime = pd.to_numeric(
        selected["future_playtime_horizon"], errors="coerce"
    ).to_numpy(float)
    future_psychological = pd.to_numeric(
        selected["future_psychological_score_horizon"], errors="coerce"
    ).to_numpy(float)
    current_progress = pd.to_numeric(
        selected["task_progress"], errors="coerce"
    ).to_numpy(float)
    future_progress = pd.to_numeric(
        selected["future_task_progress_horizon"], errors="coerce"
    ).to_numpy(float)
    time_risk = np.clip(
        (future_playtime - definition.time_onset_min) / definition.time_span_min,
        0.0,
        1.0,
    )
    wellbeing_risk = np.clip(
        (definition.psych_high - future_psychological)
        / (definition.psych_high - definition.psych_low),
        0.0,
        1.0,
    )
    progress_gain = np.maximum(future_progress - current_progress, 0.0)
    stagnation_risk = 1.0 - np.clip(
        progress_gain / definition.progress_reference, 0.0, 1.0
    )
    stagnation_risk[current_progress >= definition.completion_threshold] = 0.0
    output = pd.DataFrame(
        {
            "pid": selected["pid"].astype(str).to_numpy(),
            "time_risk": time_risk,
            "wellbeing_risk": wellbeing_risk,
            "stagnation_risk": stagnation_risk,
        }
    )
    return output.dropna(subset=RISK_COMPONENT_COLUMNS).reset_index(drop=True)


def objective_component_weights(
    components: np.ndarray,
    method: str,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate non-negative objective weights from component information content."""

    matrix = np.asarray(components, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(RISK_COMPONENT_COLUMNS):
        raise ValueError("Risk-component matrix must have three columns.")
    if sample_weight is None:
        weight = np.ones(len(matrix), dtype=float)
    else:
        weight = np.asarray(sample_weight, dtype=float)
    valid = np.isfinite(matrix).all(axis=1) & np.isfinite(weight) & (weight > 0)
    matrix = matrix[valid]
    weight = weight[valid]
    if len(matrix) < 3 or weight.sum() <= 2:
        raise RuntimeError("Objective risk weighting requires at least three observations.")

    if method == "entropy":
        totals = (weight[:, None] * matrix).sum(axis=0)
        entropy = np.ones(matrix.shape[1], dtype=float)
        for column in range(matrix.shape[1]):
            if totals[column] <= 1e-12:
                continue
            probability = matrix[:, column] / totals[column]
            positive = probability > 0
            entropy[column] = -float(
                np.sum(
                    weight[positive]
                    * probability[positive]
                    * np.log(probability[positive])
                )
            ) / math.log(float(weight.sum()))
        information = np.maximum(1.0 - entropy, 0.0)
    elif method == "critic":
        total = float(weight.sum())
        mean = (weight[:, None] * matrix).sum(axis=0) / total
        centered = matrix - mean
        covariance = (centered * weight[:, None]).T @ centered / max(total - 1.0, 1.0)
        standard_deviation = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        denominator = np.outer(standard_deviation, standard_deviation)
        correlation = np.divide(
            covariance,
            denominator,
            out=np.zeros_like(covariance),
            where=denominator > 1e-12,
        )
        np.fill_diagonal(correlation, 1.0)
        information = standard_deviation * np.sum(1.0 - np.abs(correlation), axis=1)
    else:
        raise ValueError(f"Unknown objective weighting method: {method}")

    if not np.isfinite(information).all() or information.sum() <= 1e-12:
        return np.full(matrix.shape[1], 1.0 / matrix.shape[1], dtype=float)
    return information / information.sum()


def simplex_weights(step: float = WEIGHT_GRID_STEP) -> pd.DataFrame:
    units = int(round(1.0 / step))
    if units < 1 or not math.isclose(units * step, 1.0, abs_tol=1e-12):
        raise ValueError("The simplex step must divide one exactly.")
    rows = [
        (time / units, wellbeing / units, (units - time - wellbeing) / units)
        for time in range(units + 1)
        for wellbeing in range(units - time + 1)
    ]
    return pd.DataFrame(
        rows,
        columns=["time_weight", "wellbeing_weight", "stagnation_weight"],
    )


def paired_player_component_deltas(
    baseline: pd.DataFrame,
    intervention: pd.DataFrame,
) -> pd.DataFrame:
    base = baseline.groupby("pid")[RISK_COMPONENT_COLUMNS].mean().sort_index()
    changed = intervention.groupby("pid")[RISK_COMPONENT_COLUMNS].mean().sort_index()
    if not base.index.equals(changed.index):
        raise AssertionError("Risk-weight analysis lost held-out player pairing.")
    delta = changed - base
    if not np.isfinite(delta.to_numpy(float)).all():
        raise AssertionError("Risk-weight analysis contains a non-finite component delta.")
    return delta


def build_weight_profiles(
    rollouts: pd.DataFrame,
    training_components: pd.DataFrame,
    validation_components: pd.DataFrame,
    canonical: RiskDefinition,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    """Propagate train-player weight and test-player effect uncertainty."""

    main = rollouts[rollouts["experiment"].eq("strength_response")]
    baseline = main[main["policy"].eq("baseline")]
    combined = main[
        main["policy"].eq("combined") & np.isclose(main["strength"], 1.0)
    ]
    player_delta = paired_player_component_deltas(baseline, combined)
    delta_matrix = player_delta.to_numpy(float)
    point_component_delta = delta_matrix.mean(axis=0)

    train_matrix = training_components[RISK_COMPONENT_COLUMNS].to_numpy(float)
    validation_matrix = validation_components[RISK_COMPONENT_COLUMNS].to_numpy(float)
    entropy_weight = objective_component_weights(train_matrix, "entropy")
    critic_weight = objective_component_weights(train_matrix, "critic")
    validation_entropy = objective_component_weights(validation_matrix, "entropy")
    validation_critic = objective_component_weights(validation_matrix, "critic")

    rng = np.random.default_rng(seed)
    n_test_players = len(delta_matrix)
    test_counts = rng.multinomial(
        n_test_players,
        np.full(n_test_players, 1.0 / n_test_players),
        size=repetitions,
    )
    boot_component_delta = test_counts @ delta_matrix / n_test_players

    train_player_codes, train_players = pd.factorize(
        training_components["pid"], sort=True
    )
    n_train_players = len(train_players)
    entropy_boot = np.empty((repetitions, 3), dtype=float)
    critic_boot = np.empty((repetitions, 3), dtype=float)
    for repetition in range(repetitions):
        player_count = rng.multinomial(
            n_train_players,
            np.full(n_train_players, 1.0 / n_train_players),
        )
        row_weight = player_count[train_player_codes]
        entropy_boot[repetition] = objective_component_weights(
            train_matrix, "entropy", row_weight
        )
        critic_boot[repetition] = objective_component_weights(
            train_matrix, "critic", row_weight
        )

    fixed_profiles = {
        "canonical": (
            "Canonical author-prespecified",
            "author_prespecified",
            np.array(
                [
                    canonical.time_weight,
                    canonical.wellbeing_weight,
                    canonical.stagnation_weight,
                ]
            ),
        ),
        "equal": (
            "Equal weighting",
            "neutral_reference",
            np.full(3, 1.0 / 3.0),
        ),
        "time_priority": (
            "Illustrative time-priority",
            "illustrative_priority_scenario",
            np.array([0.60, 0.25, 0.15]),
        ),
        "wellbeing_priority": (
            "Illustrative wellbeing-priority",
            "illustrative_priority_scenario",
            np.array([0.25, 0.60, 0.15]),
        ),
        "progress_priority": (
            "Illustrative progress-priority",
            "illustrative_priority_scenario",
            np.array([0.20, 0.20, 0.60]),
        ),
    }
    data_profiles = {
        "entropy": (
            "Training-data entropy",
            "training_data_objective",
            entropy_weight,
            entropy_boot,
            validation_entropy,
        ),
        "critic": (
            "Training-data CRITIC",
            "training_data_objective",
            critic_weight,
            critic_boot,
            validation_critic,
        ),
    }
    rows: list[dict[str, Any]] = []

    def append_profile(
        profile: str,
        label: str,
        source: str,
        weight: np.ndarray,
        weight_boot: np.ndarray,
        validation_weight: np.ndarray | None,
    ) -> None:
        effect_boot = np.sum(weight_boot * boot_component_delta, axis=1)
        weight_low, weight_high = np.quantile(weight_boot, [0.025, 0.975], axis=0)
        effect_low, effect_high = np.quantile(effect_boot, [0.025, 0.975])
        validation_values = (
            validation_weight if validation_weight is not None else np.full(3, np.nan)
        )
        rows.append(
            {
                "profile": profile,
                "profile_label": label,
                "weight_source": source,
                "expert_derived": False,
                "time_weight": float(weight[0]),
                "wellbeing_weight": float(weight[1]),
                "stagnation_weight": float(weight[2]),
                "time_weight_ci_low": float(weight_low[0]),
                "time_weight_ci_high": float(weight_high[0]),
                "wellbeing_weight_ci_low": float(weight_low[1]),
                "wellbeing_weight_ci_high": float(weight_high[1]),
                "stagnation_weight_ci_low": float(weight_low[2]),
                "stagnation_weight_ci_high": float(weight_high[2]),
                "validation_time_weight": float(validation_values[0]),
                "validation_wellbeing_weight": float(validation_values[1]),
                "validation_stagnation_weight": float(validation_values[2]),
                "train_validation_l1_distance": float(
                    np.abs(weight - validation_values).sum()
                )
                if validation_weight is not None
                else np.nan,
                "time_risk_delta": float(point_component_delta[0]),
                "wellbeing_risk_delta": float(point_component_delta[1]),
                "stagnation_risk_delta": float(point_component_delta[2]),
                "risk_delta_vs_baseline": float(weight @ point_component_delta),
                "risk_delta_ci_low": float(effect_low),
                "risk_delta_ci_high": float(effect_high),
                "bootstrap_probability_lower_risk": float((effect_boot < 0).mean()),
                "bootstrap_probability_nonnegative": float((effect_boot >= 0).mean()),
                "n_weight_fit_rows": int(len(training_components))
                if source == "training_data_objective"
                else 0,
                "n_weight_fit_players": int(n_train_players)
                if source == "training_data_objective"
                else 0,
                "n_validation_replication_rows": int(len(validation_components))
                if source == "training_data_objective"
                else 0,
                "n_validation_replication_players": int(
                    validation_components["pid"].nunique()
                )
                if source == "training_data_objective"
                else 0,
                "n_test_effect_players": int(n_test_players),
                "bootstrap_repetitions": int(repetitions),
            }
        )

    for profile, (label, source, weight) in fixed_profiles.items():
        append_profile(
            profile,
            label,
            source,
            weight,
            np.broadcast_to(weight, (repetitions, 3)),
            None,
        )
    for profile, (
        label,
        source,
        weight,
        weight_boot,
        validation_weight,
    ) in data_profiles.items():
        append_profile(
            profile, label, source, weight, weight_boot, validation_weight
        )
    return pd.DataFrame(rows)


def build_weight_regions(
    rollouts: pd.DataFrame,
    canonical: RiskDefinition,
) -> pd.DataFrame:
    """Quantify the lower-risk region over the complete three-weight simplex."""

    main = rollouts[rollouts["experiment"].eq("strength_response")]
    baseline = main[main["policy"].eq("baseline")]
    grid = simplex_weights()
    grid_matrix = grid[["time_weight", "wellbeing_weight", "stagnation_weight"]].to_numpy(
        float
    )
    balanced = np.min(grid_matrix, axis=1) >= 0.10 - 1e-12
    canonical_weight = np.array(
        [canonical.time_weight, canonical.wellbeing_weight, canonical.stagnation_weight]
    )
    l1_distance = np.abs(grid_matrix - canonical_weight).sum(axis=1)
    rows: list[dict[str, Any]] = []
    for policy in POLICIES:
        for strength in [0.25, 0.50, 0.75, 1.00]:
            intervention = main[
                main["policy"].eq(policy) & np.isclose(main["strength"], strength)
            ]
            player_delta = paired_player_component_deltas(baseline, intervention)
            component_delta = player_delta.to_numpy(float).mean(axis=0)
            score_delta = grid_matrix @ component_delta
            lower = score_delta < -1e-12
            ratio = np.nan
            if (
                component_delta[0] < 0
                and component_delta[2] > 0
                and abs(component_delta[1]) <= 1e-12
            ):
                ratio = component_delta[2] / -component_delta[0]
            row: dict[str, Any] = {
                "policy": policy,
                "policy_label": POLICY_LABELS[policy],
                "strength": float(strength),
                "time_risk_delta": float(component_delta[0]),
                "wellbeing_risk_delta": float(component_delta[1]),
                "stagnation_risk_delta": float(component_delta[2]),
                "canonical_risk_delta": float(canonical_weight @ component_delta),
                "equal_weight_risk_delta": float(component_delta.mean()),
                "full_simplex_lower_risk_fraction": float(lower.mean()),
                "balanced_simplex_lower_risk_fraction": float(lower[balanced].mean()),
                "full_simplex_points": int(len(grid)),
                "balanced_simplex_points": int(balanced.sum()),
                "break_even_time_to_stagnation_ratio": float(ratio),
                "pareto_improving": bool(
                    np.all(component_delta <= 1e-12)
                    and np.any(component_delta < -1e-12)
                ),
            }
            for radius in [0.10, 0.20, 0.30]:
                local = l1_distance <= radius + 1e-12
                row[f"canonical_l1_{radius:.2f}_lower_risk_fraction"] = float(
                    lower[local].mean()
                )
                row[f"canonical_l1_{radius:.2f}_points"] = int(local.sum())
            rows.append(row)
    return pd.DataFrame(rows)


def replace_governance_target(
    bundle: ibd.MultiTaskBundle,
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    definition: RiskDefinition,
) -> None:
    """Use the same explicit score for auxiliary training and rollout evaluation."""

    definition.validate()
    future_playtime = pd.to_numeric(
        frame["future_playtime_horizon"], errors="coerce"
    ).to_numpy(float)
    current_progress = pd.to_numeric(frame["task_progress"], errors="coerce").to_numpy(float)
    future_progress = pd.to_numeric(
        frame["future_task_progress_horizon"], errors="coerce"
    ).to_numpy(float)
    future_psychological = pd.to_numeric(
        frame["future_psychological_score_horizon"], errors="coerce"
    ).to_numpy(float)
    time_risk = np.clip(
        (future_playtime - definition.time_onset_min) / definition.time_span_min,
        0.0,
        1.0,
    )
    wellbeing_risk = np.clip(
        (definition.psych_high - future_psychological)
        / (definition.psych_high - definition.psych_low),
        0.0,
        1.0,
    )
    progress_gain = np.maximum(future_progress - current_progress, 0.0)
    stagnation_risk = 1.0 - np.clip(
        progress_gain / definition.progress_reference, 0.0, 1.0
    )
    stagnation_risk[current_progress >= definition.completion_threshold] = 0.0
    raw = np.clip(
        definition.time_weight * time_risk
        + definition.wellbeing_weight * wellbeing_risk
        + definition.stagnation_weight * stagnation_risk,
        0.0,
        1.0,
    )[:, None]
    mask = (
        np.isfinite(future_playtime)
        & np.isfinite(current_progress)
        & np.isfinite(future_progress)
        & np.isfinite(future_psychological)
    )[:, None]
    target, scaling = ibd.standardize_auxiliary_target(raw, mask, split.train)
    bundle.governance_target = target
    bundle.governance_mask = mask
    bundle.diagnostics["governance_target_scaling"] = scaling
    bundle.diagnostics["governance_target_coverage"] = float(mask[:, 0].mean())
    bundle.diagnostics["governance_risk_definition"] = {
        "time_weight": definition.time_weight,
        "wellbeing_weight": definition.wellbeing_weight,
        "stagnation_weight": definition.stagnation_weight,
        "time_onset_min": definition.time_onset_min,
        "time_span_min": definition.time_span_min,
        "psych_low": definition.psych_low,
        "psych_high": definition.psych_high,
        "progress_reference": definition.progress_reference,
        "completion_threshold": definition.completion_threshold,
    }


def select_initial_states(frame: pd.DataFrame, split: ibd.SplitIndices) -> pd.DataFrame:
    test = frame.iloc[split.test].copy()
    test["source_row_index"] = test.index.astype(np.int64)
    test = test.dropna(subset=["playtime_min", "task_progress", "psychological_score"])
    test["selection_hash"] = [
        stable_hash(values)
        for values in test[["pid", "time", "event_name", "playtime_min"]].itertuples(index=False, name=None)
    ]
    seeds = (
        test.sort_values(["pid", "selection_hash"], kind="mergesort")
        .drop_duplicates(subset="pid", keep="first")
    )
    if seeds.empty:
        raise RuntimeError("No complete held-out player state is available for simulation.")
    return seeds.drop(columns="selection_hash").reset_index(drop=True)


def replicate_states(seeds: pd.DataFrame, replicates: int) -> pd.DataFrame:
    repeated = seeds.loc[seeds.index.repeat(replicates)].reset_index(drop=True)
    repeated["replicate"] = np.tile(np.arange(replicates, dtype=int), len(seeds))
    repeated["trajectory_id"] = [
        f"{pid}:{replicate}"
        for pid, replicate in zip(repeated["pid"], repeated["replicate"])
    ]
    return repeated


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    sums = probabilities.sum(axis=1, keepdims=True)
    invalid = sums[:, 0] <= 0
    if invalid.any():
        probabilities[invalid] = 1.0 / probabilities.shape[1]
        sums = probabilities.sum(axis=1, keepdims=True)
    return probabilities / sums


def apply_intervention(
    probabilities: np.ndarray,
    playtime: np.ndarray,
    policy: str,
    strength: float,
    soft_threshold: float,
    hard_threshold: float,
) -> np.ndarray:
    adjusted = probabilities.astype(float).copy()
    label_index = {label: index for index, label in enumerate(ibd.LABELS)}
    if policy in {"reward_tilt", "combined"} and strength > 0:
        selected = playtime >= soft_threshold
        if selected.any():
            multipliers = np.array(
                [REWARD_ODDS_MULTIPLIERS[label] ** strength for label in ibd.LABELS],
                dtype=float,
            )
            adjusted[selected] *= multipliers
            adjusted[selected] = normalize_probabilities(adjusted[selected])
    if policy in {"time_guard", "combined"} and strength > 0:
        selected = playtime >= hard_threshold
        if selected.any():
            pause = np.zeros(len(ibd.LABELS), dtype=float)
            pause[label_index["pause"]] = 1.0
            adjusted[selected] = (1.0 - strength) * adjusted[selected] + strength * pause
    return normalize_probabilities(adjusted)


def sample_actions(probabilities: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(probabilities, axis=1)
    cumulative[:, -1] = 1.0
    indices = np.sum(uniforms[:, None] > cumulative, axis=1)
    return np.asarray(ibd.LABELS, dtype=object)[indices]


def transition_design(matrix: np.ndarray, actions: np.ndarray) -> np.ndarray:
    return np.column_stack([matrix, action_one_hot(actions)]).astype(np.float32)


def update_state_features(
    state: pd.DataFrame,
    selected: np.ndarray,
    actions: np.ndarray,
    progress_delta: np.ndarray,
    psychological_delta: np.ndarray,
    psych_low: float,
    psych_high: float,
) -> np.ndarray:
    rows = np.flatnonzero(selected)
    previous_playtime = pd.to_numeric(state.loc[rows, "playtime_min"], errors="coerce").to_numpy(float)
    previous_progress = pd.to_numeric(state.loc[rows, "task_progress"], errors="coerce").to_numpy(float)
    previous_psych = pd.to_numeric(state.loc[rows, "psychological_score"], errors="coerce").to_numpy(float)
    durations = np.select(
        [actions == "continue", actions == "switch_task"],
        [5.0, 3.0],
        default=0.0,
    ).astype(float)
    next_playtime = previous_playtime + durations
    next_progress = np.clip(previous_progress + progress_delta, 0.0, 1.0)
    psych_span = psych_high - psych_low
    normalized_psych = np.clip((previous_psych - psych_low) / psych_span, 0.0, 1.0)
    next_psych = psych_low + np.clip(normalized_psych + psychological_delta, 0.0, 1.0) * psych_span

    state.loc[rows, "playtime_lag_1"] = previous_playtime
    state.loc[rows, "task_progress_lag_1"] = previous_progress
    state.loc[rows, "playtime_min"] = next_playtime
    state.loc[rows, "task_progress"] = next_progress
    state.loc[rows, "psychological_score"] = next_psych
    state.loc[rows, "time_slice_start_min"] = np.floor(next_playtime / 5.0) * 5.0

    state.loc[rows, "action_lag_3"] = state.loc[rows, "action_lag_2"].to_numpy()
    state.loc[rows, "action_lag_2"] = state.loc[rows, "action_lag_1"].to_numpy()
    state.loc[rows, "action_lag_1"] = actions
    state.loc[rows, "event_lag_2"] = state.loc[rows, "event_lag_1"].to_numpy()
    state.loc[rows, "event_lag_1"] = state.loc[rows, "event_name"].to_numpy()
    event_map = {
        "continue": "job_progress",
        "pause": "job_exited",
        "quit": "exited_game",
        "switch_task": "job_started",
    }
    state.loc[rows, "event_name"] = [event_map[action] for action in actions]
    state.loc[rows, "is_idle_in_game"] = np.isin(actions, ["pause", "quit"]).astype(float)
    times = pd.to_datetime(state.loc[rows, "time"], errors="coerce") + pd.Timedelta(minutes=5)
    state.loc[rows, "time"] = times.to_numpy()
    hour = times.dt.hour.to_numpy(float) + times.dt.minute.to_numpy(float) / 60.0
    state.loc[rows, "hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    state.loc[rows, "hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    return durations


def risk_components(frame: pd.DataFrame, definition: RiskDefinition) -> pd.DataFrame:
    definition.validate()
    playtime = pd.to_numeric(frame["final_playtime_min"], errors="coerce").to_numpy(float)
    psychological = pd.to_numeric(frame["final_psychological_score"], errors="coerce").to_numpy(float)
    initial_progress = pd.to_numeric(
        frame["initial_task_progress"], errors="coerce"
    ).to_numpy(float)
    progress_delta = pd.to_numeric(frame["task_progress_delta"], errors="coerce").to_numpy(float)
    time_risk = np.clip(
        (playtime - definition.time_onset_min) / definition.time_span_min,
        0.0,
        1.0,
    )
    wellbeing = np.clip(
        (definition.psych_high - psychological)
        / (definition.psych_high - definition.psych_low),
        0.0,
        1.0,
    )
    progress_gain = np.maximum(progress_delta, 0.0)
    stagnation = 1.0 - np.clip(
        progress_gain / definition.progress_reference, 0.0, 1.0
    )
    stagnation[initial_progress >= definition.completion_threshold] = 0.0
    risk = (
        definition.time_weight * time_risk
        + definition.wellbeing_weight * wellbeing
        + definition.stagnation_weight * stagnation
    )
    return pd.DataFrame(
        {
            "time_risk": time_risk,
            "wellbeing_risk": wellbeing,
            "stagnation_risk": stagnation,
            "risk_score": np.clip(risk, 0.0, 1.0),
        },
        index=frame.index,
    )


def simulate_scenario(
    initial: pd.DataFrame,
    preprocessor: ColumnTransformer,
    ensemble: StrengthenedEnsemble,
    transition: TransitionModels,
    uniforms: np.ndarray,
    action_temperature: float,
    natural_action_priors: dict[str, float],
    risk: RiskDefinition,
    policy: str,
    strength: float,
    soft_threshold: float,
    hard_threshold: float,
    experiment: str,
) -> pd.DataFrame:
    state = initial.copy().reset_index(drop=True)
    n_rows, steps = uniforms.shape
    source_rows = state["source_row_index"].to_numpy(dtype=np.int64)
    sequence_index = ensemble.data["sequence_index"]
    sequence = ensemble.data["bundle"].input_matrix[
        sequence_index.contexts[source_rows]
    ].astype(np.float32, copy=True)
    lengths = sequence_index.lengths[source_rows].astype(np.int64, copy=True)
    initial_matrix = preprocessor.transform(
        state[ibd.DECISION_NUMERIC + ibd.DECISION_CATEGORICAL]
    ).astype(np.float32)
    if not np.allclose(sequence[:, -1], initial_matrix, rtol=1e-6, atol=1e-6):
        raise AssertionError("Governance rollout history does not end at its initial state.")
    active = np.ones(n_rows, dtype=bool)
    initial_playtime = pd.to_numeric(state["playtime_min"], errors="coerce").to_numpy(
        dtype=float, copy=True
    )
    initial_progress = pd.to_numeric(state["task_progress"], errors="coerce").to_numpy(
        dtype=float, copy=True
    )
    initial_psychological = pd.to_numeric(
        state["psychological_score"], errors="coerce"
    ).to_numpy(dtype=float, copy=True)
    play_minutes = np.zeros(n_rows, dtype=float)
    steps_completed = np.zeros(n_rows, dtype=int)
    action_counts = {label: np.zeros(n_rows, dtype=int) for label in ibd.LABELS}

    for step in range(steps):
        selected = active.copy()
        if not selected.any():
            break
        rows = np.flatnonzero(selected)
        matrix = preprocessor.transform(
            state.loc[rows, ibd.DECISION_NUMERIC + ibd.DECISION_CATEGORICAL]
        ).astype(np.float32)
        probability = ensemble.dynamic_outputs(
            sequence[rows], lengths[rows], matrix
        )["decision"]
        probability = calibrate_action_probabilities(
            probability, action_temperature, natural_action_priors
        )
        playtime = pd.to_numeric(state.loc[rows, "playtime_min"], errors="coerce").to_numpy(float)
        probability = apply_intervention(
            probability,
            playtime,
            policy,
            strength,
            soft_threshold,
            hard_threshold,
        )
        actions = sample_actions(probability, uniforms[rows, step])
        design = transition_design(matrix, actions)
        progress_delta = transition.progress.predict(design)
        progress_delta[actions != "continue"] = 0.0
        psychological_delta = transition.psychological.predict(design)
        durations = update_state_features(
            state,
            selected,
            actions,
            progress_delta,
            psychological_delta,
            risk.psych_low,
            risk.psych_high,
        )
        updated_matrix = preprocessor.transform(
            state.loc[rows, ibd.DECISION_NUMERIC + ibd.DECISION_CATEGORICAL]
        ).astype(np.float32)
        sequence[rows, :-1] = sequence[rows, 1:]
        sequence[rows, -1] = updated_matrix
        lengths[rows] = np.minimum(lengths[rows] + 1, sequence.shape[1])
        play_minutes[rows] += durations
        steps_completed[rows] += 1
        for action in ibd.LABELS:
            action_counts[action][rows] += (actions == action).astype(int)
        quit_rows = rows[actions == "quit"]
        active[quit_rows] = False

    final_playtime = pd.to_numeric(state["playtime_min"], errors="coerce").to_numpy(float)
    final_progress = pd.to_numeric(state["task_progress"], errors="coerce").to_numpy(float)
    final_psychological = pd.to_numeric(state["psychological_score"], errors="coerce").to_numpy(float)
    if not np.allclose(
        final_playtime - initial_playtime, play_minutes, rtol=0.0, atol=1e-9
    ):
        raise AssertionError("The simulated playtime ledger is internally inconsistent.")
    if np.any(final_progress < initial_progress - 1e-9):
        raise AssertionError("The non-negative progress kernel produced a negative gain.")
    denominator = np.maximum(steps_completed, 1)
    output = pd.DataFrame(
        {
            "experiment": experiment,
            "policy": policy,
            "strength": float(strength),
            "soft_threshold_min": float(soft_threshold),
            "hard_threshold_min": float(hard_threshold),
            "pid": state["pid"].astype(str).to_numpy(),
            "replicate": state["replicate"].to_numpy(int),
            "trajectory_id": state["trajectory_id"].astype(str).to_numpy(),
            "initial_playtime_min": initial_playtime,
            "simulated_additional_play_minutes": play_minutes,
            "final_playtime_min": final_playtime,
            "initial_psychological_score": initial_psychological,
            "final_psychological_score": final_psychological,
            "psychological_score_delta": final_psychological - initial_psychological,
            "initial_task_progress": initial_progress,
            "final_task_progress": final_progress,
            "task_progress_delta": final_progress - initial_progress,
            "steps_completed": steps_completed,
            "continue_rate": action_counts["continue"] / denominator,
            "pause_rate": action_counts["pause"] / denominator,
            "quit_rate": action_counts["quit"] / denominator,
            "switch_task_rate": action_counts["switch_task"] / denominator,
            "quit_indicator": (action_counts["quit"] > 0).astype(int),
        }
    )
    components = risk_components(output, risk)
    return pd.concat([output, components], axis=1)


def bootstrap_mean_interval(values: np.ndarray, repetitions: int, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    if np.allclose(values, values[0]):
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions, dtype=float)
    chunk = 200
    for start in range(0, repetitions, chunk):
        size = min(chunk, repetitions - start)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        means[start : start + size] = values[indices].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]).astype(float))


def player_means(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "risk_score",
        "time_risk",
        "wellbeing_risk",
        "stagnation_risk",
        "simulated_additional_play_minutes",
        "psychological_score_delta",
        "task_progress_delta",
        "continue_rate",
        "pause_rate",
        "quit_indicator",
        "switch_task_rate",
    ]
    return frame.groupby("pid", as_index=False)[metrics].mean()


def summarize_strength(
    rollouts: pd.DataFrame,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    main = rollouts[rollouts["experiment"].eq("strength_response")]
    baseline = player_means(main[main["policy"].eq("baseline")]).set_index("pid")
    rows: list[dict[str, Any]] = []

    def summarize(group: pd.DataFrame, policy: str, strength: float, scenario: str) -> dict[str, Any]:
        players = player_means(group).set_index("pid").reindex(baseline.index)
        risk_difference = players["risk_score"] - baseline["risk_score"]
        play_difference = (
            players["simulated_additional_play_minutes"]
            - baseline["simulated_additional_play_minutes"]
        )
        risk_low, risk_high = bootstrap_mean_interval(
            risk_difference.to_numpy(float), repetitions, seed + len(rows) * 11
        )
        play_low, play_high = bootstrap_mean_interval(
            play_difference.to_numpy(float), repetitions, seed + len(rows) * 11 + 1
        )
        return {
            "scenario": scenario,
            "policy": policy,
            "policy_label": POLICY_LABELS[policy],
            "strength": strength,
            "n_players": int(len(players)),
            "monte_carlo_replicates": int(group["replicate"].nunique()),
            "risk_score_mean": float(players["risk_score"].mean()),
            "risk_delta_vs_baseline": float(risk_difference.mean()),
            "risk_delta_ci_low": risk_low,
            "risk_delta_ci_high": risk_high,
            "time_risk_mean": float(players["time_risk"].mean()),
            "wellbeing_risk_mean": float(players["wellbeing_risk"].mean()),
            "stagnation_risk_mean": float(players["stagnation_risk"].mean()),
            "additional_play_minutes_mean": float(
                players["simulated_additional_play_minutes"].mean()
            ),
            "play_minutes_delta_vs_baseline": float(play_difference.mean()),
            "play_minutes_delta_ci_low": play_low,
            "play_minutes_delta_ci_high": play_high,
            "psychological_score_delta_mean": float(
                players["psychological_score_delta"].mean()
            ),
            "task_progress_delta_mean": float(players["task_progress_delta"].mean()),
            "continue_rate_mean": float(players["continue_rate"].mean()),
            "pause_rate_mean": float(players["pause_rate"].mean()),
            "quit_probability_mean": float(players["quit_indicator"].mean()),
            "switch_task_rate_mean": float(players["switch_task_rate"].mean()),
        }

    baseline_group = main[main["policy"].eq("baseline")]
    rows.append(summarize(baseline_group, "baseline", 0.0, "baseline"))
    for policy in POLICIES:
        rows.append(summarize(baseline_group, policy, 0.0, "baseline_copy"))
        for strength in [0.25, 0.50, 0.75, 1.00]:
            group = main[
                main["policy"].eq(policy) & np.isclose(main["strength"], strength)
            ]
            rows.append(summarize(group, policy, strength, f"{policy}_{strength:.2f}"))
    return pd.DataFrame(rows)


def paired_risk_values(
    baseline: pd.DataFrame,
    intervention: pd.DataFrame,
    definition: RiskDefinition,
) -> tuple[np.ndarray, np.ndarray]:
    base_components = risk_components(baseline, definition)
    intervention_components = risk_components(intervention, definition)
    return (
        base_components["risk_score"].to_numpy(float),
        intervention_components["risk_score"].to_numpy(float),
    )


def build_sensitivity(
    rollouts: pd.DataFrame,
    canonical: RiskDefinition,
    training_psychology: pd.Series,
    training_current_progress: pd.Series,
    training_future_progress: pd.Series,
) -> pd.DataFrame:
    main = rollouts[rollouts["experiment"].eq("strength_response")]
    baseline = main[main["policy"].eq("baseline")].sort_values("trajectory_id")
    combined = main[
        main["policy"].eq("combined") & np.isclose(main["strength"], 1.0)
    ].sort_values("trajectory_id")
    if not np.array_equal(baseline["trajectory_id"].to_numpy(), combined["trajectory_id"].to_numpy()):
        raise AssertionError("Sensitivity comparison lost trajectory pairing.")
    rows: list[dict[str, Any]] = []

    base_components = risk_components(baseline, canonical)[RISK_COMPONENT_COLUMNS]
    intervention_components = risk_components(combined, canonical)[RISK_COMPONENT_COLUMNS]
    base_component_mean = base_components.mean().to_numpy(float)
    intervention_component_mean = intervention_components.mean().to_numpy(float)
    component_delta = intervention_component_mean - base_component_mean
    canonical_weight = np.array(
        [canonical.time_weight, canonical.wellbeing_weight, canonical.stagnation_weight]
    )
    for weight_row in simplex_weights().itertuples(index=False):
        weight = np.array(
            [weight_row.time_weight, weight_row.wellbeing_weight, weight_row.stagnation_weight]
        )
        risk_delta = float(weight @ component_delta)
        rows.append(
            {
                "sensitivity_type": "risk_weights",
                "time_weight": float(weight[0]),
                "wellbeing_weight": float(weight[1]),
                "stagnation_weight": float(weight[2]),
                "balanced_weight_region": bool(np.min(weight) >= 0.10 - 1e-12),
                "weight_grid_step": WEIGHT_GRID_STEP,
                "distance_l1_from_canonical": float(np.abs(weight - canonical_weight).sum()),
                "time_onset_min": canonical.time_onset_min,
                "time_span_min": canonical.time_span_min,
                "psych_quantile_low": 0.01,
                "psych_quantile_high": 0.99,
                "psych_low": canonical.psych_low,
                "psych_high": canonical.psych_high,
                "progress_reference": canonical.progress_reference,
                "completion_threshold": canonical.completion_threshold,
                "soft_threshold_min": 60.0,
                "hard_threshold_min": 90.0,
                "time_risk_delta": float(component_delta[0]),
                "wellbeing_risk_delta": float(component_delta[1]),
                "stagnation_risk_delta": float(component_delta[2]),
                "baseline_risk_mean": float(weight @ base_component_mean),
                "intervention_risk_mean": float(weight @ intervention_component_mean),
                "risk_delta_vs_baseline": risk_delta,
                "lower_risk": bool(risk_delta < -1e-12),
            }
        )

    psychological = pd.to_numeric(training_psychology, errors="coerce").dropna()
    current_progress = pd.to_numeric(
        training_current_progress, errors="coerce"
    ).to_numpy(float)
    future_progress = pd.to_numeric(
        training_future_progress, errors="coerce"
    ).to_numpy(float)
    training_gain = np.maximum(future_progress - current_progress, 0.0)
    positive_gain = training_gain[np.isfinite(training_gain) & (training_gain > 0)]
    progress_references = [float(np.quantile(positive_gain, q)) for q in [0.90, 0.95, 0.99]]
    for time_onset in [45.0, 60.0, 75.0]:
        for time_span in [90.0, 120.0, 150.0]:
            for low_q, high_q in [(0.005, 0.995), (0.01, 0.99), (0.05, 0.95)]:
                psych_low = float(psychological.quantile(low_q))
                psych_high = float(psychological.quantile(high_q))
                for progress_reference in progress_references:
                    for completion_threshold in [0.95, 0.99, 1.0]:
                        definition = RiskDefinition(
                            time_weight=canonical.time_weight,
                            wellbeing_weight=canonical.wellbeing_weight,
                            stagnation_weight=canonical.stagnation_weight,
                            time_onset_min=time_onset,
                            time_span_min=time_span,
                            psych_low=psych_low,
                            psych_high=psych_high,
                            progress_reference=progress_reference,
                            completion_threshold=completion_threshold,
                        )
                        base_risk, intervention_risk = paired_risk_values(
                            baseline, combined, definition
                        )
                        rows.append(
                            {
                                "sensitivity_type": "normalization",
                                "time_weight": definition.time_weight,
                                "wellbeing_weight": definition.wellbeing_weight,
                                "stagnation_weight": definition.stagnation_weight,
                                "balanced_weight_region": True,
                                "time_onset_min": time_onset,
                                "time_span_min": time_span,
                                "psych_quantile_low": low_q,
                                "psych_quantile_high": high_q,
                                "psych_low": psych_low,
                                "psych_high": psych_high,
                                "progress_reference": progress_reference,
                                "completion_threshold": completion_threshold,
                                "soft_threshold_min": 60.0,
                                "hard_threshold_min": 90.0,
                                "baseline_risk_mean": float(base_risk.mean()),
                                "intervention_risk_mean": float(intervention_risk.mean()),
                                "risk_delta_vs_baseline": float(
                                    (intervention_risk - base_risk).mean()
                                ),
                            }
                        )

    threshold = rollouts[rollouts["experiment"].eq("threshold_sensitivity")]
    for (soft, hard), group in threshold.groupby(
        ["soft_threshold_min", "hard_threshold_min"], sort=True
    ):
        group = group.sort_values("trajectory_id")
        if not np.array_equal(
            baseline["trajectory_id"].to_numpy(), group["trajectory_id"].to_numpy()
        ):
            raise AssertionError("Threshold sensitivity lost trajectory pairing.")
        rows.append(
            {
                "sensitivity_type": "policy_thresholds",
                "time_weight": canonical.time_weight,
                "wellbeing_weight": canonical.wellbeing_weight,
                "stagnation_weight": canonical.stagnation_weight,
                "balanced_weight_region": True,
                "time_onset_min": canonical.time_onset_min,
                "time_span_min": canonical.time_span_min,
                "psych_quantile_low": 0.01,
                "psych_quantile_high": 0.99,
                "psych_low": canonical.psych_low,
                "psych_high": canonical.psych_high,
                "progress_reference": canonical.progress_reference,
                "completion_threshold": canonical.completion_threshold,
                "soft_threshold_min": float(soft),
                "hard_threshold_min": float(hard),
                "baseline_risk_mean": float(baseline["risk_score"].mean()),
                "intervention_risk_mean": float(group["risk_score"].mean()),
                "risk_delta_vs_baseline": float(
                    group["risk_score"].to_numpy(float).mean()
                    - baseline["risk_score"].to_numpy(float).mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def save_parquet(frame: pd.DataFrame, path: Path) -> None:
    connection = duckdb.connect()
    try:
        connection.register("governance_rollouts", frame)
        safe_path = str(path).replace("'", "''")
        connection.execute(
            f"COPY governance_rollouts TO '{safe_path}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    finally:
        connection.close()


def calibration_bins(calibration: pd.DataFrame) -> pd.DataFrame:
    return (
        calibration.groupby("calibration_bin", as_index=False)
        .agg(
            observed_risk=("observed_risk", "mean"),
            predicted_risk=("predicted_risk", "mean"),
            observed_std=("observed_risk", "std"),
            n=("observed_risk", "size"),
        )
        .assign(
            observed_se=lambda frame: frame["observed_std"] / np.sqrt(frame["n"]),
        )
    )


def plot_figure(
    summary: pd.DataFrame,
    sensitivity: pd.DataFrame,
    calibration: pd.DataFrame,
    weight_profiles: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.4,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    bins = calibration_bins(calibration)
    low = min(float(bins["observed_risk"].min()), float(bins["predicted_risk"].min()))
    high = max(float(bins["observed_risk"].max()), float(bins["predicted_risk"].max()))
    margin = max((high - low) * 0.12, 0.02)
    limits = (max(0.0, low - margin), min(1.0, high + margin))
    ax_a.plot(limits, limits, color="#666666", linestyle="--", linewidth=0.9, label="Ideal")
    ax_a.errorbar(
        bins["predicted_risk"],
        bins["observed_risk"],
        yerr=1.96 * bins["observed_se"],
        color="#333333",
        marker="o",
        markersize=3.5,
        capsize=2,
        linewidth=1.0,
        label="Held-out deciles",
    )
    ax_a.set_xlim(limits)
    ax_a.set_ylim(limits)
    ax_a.set_xlabel("Predicted four-step risk")
    ax_a.set_ylabel("Observed four-step risk")
    ax_a.legend(frameon=False, loc="upper left")

    interventions = summary[
        summary["policy"].isin(POLICIES) & summary["scenario"].ne("baseline")
    ]
    for policy in POLICIES:
        group = interventions[interventions["policy"].eq(policy)].sort_values("strength")
        ax_b.plot(
            group["strength"],
            group["risk_delta_vs_baseline"],
            marker="o",
            markersize=3.5,
            color=COLORS[policy],
            label=POLICY_LABELS[policy],
        )
        ax_b.fill_between(
            group["strength"],
            group["risk_delta_ci_low"],
            group["risk_delta_ci_high"],
            color=COLORS[policy],
            alpha=0.13,
            linewidth=0,
        )
        ax_c.plot(
            group["strength"],
            group["play_minutes_delta_vs_baseline"],
            marker="o",
            markersize=3.5,
            color=COLORS[policy],
            label=POLICY_LABELS[policy],
        )
        ax_c.fill_between(
            group["strength"],
            group["play_minutes_delta_ci_low"],
            group["play_minutes_delta_ci_high"],
            color=COLORS[policy],
            alpha=0.13,
            linewidth=0,
        )
    ax_b.axhline(0, color="#777777", linewidth=0.8, linestyle="--")
    ax_b.set_xlabel("Intervention strength, lambda")
    ax_b.set_ylabel("Simulated risk difference")
    ax_b.legend(frameon=False, loc="best")
    ax_c.axhline(0, color="#777777", linewidth=0.8, linestyle="--")
    ax_c.set_xlabel("Intervention strength, lambda")
    ax_c.set_ylabel("Simulated playtime difference (min)")
    ax_c.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        handlelength=1.6,
        labelspacing=0.35,
    )

    weight_grid = sensitivity[sensitivity["sensitivity_type"].eq("risk_weights")]
    height = math.sqrt(3.0) / 2.0
    simplex_x = (
        weight_grid["wellbeing_weight"].to_numpy(float)
        + 0.5 * weight_grid["stagnation_weight"].to_numpy(float)
    )
    simplex_y = height * weight_grid["stagnation_weight"].to_numpy(float)
    simplex_delta = weight_grid["risk_delta_vs_baseline"].to_numpy(float)
    norm = TwoSlopeNorm(
        vmin=float(simplex_delta.min()),
        vcenter=0.0,
        vmax=float(simplex_delta.max()),
    )
    simplex_plot = ax_d.scatter(
        simplex_x,
        simplex_y,
        c=simplex_delta,
        cmap="RdBu_r",
        norm=norm,
        s=8,
        marker="h",
        linewidths=0,
        rasterized=True,
    )
    ax_d.tricontour(
        simplex_x,
        simplex_y,
        simplex_delta,
        levels=[0.0],
        colors="#222222",
        linewidths=1.0,
    )
    ax_d.plot([0, 1, 0.5, 0], [0, 0, height, 0], color="#333333", linewidth=0.8)
    marker_map = {
        "canonical": ("o", "Canonical"),
        "equal": ("s", "Equal"),
        "entropy": ("^", "Entropy"),
        "critic": ("D", "CRITIC"),
    }
    for profile, (marker, label) in marker_map.items():
        row = weight_profiles[weight_profiles["profile"].eq(profile)].iloc[0]
        x_value = float(row["wellbeing_weight"] + 0.5 * row["stagnation_weight"])
        y_value = float(height * row["stagnation_weight"])
        ax_d.scatter(
            x_value,
            y_value,
            s=26,
            marker=marker,
            facecolor="white",
            edgecolor="#111111",
            linewidth=0.8,
            label=label,
            zorder=5,
        )
    negative_fraction = float((simplex_delta < -1e-12).mean())
    ax_d.text(
        0.5,
        -0.11,
        f"{negative_fraction * 100:.1f}% of 0.01 simplex grid is below zero",
        ha="center",
        va="top",
        fontsize=7,
    )
    ax_d.text(-0.02, -0.035, "Time", ha="right", va="top")
    ax_d.text(1.02, -0.035, "Wellbeing", ha="left", va="top")
    ax_d.text(0.5, height + 0.025, "Stagnation", ha="center", va="bottom")
    ax_d.set_xlim(-0.08, 1.08)
    ax_d.set_ylim(-0.15, height + 0.08)
    ax_d.set_aspect("equal", adjustable="box")
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.legend(
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.02, 0.98),
        handletextpad=0.3,
        labelspacing=0.25,
    )
    colorbar = fig.colorbar(simplex_plot, ax=ax_d, fraction=0.045, pad=0.02)
    colorbar.set_label("Simulated risk difference", fontsize=7)
    colorbar.ax.tick_params(labelsize=6, width=0.6, length=2)

    for label, axis in zip("ABCD", axes.flat):
        axis.text(
            -0.17,
            1.07,
            label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(width=0.7, length=3)

    for key in ["png", "svg", "pdf"]:
        kwargs = {"dpi": 600} if key == "png" else {}
        fig.savefig(OUTPUTS[key], bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    selected = frame[columns].copy()
    for column in selected.columns:
        if pd.api.types.is_float_dtype(selected[column]):
            selected[column] = selected[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.4f}"
            )
    header = "| " + " | ".join(selected.columns) + " |"
    divider = "| " + " | ".join(["---"] * len(selected.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in selected.itertuples(index=False, name=None)
    ]
    return "\n".join([header, divider, *rows])


def monotonicity(summary: pd.DataFrame, metric: str) -> dict[str, float]:
    output: dict[str, float] = {}
    for policy in POLICIES:
        group = summary[
            summary["policy"].eq(policy) & summary["scenario"].ne("baseline")
        ].sort_values("strength")
        output[policy] = safe_correlation(
            group["strength"].to_numpy(float),
            group[metric].to_numpy(float),
            "spearman",
        )
    return output


def write_source(
    args: argparse.Namespace,
    calibration_metrics: dict[str, float],
    frame_hash: str,
    split_hash: str,
) -> None:
    OUTPUTS["source"].write_text(
        "\n".join(
            [
                "# Figure source: Governance validation",
                "",
                "## Intended conclusion",
                "",
                "The fitted model exhibits an auditable strength-response and an explicit time-versus-progress trade-off under policy perturbations. Composite conclusions are conditional on the normative risk weights. This is model-internal evidence only, not a real-world causal intervention estimate.",
                "",
                "## Source data",
                "",
                f"- `{OUTPUTS['summary'].name}`: intervention-strength summaries and player-clustered confidence intervals.",
                f"- `{OUTPUTS['sensitivity'].name}`: risk-weight, normalization, and policy-threshold scans.",
                f"- `{OUTPUTS['weight_profiles'].name}`: fixed and training-data-derived weight profiles with clustered bootstrap intervals.",
                f"- `{OUTPUTS['weight_regions'].name}`: policy-by-strength lower-risk regions over the dense weight simplex.",
                f"- `{OUTPUTS['calibration'].name}`: held-out observed and predicted four-step risk.",
                f"- `{OUTPUTS['rollouts'].name}`: paired player-level Monte Carlo rollouts.",
                "",
                "## Provenance",
                "",
                f"- Generator: `{Path(__file__).name}`.",
                f"- Data fingerprint: `{frame_hash}`.",
                f"- Split fingerprint: `{split_hash}`.",
                f"- Formal behavior player ranks: {args.player_offset + 1}-{args.player_offset + args.sample_players}.",
                f"- Held-out risk calibration rows: {int(calibration_metrics['n_rows'])}.",
                "- All fitted preprocessing, normalization bounds, action policy, and transition models use training players only.",
                "- The balanced action policy is temperature-scaled on validation players and corrected to the unsampled action prevalence estimated from training players only.",
                "- Counterfactual initial states use one deterministic complete state per held-out test player.",
                "",
                "## Visual and statistical conventions",
                "",
                "- Panel A shows decile calibration with normal-approximation 95% error bars for the observed decile mean.",
                "- Panels B-C show paired model-based differences from the no-intervention rollout; ribbons are player-clustered bootstrap 95% confidence intervals after averaging Monte Carlo replicates within player.",
                "- Panel D maps the combined-policy risk difference over the complete three-weight simplex at 0.01 increments; the black contour is the zero-effect boundary.",
                "- Blue, orange, and green consistently denote time guard, reward tilt, and combined intervention.",
                "",
                "## Review risks",
                "",
                "- Policy perturbations and state transitions are simulated; no randomized or deployed intervention was observed.",
                "- Risk weights encode a normative reporting choice. Entropy and CRITIC weights are training-data-derived robustness specifications, not expert judgments or ground truth.",
                "- No expert-derived weights are claimed because no formal expert elicitation was conducted.",
                "- The progress-risk normalization is estimated from positive four-step gains among training players and is varied in the normalization sensitivity grid.",
                "- Psychological-state transitions are observational predictions and may be nearly persistent over the short rollout horizon.",
            ]
        ),
        encoding="utf-8",
    )


def write_report(
    args: argparse.Namespace,
    risk: RiskDefinition,
    summary: pd.DataFrame,
    sensitivity: pd.DataFrame,
    weight_profiles: pd.DataFrame,
    weight_regions: pd.DataFrame,
    calibration_metrics: dict[str, float],
    transition_metrics: dict[str, dict[str, float]],
    training_rows: list[dict[str, float]],
    model_seeds: list[int],
    natural_action_priors: dict[str, float],
    temperature_metrics: dict[str, float],
    frame: pd.DataFrame,
    split: ibd.SplitIndices,
    frame_hash: str,
    split_hash: str,
    elapsed: float,
) -> None:
    candidate = {
        item.candidate_id: item for item in architecture.refinement_candidates()
    }["A17"]
    balanced = sensitivity[
        sensitivity["sensitivity_type"].eq("risk_weights")
        & sensitivity["balanced_weight_region"].astype(bool)
    ]
    all_weights = sensitivity[sensitivity["sensitivity_type"].eq("risk_weights")]
    normalization = sensitivity[sensitivity["sensitivity_type"].eq("normalization")]
    thresholds = sensitivity[sensitivity["sensitivity_type"].eq("policy_thresholds")]
    risk_monotonicity = monotonicity(summary, "risk_delta_vs_baseline")
    play_monotonicity = monotonicity(summary, "play_minutes_delta_vs_baseline")
    strength_table = summary[
        summary["policy"].isin(POLICIES)
        & summary["scenario"].ne("baseline")
        & summary["scenario"].ne("baseline_copy")
    ]
    columns = [
        "policy_label",
        "strength",
        "risk_score_mean",
        "risk_delta_vs_baseline",
        "risk_delta_ci_low",
        "risk_delta_ci_high",
        "additional_play_minutes_mean",
        "play_minutes_delta_vs_baseline",
        "play_minutes_delta_ci_low",
        "play_minutes_delta_ci_high",
    ]
    profile_columns = [
        "profile_label",
        "time_weight",
        "wellbeing_weight",
        "stagnation_weight",
        "risk_delta_vs_baseline",
        "risk_delta_ci_low",
        "risk_delta_ci_high",
        "bootstrap_probability_lower_risk",
    ]
    region_columns = [
        "policy_label",
        "strength",
        "time_risk_delta",
        "wellbeing_risk_delta",
        "stagnation_risk_delta",
        "canonical_risk_delta",
        "equal_weight_risk_delta",
        "full_simplex_lower_risk_fraction",
        "balanced_simplex_lower_risk_fraction",
        "pareto_improving",
    ]
    combined_region = weight_regions[
        weight_regions["policy"].eq("combined")
        & np.isclose(weight_regions["strength"], 1.0)
    ].iloc[0]
    entropy_profile = weight_profiles[
        weight_profiles["profile"].eq("entropy")
    ].iloc[0]
    critic_profile = weight_profiles[
        weight_profiles["profile"].eq("critic")
    ].iloc[0]
    time_delta = float(combined_region["time_risk_delta"])
    wellbeing_delta = float(combined_region["wellbeing_risk_delta"])
    stagnation_delta = float(combined_region["stagnation_risk_delta"])
    boundary_ratio = float(combined_region["break_even_time_to_stagnation_ratio"])
    boundary_transfer = (
        -float(combined_region["canonical_risk_delta"])
        / (stagnation_delta - time_delta)
        if time_delta < 0 < stagnation_delta
        else float("nan")
    )
    boundary_l1_distance = 2.0 * boundary_transfer
    text = [
        "# Governance validation report",
        "",
        "## Claim boundary",
        "",
        "**This experiment demonstrates model-internal counterfactual executability, calibration, strength-response, and parameter sensitivity. The sign of the composite effect is conditional on the risk weights, and the experiment does not identify the causal effect of a real intervention.**",
        "",
        "## Prespecified risk score",
        "",
        "For rollout j, the composite score is",
        "",
        f"`R_j = {risk.time_weight:.2f} T_j + {risk.wellbeing_weight:.2f} W_j + {risk.stagnation_weight:.2f} S_j`,",
        "",
        "where higher values always indicate higher modeled risk:",
        "",
        f"- Playtime risk: `T_j = clip((P_j - {risk.time_onset_min:.0f}) / {risk.time_span_min:.0f}, 0, 1)`. Risk begins at {risk.time_onset_min:.0f} minutes and saturates at {risk.time_onset_min + risk.time_span_min:.0f} minutes.",
        f"- Low-wellbeing risk: `W_j = clip(({risk.psych_high:.3f} - Z_j) / ({risk.psych_high:.3f} - {risk.psych_low:.3f}), 0, 1)`. The bounds are the training-player 1st and 99th percentiles, never test or intervention outcomes.",
        f"- Unresolved-progress risk: for an initially incomplete task, `S_j = 1 - clip(max(Delta progress, 0) / {risk.progress_reference:.6f}, 0, 1)`; `S_j=0` when initial progress is at least {risk.completion_threshold:.2f}. The denominator is the training-player 95th percentile of positive observed four-step progress gains.",
        "- The three components lie in `[0,1]`; non-negative weights sum exactly to one, so `R_j` also lies in `[0,1]`.",
        "- The canonical weights are an author-prespecified normative reporting choice. They were not elicited from domain experts and are not presented as empirically true utilities.",
        "- Exactly this definition is used for Governance auxiliary supervision, held-out calibration, rollout scoring, and sensitivity analysis. The obsolete simulation's `continue_rate` surrogate and all-or-none stagnation indicator are not used.",
        "",
        "## Intervention operator",
        "",
        f"The no-intervention action distribution is the {args.model_seeds}-seed Full IBD-OWM ensemble `pi(a|s)`. Strength `lambda` takes values `0, 0.25, 0.50, 0.75, 1.00`.",
        "",
        "- Time guard: at 90 minutes, `pi' = (1-lambda) pi + lambda e_pause`; lambda is interpretable as modeled adherence to a pause recommendation.",
        "- Reward tilt: at 60 minutes, action odds are multiplied by `(0.45, 2.20, 1.25, 1.15)^lambda` for `(continue, pause, quit, switch)` and renormalized.",
        "- Combined: reward tilt is applied from 60 minutes and the time guard from 90 minutes.",
        f"- Because the model is fitted on a class-balanced case-control sample, its probabilities are temperature-scaled on validation players (`T={temperature_metrics['temperature']:.4f}`, log loss {temperature_metrics['validation_log_loss_before']:.4f} to {temperature_metrics['validation_log_loss_after']:.4f}) and corrected to the unsampled training-player action prior `{json.dumps(natural_action_priors)}` before any intervention is applied.",
        f"- Continue and switch actions add 5 and 3 simulated play minutes; pause and quit add zero. The horizon is {args.steps} decision steps ({5 * args.steps} maximum additional minutes).",
        "- Comparable current-task progress is accumulated only on `continue` actions using a non-negative train-player transition model; other actions contribute zero current-task gain for that decision step.",
        f"- Common random numbers are reused for every policy and strength. Each test player contributes one initial state and {args.monte_carlo_replicates} Monte Carlo replicates; uncertainty is clustered by player.",
        "",
        "## Data separation",
        "",
        f"- Formal behavior cohort ranks: {args.player_offset + 1}-{args.player_offset + args.sample_players}; rows={len(frame)}, players={frame['pid'].nunique()}.",
        f"- Train/validation/test rows: {len(split.train)}/{len(split.validation)}/{len(split.test)}.",
        f"- Train/validation/test players: {frame.iloc[split.train]['pid'].nunique()}/{frame.iloc[split.validation]['pid'].nunique()}/{frame.iloc[split.test]['pid'].nunique()}.",
        "- Train, validation, and test player sets are pairwise disjoint. All target timestamps are strictly later than their origin timestamps.",
        f"- Data fingerprint: `{frame_hash}`; split fingerprint: `{split_hash}`.",
        f"- Full-model seeds: `{model_seeds}`; fixed A17 candidate: `{json.dumps(asdict(candidate), sort_keys=True)}`.",
        "",
        "## Held-out risk estimation",
        "",
        f"- Rows/players: {int(calibration_metrics['n_rows'])}/{int(calibration_metrics['n_players'])}.",
        f"- RMSE={calibration_metrics['rmse']:.4f}, MAE={calibration_metrics['mae']:.4f}, R2={calibration_metrics['r2']:.4f}, Pearson r={calibration_metrics['pearson_r']:.4f}, Spearman rho={calibration_metrics['spearman_r']:.4f}.",
        "- This evaluates prediction of the canonical observed four-step composite target. It does not validate alternative utilities or policy effects.",
        "",
        "## Strength response",
        "",
        markdown_table(strength_table, columns),
        "",
        "Spearman monotonicity across strength levels (negative means stronger intervention is associated with a lower simulated endpoint):",
        "",
        f"- Risk difference: `{json.dumps(risk_monotonicity)}`.",
        f"- Additional-playtime difference: `{json.dumps(play_monotonicity)}`.",
        "",
        "## Risk-weight validation",
        "",
        "For the full-strength Combined policy, the paired held-out-player component changes are",
        "",
        f"`Delta R = ({time_delta:.6f}) w_T + ({wellbeing_delta:.6f}) w_W + ({stagnation_delta:.6f}) w_S`.",
        "",
        f"Thus the simulation lowers playtime risk ({time_delta:.4f}), leaves modeled wellbeing risk unchanged ({wellbeing_delta:.4f}), and increases unresolved-progress risk ({stagnation_delta:.4f}). It is not a Pareto improvement. Because the wellbeing component is unchanged, the mean composite is lower exactly when `w_T / w_S > {boundary_ratio:.4f}` (apart from boundary cases).",
        f"- The canonical ratio is `{risk.time_weight / risk.stagnation_weight:.4f}`. Moving {boundary_transfer:.4f} weight mass from time to stagnation reaches the zero-effect boundary, an L1 distance of {boundary_l1_distance:.4f} from the canonical vector.",
        "- Entropy weighting uses training-player component dispersion: `p_ij=x_ij/sum_i x_ij`, `e_j=-sum_i p_ij log(p_ij)/log(n)`, and `w_j=(1-e_j)/sum_k(1-e_k)`.",
        "- CRITIC weighting uses training-only dispersion and redundancy: `c_j=sigma_j sum_k(1-|rho_jk|)` and `w_j=c_j/sum_k c_k`.",
        "- Validation-player weights are computed only as an independent stability audit; no test outcome fits a weight.",
        f"- Entropy train weights are ({entropy_profile['time_weight']:.4f}, {entropy_profile['wellbeing_weight']:.4f}, {entropy_profile['stagnation_weight']:.4f}); validation replication gives ({entropy_profile['validation_time_weight']:.4f}, {entropy_profile['validation_wellbeing_weight']:.4f}, {entropy_profile['validation_stagnation_weight']:.4f}), L1 distance {entropy_profile['train_validation_l1_distance']:.4f}.",
        f"- CRITIC train weights are ({critic_profile['time_weight']:.4f}, {critic_profile['wellbeing_weight']:.4f}, {critic_profile['stagnation_weight']:.4f}); validation replication gives ({critic_profile['validation_time_weight']:.4f}, {critic_profile['validation_wellbeing_weight']:.4f}, {critic_profile['validation_stagnation_weight']:.4f}), L1 distance {critic_profile['train_validation_l1_distance']:.4f}.",
        "- Weight and effect intervals jointly resample training players for data-derived weights and held-out test players for paired component effects. Fixed profiles resample test players only.",
        "- The three priority profiles are illustrative elicitation anchors, not observed expert opinions. A formal expert-derived analysis requires a documented expert panel and remains future work.",
        "",
        markdown_table(weight_profiles, profile_columns),
        "",
        "## Parameter sensitivity",
        "",
        f"- Dense weight simplex: {len(all_weights)} non-negative triples at {WEIGHT_GRID_STEP:.2f} increments; {len(balanced)} balanced triples require every component weight >=0.10.",
        f"- Balanced-weight Combined risk differences range from {balanced['risk_delta_vs_baseline'].min():.4f} to {balanced['risk_delta_vs_baseline'].max():.4f}; lower risk occurs in {(balanced['risk_delta_vs_baseline'] < -1e-12).mean() * 100:.1f}% of settings.",
        f"- Full-simplex Combined risk differences range from {all_weights['risk_delta_vs_baseline'].min():.4f} to {all_weights['risk_delta_vs_baseline'].max():.4f}; lower risk occurs in {(all_weights['risk_delta_vs_baseline'] < -1e-12).mean() * 100:.1f}% of settings.",
        f"- Around the canonical vector, lower risk occurs in {combined_region['canonical_l1_0.10_lower_risk_fraction'] * 100:.1f}% / {combined_region['canonical_l1_0.20_lower_risk_fraction'] * 100:.1f}% / {combined_region['canonical_l1_0.30_lower_risk_fraction'] * 100:.1f}% of grid points within L1 radii 0.10 / 0.20 / 0.30.",
        f"- Normalization grid: {len(normalization)} combinations spanning playtime onset 45/60/75, span 90/120/150, psychological quantiles 0.5-99.5%/1-99%/5-95%, progress references at the training positive-gain 90th/95th/99th percentiles, and completion thresholds 0.95/0.99/1.00. Risk differences range from {normalization['risk_delta_vs_baseline'].min():.4f} to {normalization['risk_delta_vs_baseline'].max():.4f}; lower risk occurs in {(normalization['risk_delta_vs_baseline'] < 0).mean() * 100:.1f}% of settings.",
        f"- Policy-threshold grid: {len(thresholds)} combinations of reward onset 45/60/75 minutes and time guard 75/90/105 minutes. Risk differences range from {thresholds['risk_delta_vs_baseline'].min():.4f} to {thresholds['risk_delta_vs_baseline'].max():.4f}; lower risk occurs in {(thresholds['risk_delta_vs_baseline'] < 0).mean() * 100:.1f}% of settings.",
        "",
        "Policy-by-strength weight-region audit:",
        "",
        markdown_table(weight_regions, region_columns),
        "",
        "## Transition-model diagnostics",
        "",
        f"- Non-negative progress-gain model: `{json.dumps(transition_metrics['progress_delta'])}`.",
        f"- Psychological-delta model: `{json.dumps(transition_metrics['psychological_delta'])}`.",
        "- These are observational transition predictions conditioned on current state and observed action. They are used only as a simulation kernel and are not interpreted causally.",
        "",
        "## Interpretation",
        "",
        "The valid conclusion is deliberately conditional. Under the fitted decision and transition models, the policy operators produce a monotonic simulated reduction in playtime, but this comes with less modeled task progress and no modeled short-horizon wellbeing change. The canonical and entropy profiles yield a lower composite score, whereas equal, CRITIC, and progress-priority profiles need not. Stable normalization and threshold results therefore do not remove the normative dependence on risk weights. The experiment establishes an auditable model-internal trade-off, not a weight-robust benefit and not the causal effect of deployment. Formal expert elicitation plus a randomized or prospective intervention study remain necessary.",
        "",
        "## Runtime",
        "",
        f"- Total runtime: {elapsed:.1f} seconds.",
        f"- Model training checkpoints: `{json.dumps(training_rows)}`.",
    ]
    OUTPUTS["report"].write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.plot_only:
        required = [
            OUTPUTS["summary"],
            OUTPUTS["sensitivity"],
            OUTPUTS["calibration"],
            OUTPUTS["weight_profiles"],
        ]
        missing = [path for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Canonical governance tables are missing: {missing}")
        plot_figure(
            pd.read_csv(OUTPUTS["summary"]),
            pd.read_csv(OUTPUTS["sensitivity"]),
            pd.read_csv(OUTPUTS["calibration"]),
            pd.read_csv(OUTPUTS["weight_profiles"]),
        )
        print(f"[plot-only] {OUTPUTS['pdf']}")
        return
    if args.model_seeds < 1 or args.monte_carlo_replicates < 1:
        raise ValueError("At least one model seed and Monte Carlo replicate are required.")
    started = time.perf_counter()
    clean_current_outputs()
    device = ibd.select_device(args.device)
    print(f"[device] {device}")
    print("[data] loading the strict formal behavior cohort")
    frame = ibd.load_action_sample(
        args.database,
        args.sample_players,
        args.player_offset,
        args.action_per_class,
        args.max_gap_minutes,
    )
    split = ibd.make_split(frame, args.split_seed)
    frame_hash = ibd.frame_fingerprint(frame)
    split_hash = split_fingerprint(split)
    bundle = ibd.build_multitask_bundle(frame, split)
    target = ibd.labels_to_indices(frame["action"])

    preprocessor = make_decision_preprocessor()
    preprocessor.fit(
        frame.iloc[split.train][ibd.DECISION_NUMERIC + ibd.DECISION_CATEGORICAL]
    )
    matrix = preprocessor.transform(
        frame[ibd.DECISION_NUMERIC + ibd.DECISION_CATEGORICAL]
    ).astype(np.float32)
    if matrix.shape != bundle.input_matrix.shape or not np.allclose(
        matrix, bundle.input_matrix, rtol=1e-6, atol=1e-6
    ):
        raise AssertionError("Simulation preprocessing differs from the clean IBD representation.")

    psychology = pd.to_numeric(frame.iloc[split.train]["psychological_score"], errors="coerce")
    psych_low = float(psychology.quantile(0.01))
    psych_high = float(psychology.quantile(0.99))
    progress_reference = training_progress_reference(frame, split, 0.95)
    canonical_risk = RiskDefinition(
        psych_low=psych_low,
        psych_high=psych_high,
        progress_reference=progress_reference,
    )
    canonical_risk.validate()
    training_components = observed_risk_components(
        frame, split.train, canonical_risk
    )
    validation_components = observed_risk_components(
        frame, split.validation, canonical_risk
    )
    if set(training_components["pid"]) & set(validation_components["pid"]):
        raise AssertionError("Training and validation weight cohorts overlap.")
    replace_governance_target(bundle, frame, split, canonical_risk)

    ensemble, training_rows, model_seeds = fit_full_models(
        frame, bundle, target, split, args, device
    )
    print("[policy] estimating natural train-player action priors")
    natural_action_priors = load_natural_action_priors(
        args.database,
        frame.iloc[split.train]["pid"].unique(),
        args.max_gap_minutes,
    )
    temperature_metrics = fit_action_temperature(
        ensemble, bundle, split, target
    )
    print(
        f"[policy] natural priors={natural_action_priors} "
        f"temperature={temperature_metrics['temperature']:.3f}"
    )
    print("[calibration] evaluating held-out Governance risk prediction")
    calibration, calibration_metrics = build_calibration(
        frame, bundle, split, ensemble
    )
    print("[transition] fitting train-player-only observational dynamics")
    transition = fit_transition_models(
        frame, matrix, split, psych_low, psych_high, args.split_seed
    )

    seeds = select_initial_states(frame, split)
    initial = replicate_states(seeds, args.monte_carlo_replicates)
    rng = np.random.default_rng(args.split_seed + 7001)
    uniforms = rng.random((len(initial), args.steps))
    rollouts: list[pd.DataFrame] = []

    print(
        f"[simulation] players={seeds['pid'].nunique()} "
        f"replicates={args.monte_carlo_replicates} steps={args.steps}"
    )
    rollouts.append(
        simulate_scenario(
            initial,
            preprocessor,
            ensemble,
            transition,
            uniforms,
            temperature_metrics["temperature"],
            natural_action_priors,
            canonical_risk,
            "baseline",
            0.0,
            60.0,
            90.0,
            "strength_response",
        )
    )
    for policy in POLICIES:
        for strength in [0.25, 0.50, 0.75, 1.00]:
            print(f"[strength] {policy} lambda={strength:.2f}")
            rollouts.append(
                simulate_scenario(
                    initial,
                    preprocessor,
                    ensemble,
                    transition,
                    uniforms,
                    temperature_metrics["temperature"],
                    natural_action_priors,
                    canonical_risk,
                    policy,
                    strength,
                    60.0,
                    90.0,
                    "strength_response",
                )
            )

    for soft_threshold in [45.0, 60.0, 75.0]:
        for hard_threshold in [75.0, 90.0, 105.0]:
            print(
                f"[threshold] combined soft={soft_threshold:.0f} "
                f"hard={hard_threshold:.0f}"
            )
            rollouts.append(
                simulate_scenario(
                    initial,
                    preprocessor,
                    ensemble,
                    transition,
                    uniforms,
                    temperature_metrics["temperature"],
                    natural_action_priors,
                    canonical_risk,
                    "combined",
                    1.0,
                    soft_threshold,
                    hard_threshold,
                    "threshold_sensitivity",
                )
            )

    rollout_frame = pd.concat(rollouts, ignore_index=True)
    summary = summarize_strength(
        rollout_frame, args.bootstrap_repetitions, args.split_seed + 8001
    )
    sensitivity = build_sensitivity(
        rollout_frame,
        canonical_risk,
        psychology,
        frame.iloc[split.train]["task_progress"],
        frame.iloc[split.train]["future_task_progress_horizon"],
    )
    print("[weights] fitting train-only objective weights and clustered uncertainty")
    weight_profiles = build_weight_profiles(
        rollout_frame,
        training_components,
        validation_components,
        canonical_risk,
        args.bootstrap_repetitions,
        args.split_seed + 9001,
    )
    weight_regions = build_weight_regions(rollout_frame, canonical_risk)

    summary.to_csv(OUTPUTS["summary"], index=False, lineterminator="\n")
    sensitivity.to_csv(OUTPUTS["sensitivity"], index=False, lineterminator="\n")
    weight_profiles.to_csv(
        OUTPUTS["weight_profiles"], index=False, lineterminator="\n"
    )
    weight_regions.to_csv(
        OUTPUTS["weight_regions"], index=False, lineterminator="\n"
    )
    calibration.to_csv(OUTPUTS["calibration"], index=False, lineterminator="\n")
    save_parquet(rollout_frame, OUTPUTS["rollouts"])
    plot_figure(summary, sensitivity, calibration, weight_profiles)
    elapsed = time.perf_counter() - started
    write_report(
        args,
        canonical_risk,
        summary,
        sensitivity,
        weight_profiles,
        weight_regions,
        calibration_metrics,
        transition.metrics,
        training_rows,
        model_seeds,
        natural_action_priors,
        temperature_metrics,
        frame,
        split,
        frame_hash,
        split_hash,
        elapsed,
    )
    write_source(args, calibration_metrics, frame_hash, split_hash)
    remove_legacy_outputs()
    print(f"[done] Governance validation completed in {elapsed:.1f}s")
    for path in OUTPUTS.values():
        print(f"  - {path}")


if __name__ == "__main__":
    main()
