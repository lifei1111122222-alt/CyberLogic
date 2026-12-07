"""Evaluate the seven OWM acceptance coordinates on the locked public cohort."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import run_architecture_study as architecture
import run_functional_diagnostics as diagnostics
import run_ibd_ablation as ibd
import run_unified_protocol as unified
from run_revision_audit import sha256


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COORDINATES = ("progress_change", "reported_state_change", "log_time_gap",
               *(f"profile_{action}" for action in ibd.LABELS))
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 314159
ALPHA = 0.05
RATIO_LIMIT = 1.05
RMSE_LIMIT = 1.0


def cluster_sums(values: np.ndarray, players: np.ndarray, size: int) -> np.ndarray:
    sums = np.zeros((size, values.shape[1]), dtype=np.float64)
    np.add.at(sums, players, values)
    return sums


def endpoints(sums: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Pool squared errors on the same origins and seeds before taking roots."""
    joint, independent, mean_reference = sums.swapaxes(-2, 0)
    count = np.broadcast_to(count, sums.shape[:-2] + (len(COORDINATES),))
    if np.any(count <= 0) or np.any(independent <= 0):
        raise ValueError("Empty support or a zero independent-model denominator.")
    pooled_joint = np.sqrt(joint.sum(axis=-1) / count.sum(axis=-1))
    pooled_ratio = np.sqrt(joint.sum(axis=-1) / independent.sum(axis=-1))
    coordinate_ratio = np.sqrt(joint / independent)
    improvement = np.sqrt(mean_reference / count) - np.sqrt(joint / count)
    return np.concatenate(
        (pooled_joint[..., None], pooled_ratio[..., None], coordinate_ratio,
         improvement), axis=-1,
    )


def acceptance_intervals(
    error_sums: np.ndarray, counts: np.ndarray, draws: int, seed: int,
) -> tuple[pd.DataFrame, str]:
    n_seeds, n_players, _, width = error_sums.shape
    labels = ["pooled_joint_rmse", "pooled_joint_to_independent_ratio"]
    labels.extend(f"{name}_joint_to_independent_ratio" for name in COORDINATES)
    labels.extend(f"{name}_mean_reference_improvement" for name in COORDINATES)
    direction = ["upper"] * (width + 2) + ["lower"] * width
    limits = [RMSE_LIMIT] + [RATIO_LIMIT] * (1 + width) + [0.0] * width
    point = endpoints(error_sums.sum(axis=(0, 1)), n_seeds * counts.sum(axis=0))
    rng = np.random.default_rng(seed)
    bootstrap = []
    for offset in range(0, draws, 500):
        size = min(500, draws - offset)
        seed_weights = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size)
        player_weights = rng.multinomial(n_players, np.full(n_players, 1 / n_players), size)
        weighted = np.einsum("bs,spmc,bp->bmc", seed_weights, error_sums,
                             player_weights, optimize=True)
        bootstrap.append(endpoints(weighted, n_seeds * (player_weights @ counts)))
    samples = np.concatenate(bootstrap)
    tail = ALPHA / len(labels)
    rows = []
    for i, label in enumerate(labels):
        is_upper = direction[i] == "upper"
        bound = float(np.quantile(samples[:, i], 1 - tail if is_upper else tail))
        cleared = bound <= limits[i] if is_upper else bound > limits[i]
        rows.append({"endpoint": label, "estimate": float(point[i]), "bound_type": direction[i],
                     "simultaneous_bound": bound, "threshold": limits[i],
                     "cleared": bool(cleared)})
    output = pd.DataFrame(rows)
    return output, "passed" if output["cleared"].all() else "not_established"


def observed_report_audit(device: str) -> None:
    """Audit a separately defined, observed next-report endpoint without filling missing labels."""
    settings = diagnostics.powerwash_args(argparse.Namespace(device=device, epochs=80,
                                                             evaluation_interval=4, patience=5))
    data = architecture.load_data(settings)
    frame, split, bundle = data["frame"], data["split"], data["bundle"]
    fingerprint = unified.protocol_fingerprints(frame, split, bundle)
    unified.validate_fingerprints(fingerprint, smoke=False)
    player_ids = frame[["pid"]].drop_duplicates()
    with duckdb.connect(str(settings.database), read_only=True) as connection:
        connection.register("locked_players", player_ids)
        reports = connection.execute("""
            WITH unique_times AS (
                SELECT pid, source_table, psychological_dimension, time,
                       min(observed_psychological_score) AS score
                FROM cyber_event_stream JOIN locked_players USING (pid)
                WHERE source_table IN ('study_prompt_answered', 'mood_reported')
                  AND psychological_dimension IS NOT NULL AND time IS NOT NULL
                  AND isfinite(observed_psychological_score)
                GROUP BY ALL
                HAVING min(observed_psychological_score) = max(observed_psychological_score)
            )
            SELECT *, lag(score) OVER history AS previous_score,
                   lag(time) OVER history AS previous_time,
                   lead(score) OVER history AS next_score,
                   lead(time) OVER history AS next_report_time
            FROM unique_times
            WINDOW history AS (PARTITION BY pid, source_table, psychological_dimension ORDER BY time)
        """).df()
    keys = ["pid", "source_table", "psychological_dimension", "time"]
    origins = frame.loc[frame["psychological_score"].notna(), keys + ["psychological_score"]].copy()
    origins["row"] = origins.index
    matched = origins.merge(reports, on=keys, how="inner", validate="many_to_one")
    gap = matched["next_report_time"] - matched["time"]
    selected = matched.loc[(gap > pd.Timedelta(0)) & (gap <= pd.Timedelta(days=30))
                           & matched["psychological_score"].eq(matched["score"])].copy()
    selected = selected.sort_values("row").drop_duplicates(keys).reset_index(drop=True)
    fit = selected["row"].isin(split.train).to_numpy()
    val = selected["row"].isin(split.validation).to_numpy()
    test = selected["row"].isin(split.test).to_numpy()
    if min(fit.sum(), val.sum(), test.sum()) < 100 or not np.all(fit | val | test):
        raise ValueError("Insufficient observed report pairs in the locked partitions.")
    roles = {name: set(selected.loc[mask, "pid"]) for name, mask in (("train", fit), ("validation", val), ("test", test))}
    if roles["train"] & roles["validation"] or roles["validation"] & roles["test"] or roles["train"] & roles["test"]:
        raise AssertionError("Report origins cross player splits.")
    label = selected["source_table"].astype(str) + ":" + selected["psychological_dimension"].astype(str)
    known = sorted(label[fit].unique())
    current = selected["score"].to_numpy(dtype=float)
    previous = selected["previous_score"].fillna(selected["score"]).to_numpy(dtype=float)
    age = (selected["time"] - selected["previous_time"]).dt.total_seconds().fillna(0).to_numpy() / 3600
    history = np.column_stack([current, current - previous, np.log1p(age),
                               selected["previous_score"].notna(), *(label.eq(value) for value in known)])
    delta = selected["next_score"].to_numpy(dtype=float) - current
    scale = np.std(delta[fit])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The observed report change has no training variation.")
    delta /= scale
    train_alphas = (0.1, 1.0, 10.0, 100.0)

    def fit_head(features: np.ndarray) -> tuple[np.ndarray, float]:
        best = (np.inf, None, None)
        for alpha in train_alphas:
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(features[fit], delta[fit])
            loss = np.mean((model.predict(features[val]) - delta[val]) ** 2)
            if loss < best[0]:
                best = (loss, alpha, model)
        return best[2].predict(features[test]), best[1]

    hist_pred, hist_alpha = fit_head(history)
    _, cluster = np.unique(selected.loc[test, "pid"], return_inverse=True)
    n_players = len(roles["test"])
    counts = np.bincount(cluster)
    reference = np.c_[delta[test] ** 2, (hist_pred - delta[test]) ** 2]
    candidate = diagnostics.frozen_candidate()
    checkpoint_root = RESULTS / "strengthened_checkpoints"
    rows = selected["row"].to_numpy()
    errors, records = [], []
    for seed in diagnostics.POWERWASH_SEEDS:
        path = checkpoint_root / f"Full_{seed}.pt"
        model, loaded, identity = architecture.load_strengthened_checkpoint(
            path, bundle.input_matrix.shape[1], data["device"]
        )
        if loaded != candidate or identity["seed"] != seed or identity["configuration"] != "Full IBD-OWM":
            raise AssertionError(f"Unexpected checkpoint: {path.name}")
        frozen = architecture.predict_outputs(model, rows, candidate, data)["world"]
        pred, alpha = fit_head(np.c_[history, frozen])
        errors.append(cluster_sums(np.c_[reference, (pred - delta[test]) ** 2], cluster, n_players))
        records.append(dict(seed=seed, alpha=alpha, checkpoint_sha256=sha256(path)))
    errors = np.stack(errors)
    result = observed_report_intervals(errors, counts)
    output = RESULTS / "revision_validation"
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "owm_observed_report_errors.npz"
    np.savez_compressed(archive, errors=errors, counts=counts)
    report = dict(scope="Distinct next-observed-report sensitivity analysis, not original OWM acceptance.",
                  data_fingerprints=fingerprint, max_report_gap_days=30,
                  outcome="Next actual minus current score, same player, source, and dimension; no imputation.",
                  target_scale_train_sd=float(scale), eligible_counts=dict(train=int(fit.sum()), validation=int(val.sum()), test=int(test.sum())),
                  eligible_players={key: len(ids) for key, ids in roles.items()},
                  scale_fit="training only", compared_models=["persistence", "history_ridge", "history_and_frozen_owm_ridge"],
                  alphas=train_alphas, history_alpha=hist_alpha, owm_heads=records,
                  paired_cluster_inference=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, simultaneous_confidence=0.95),
                  anonymous_archive_sha256=sha256(archive), results=result)
    (output / "owm_observed_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["results"], indent=2), flush=True)


def observed_report_intervals(errors: np.ndarray, counts: np.ndarray) -> dict:
    n_seed, n_player, _ = errors.shape
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS // 500):
        seeds = rng.multinomial(n_seed, np.full(n_seed, 1 / n_seed), size=500)
        players = rng.multinomial(n_player, np.full(n_player, 1 / n_player), size=500)
        sse = np.einsum("bs,spm,bp->bm", seeds, errors, players, optimize=True)
        rmse = np.sqrt(sse / (n_seed * (players @ counts)[:, None]))
        draws.append(rmse[:, 2, None] - rmse[:, :2])
    lower, upper = np.quantile(np.concatenate(draws), [0.0125, 0.9875], axis=0)
    point = np.sqrt(errors.sum(axis=(0, 1)) / (counts.sum() * n_seed))
    return dict(rmse=point.tolist(), owm_minus_reference=(point[2] - point[:2]).tolist(),
                simultaneous_ci=np.stack([lower, upper], axis=-1).tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    parser.add_argument("--verify-records", type=Path, metavar="RESULT_DIRECTORY")
    parser.add_argument("--observed-report", action="store_true")
    parser.add_argument("--seed-metrics", type=Path, default=RESULTS / "strengthened_ablation_seed_metrics.csv")
    args = parser.parse_args()
    if args.verify_records is not None:
        directory = args.verify_records
        if args.observed_report:
            report = json.loads((directory / "owm_observed_report.json").read_text(encoding="utf-8"))
            archive = directory / "owm_observed_report_errors.npz"
            if sha256(archive) != report["anonymous_archive_sha256"]:
                raise ValueError("Observed report error archive checksum mismatch.")
            with np.load(archive, allow_pickle=False) as saved:
                for key, value in observed_report_intervals(saved["errors"], saved["counts"]).items():
                    np.testing.assert_allclose(value, report["results"][key], atol=1e-10)
            print("[audit] observed report intervals reproduced.")
            return
        report = json.loads((directory / "owm_acceptance.json").read_text(encoding="utf-8"))
        archive = directory / "owm_acceptance_cluster_errors.npz"
        if sha256(archive) != report["anonymous_cluster_errors_sha256"]:
            raise ValueError("OWM error archive checksum mismatch.")
        with np.load(archive, allow_pickle=False) as sums:
            table, verdict = acceptance_intervals(
                sums["error_sums"], sums["counts"], report["bootstrap"]["draws"],
                report["bootstrap"]["seed"],
            )
        pd.testing.assert_frame_equal(table, pd.read_csv(directory / "owm_acceptance.csv"))
        overall = "passed" if verdict == "passed" and report["target_validity"]["passed"] else "not_established"
        if verdict != report["numerical_gate_status"] or overall != report["status"]:
            raise AssertionError("The archived verdict differs from the recomputation.")
        print(f"[audit] OWM bounds and verdict reproduced: {overall}", flush=True)
        return
    if args.observed_report:
        observed_report_audit(args.device)
        return
    args.epochs, args.evaluation_interval, args.patience = 80, 4, 5
    settings = diagnostics.powerwash_args(args)
    seeds = diagnostics.POWERWASH_SEEDS
    if len(seeds) != 10:
        raise ValueError("The OWM acceptance study requires ten paired seeds.")
    data = architecture.load_data(settings)
    frame, split, bundle = data["frame"], data["split"], data["bundle"]
    fingerprint = unified.protocol_fingerprints(frame, split, bundle)
    unified.validate_fingerprints(fingerprint, smoke=False)
    directory = RESULTS / "strengthened_checkpoints"
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    candidate = diagnostics.frozen_candidate()
    if (metadata["split_sha256"] != fingerprint["split_sha256"]
            or metadata["sequence_sha256"] != data["sequence_index"].fingerprint
            or metadata["candidate"] != asdict(candidate) or metadata["epochs"] != args.epochs):
        raise ValueError("Incompatible Full checkpoint suite.")
    test = np.asarray(split.test)
    train = np.asarray(split.train)
    target = bundle.world_target[test].astype(np.float64)
    mask = bundle.world_mask[test]
    _, clusters = np.unique(frame.iloc[test]["pid"], return_inverse=True)
    n_players = int(clusters.max() + 1)
    counts = cluster_sums(mask, clusters, n_players)
    train_mask = bundle.world_mask[train]
    train_mean = np.where(train_mask, bundle.world_target[train], 0).sum(axis=0, dtype=np.float64)
    train_mean /= train_mask.sum(axis=0)
    reference = cluster_sums(np.where(mask, (target - train_mean) ** 2, 0), clusters, n_players)
    missing_next_report = mask[:, 1] & ~np.isfinite(
        pd.to_numeric(frame.iloc[test]["next_psychological_score"], errors="coerce")
    ).to_numpy()
    expected = pd.read_csv(args.seed_metrics)
    expected = expected.loc[expected["configuration"].eq("Full IBD-OWM")].set_index("seed")
    pairs, fit_records = [], []
    for seed in seeds:
        print(f"[owm] paired seed {seed}", flush=True)
        checkpoint = directory / f"Full_{seed}.pt"
        full, loaded, identity = architecture.load_strengthened_checkpoint(
            checkpoint, bundle.input_matrix.shape[1], data["device"]
        )
        if (loaded != candidate or identity["seed"] != seed
                or identity["configuration"] != "Full IBD-OWM"):
            raise AssertionError(f"Unexpected joint checkpoint identity: {checkpoint.name}")
        predicted = architecture.predict_outputs(full, test, loaded, data)["world"]
        joint_error = (predicted.astype(np.float64) - target) ** 2
        pooled = np.sqrt(joint_error[mask].mean())
        np.testing.assert_allclose(pooled, expected.at[seed, "test_owm_rmse"], atol=2e-6, rtol=0)
        del full
        independent, record = diagnostics.train_single_task(
            data, candidate, "OWM", seed, args.epochs, args.evaluation_interval, args.patience
        )
        pred = architecture.predict_outputs(independent, test, candidate, data)["world"]
        independent_error = (pred.astype(np.float64) - target) ** 2
        del independent
        pairs.append(np.stack([
            cluster_sums(np.where(mask, joint_error, 0), clusters, n_players),
            cluster_sums(np.where(mask, independent_error, 0), clusters, n_players),
            reference,
        ], axis=1))
        fit_records.append({"seed": seed, "joint_checkpoint_sha256": sha256(checkpoint),
                            "joint_pooled_rmse": float(pooled),
                            "independent_pooled_rmse": float(np.sqrt(independent_error[mask].mean())),
                            **record})
    error_sums = np.stack(pairs)
    table, numerical = acceptance_intervals(error_sums, counts, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    support = {label: int(n) for label, n in zip(COORDINATES, mask.sum(axis=0), strict=True)}
    missed = int(missing_next_report.sum())
    target_valid = missed == 0
    verdict = "passed" if numerical == "passed" and target_valid else "not_established"
    output = RESULTS / "revision_validation"
    output.mkdir(parents=True, exist_ok=True)
    cluster_path = output / "owm_acceptance_cluster_errors.npz"
    np.savez_compressed(cluster_path, error_sums=error_sums, counts=counts, seeds=np.array(seeds))
    table.to_csv(output / "owm_acceptance.csv", index=False)
    report = {
        "scope": "New public-data rerun; does not fill the historical acceptance ledger.",
        "status": verdict, "numerical_gate_status": numerical,
        "target_validity": {
            "passed": target_valid, "component": "reported_state_change",
            "observed_current_and_next_score": support["reported_state_change"] - missed,
            "interpretation": "The archived score is not evidence of observed report-change prediction where the next report was imputed.",
        },
        "data_version_id": unified.DATA_VERSION["data_version_id"],
        "fingerprints": fingerprint, "train_only_world_scaling": bundle.diagnostics["world_target_scaling"],
        "test_origins": len(test), "test_player_clusters": n_players, "coordinates": list(COORDINATES),
        "coordinate_support": support, "valid_state_change_with_missing_next_score": missed,
        "target_mask_sha256": unified.array_sha256(bundle.world_mask),
        "model": asdict(candidate), "epoch_cap": args.epochs, "validation_interval": args.evaluation_interval,
        "patience": args.patience, "joint_selection": "Archived validation action checkpoint",
        "independent_selection": "Lowest validation OWM RMSE",
        "paired_fits": fit_records, "engine": str(data["device"]), "torch": torch.__version__,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "family_size": len(table),
                      "alpha": ALPHA, "method": "Crossed paired seed/player percentile bootstrap; one-sided Bonferroni"},
        "intervals": table.to_dict("records"), "anonymous_cluster_errors_sha256": sha256(cluster_path),
    }
    (output / "owm_acceptance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[done] public-data OWM gate: {verdict}; {table['cleared'].sum()}/{len(table)} bounds clear", flush=True)


if __name__ == "__main__":
    main()
