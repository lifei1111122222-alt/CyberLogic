"""Recompute revision-facing metrics from the canonical prediction artifacts.

This audit does not train models or create observations. It recomputes the
reported seed-level action metrics from the stored row predictions and checks
them against the canonical CSV summaries. The output is a compact provenance
record for the revision package.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata as packages
import json
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "revision_validation" / "model_output_audit.json"
OULAD_OUTPUT = OUTPUT.with_name("oulad_rerun_estimands.json")
HISTORICAL_OUTPUT = OUTPUT.with_name("historical_evidence.json")
PUBLIC_COMMIT = "601106d1b988b4061f50c69bc1c86a1b79531b74"
RELEASE_RECORD = "metadata/release_provenance.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_release_files(snapshot: Path) -> list[Path]:
    folders = [snapshot / path for path in ("scripts", "external/official_baselines/iTransformer",
                                             "results/strengthened_checkpoints")]
    return sorted([snapshot / "requirements.txt", snapshot / "metadata/data_version.json"] + [
        path for folder in folders for path in folder.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    ])


def verify_source_release(snapshot: Path) -> None:
    record = json.loads((snapshot / RELEASE_RECORD).read_text(encoding="utf-8"))
    observed = {path.relative_to(snapshot).as_posix(): sha256(path) for path in source_release_files(snapshot)}
    if observed != record["sha256"]:
        raise ValueError("Runnable snapshot file hashes differ from the release record.")
    print(f"[audit] Verified {len(observed)} runnable source and checkpoint files.")


def record_source_release(snapshot: Path, source_git: Path) -> None:
    files = source_release_files(snapshot)
    weights = sorted((snapshot / "results/strengthened_checkpoints").glob("Full_*.pt"))
    cohort_metadata = snapshot / "results/strengthened_checkpoints/metadata.json"
    checkpoint = json.loads(cohort_metadata.read_text(encoding="utf-8"))
    data = json.loads((snapshot / "metadata/data_version.json").read_text(encoding="utf-8"))
    local = json.loads((RESULTS / "strengthened_ablation_metadata.json").read_text(encoding="utf-8"))
    if len(weights) != 10 or local["data_version_id"] != data["data_version_id"] or local["split_sha256"] != checkpoint["split_sha256"]:
        raise ValueError("Checkpoint suite and locked input manifest do not agree.")
    original = json.loads((RESULTS / "functional_diagnostics_metadata.json").read_text(encoding="utf-8"))
    tree = subprocess.check_output(["git", "-C", str(source_git), "ls-tree", "-r", "--name-only", PUBLIC_COMMIT], text=True).splitlines()
    upstream = {}
    for path in (name for name in tree if name.startswith("scripts/") or name == "requirements.txt"):
        blob = subprocess.check_output(["git", "-C", str(source_git), "show", f"{PUBLIC_COMMIT}:{path}"])
        checksum = hashlib.sha256(blob).hexdigest()
        upstream[path] = dict(sha256=checksum, snapshot_byte_match=sha256(snapshot / path) == checksum)
    if upstream["scripts/run_functional_diagnostics.py"]["sha256"] != original["script_sha256"]:
        raise AssertionError("Original runner provenance does not match its execution metadata.")
    record = dict(
        scope="Checksummed executable release for the public-data reruns; not a historical checkpoint recovery.",
        sha256={path.relative_to(snapshot).as_posix(): sha256(path) for path in files},
        data_version_id=data["data_version_id"], formal_data_fingerprints=local["protocol_fingerprints"],
        full_checkpoint_seeds=[int(path.stem.removeprefix("Full_")) for path in weights],
        selected_candidate=checkpoint["candidate"], epochs=checkpoint["epochs"],
        architecture_development_id=checkpoint["candidate_id"],
        checkpoint_training_command="python scripts/run_strengthened_suite.py --device cuda",
        python=platform.python_version(),
        dependency_versions={name: packages.version(name) for name in ("torch", "duckdb", "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "matplotlib", "psutil", "tabulate")},
        public_source_commit=PUBLIC_COMMIT, public_source_blobs=upstream,
        project_license_files_in_public_commit=[name for name in tree if Path(name).name.lower().startswith(("license", "copying"))],
        independent_verification="Full model weights, loaders, training and evaluation scripts are supplied. Raw data are obtained from the pinned public sources. Anonymous archives reproduce statistics offline.",
        remaining_unavailable=["original private cross-cohort player-key mapping", "original same-subgroup single-task predictions and random-reference draws", "project-wide historical checkpoint-generating revision and original-project license"],
    )
    (snapshot / RELEASE_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    verify_source_release(snapshot)


def check_close(
    checks: list[dict[str, object]],
    label: str,
    observed: float,
    expected: float,
    tolerance: float = 1e-10,
) -> None:
    error = abs(float(observed) - float(expected))
    checks.append(
        {
            "check": label,
            "passed": bool(error <= tolerance),
            "observed": float(observed),
            "expected": float(expected),
            "absolute_error": float(error),
            "tolerance": tolerance,
        }
    )


def audit_action_predictions(
    predictions_path: Path,
    summary_path: Path,
    key_column: str,
    model_column: str,
    accuracy_column: str,
    macro_f1_column: str,
    standalone_summary_path: Path | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    predictions = pd.read_parquet(predictions_path)
    summary = pd.read_csv(summary_path)
    probability_columns = [
        "probability_continue",
        "probability_pause",
        "probability_quit",
        "probability_switch_task",
    ]
    checks: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    grouping = [model_column, "seed"] if model_column in predictions.columns else ["configuration", "seed"]
    if key_column not in summary.columns:
        raise KeyError(f"Missing summary key column: {key_column}")
    for keys, group in predictions.groupby(grouping, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        model = str(keys[0])
        seed = int(keys[1])
        truth = group["truth"].to_numpy(dtype=int)
        probabilities = group[probability_columns].to_numpy(dtype=float)
        prediction = probabilities.argmax(axis=1)
        record = {
            "model": model,
            "seed": seed,
            "rows": int(len(group)),
            "accuracy": float(accuracy_score(truth, prediction)),
            "macro_f1": float(f1_score(truth, prediction, average="macro", zero_division=0)),
        }
        rows.append(record)
        match = summary[(summary[key_column].astype(str) == model) & (summary["seed"] == seed)]
        expected_accuracy = accuracy_column
        expected_macro_f1 = macro_f1_column
        if match.empty and model == "HGB standalone" and standalone_summary_path is not None:
            standalone = pd.read_csv(standalone_summary_path)
            match = standalone[standalone[key_column].eq(model) & standalone["evaluation_seeds"].eq(1)]
            expected_accuracy += "_mean"
            expected_macro_f1 += "_mean"
        if len(match) != 1:
            raise ValueError(f"Expected one summary row for {model}/{seed}, found {len(match)}")
        expected = match.iloc[0]
        check_close(
            checks,
            f"{model}/{seed}/accuracy",
            record["accuracy"],
            expected[expected_accuracy],
        )
        check_close(
            checks,
            f"{model}/{seed}/macro_f1",
            record["macro_f1"],
            expected[expected_macro_f1],
        )
    return checks, {
        "rows": len(predictions),
        "groups": len(rows),
        "group_metrics": rows,
        "source_sha256": sha256(predictions_path),
        "summary_sha256": sha256(summary_path),
        **({"standalone_summary_sha256": sha256(standalone_summary_path)}
           if standalone_summary_path is not None else {}),
    }


def audit_oulad_estimands() -> dict[str, object]:
    stem = "cross_dataset_validation"
    summary_path = RESULTS / f"{stem}_results.csv"
    trials_path = RESULTS / f"{stem}_trials.csv"
    predictions_path = RESULTS / f"{stem}_predictions.parquet"
    summary = pd.read_csv(summary_path).set_index("configuration")
    trials = pd.read_csv(trials_path)
    trials = trials.loc[
        trials["record_type"].eq("final_seed")
        & trials["evaluation"].eq("student_disjoint")
    ]
    predictions = pd.read_parquet(predictions_path)
    predictions = predictions.loc[predictions["evaluation"].eq("student_disjoint")]
    keys = ["pid", "code_module", "code_presentation", "week_index"]
    reference, full = (
        predictions.loc[predictions["configuration"].eq(model)].set_index(keys).sort_index()
        for model in ("D", "Full IBD-OWM")
    )
    if not reference.index.is_unique or not reference.index.equals(full.index):
        raise AssertionError("OULAD ensemble predictions are not paired by origin.")
    if not reference["action"].equals(full["action"]):
        raise AssertionError("OULAD truth differs between models.")
    checks: list[dict[str, object]] = []
    results: dict[str, object] = {}
    for metric, score in (
        ("accuracy", accuracy_score),
        ("macro_f1", lambda truth, pred: f1_score(truth, pred, average="macro")),
    ):
        pairs = trials.pivot(index="seed", columns="configuration", values=metric)
        models = ["D", "Full IBD-OWM"]
        if len(pairs) != 10 or pairs[models].isna().any().any():
            raise AssertionError("Expected ten complete paired OULAD final seeds.")
        difference = pairs[models[1]] - pairs[models[0]]
        mean = float(difference.mean())
        low, high = stats.t.interval(0.95, len(difference) - 1, loc=mean, scale=stats.sem(difference))
        ensemble = [float(score(row["action"], row["prediction"])) for row in (reference, full)]
        for index, model in enumerate(models):
            check_close(checks, f"{model}/{metric}/seed_mean", pairs[model].mean(),
                        summary.at[model, f"{metric}_mean"])
            check_close(checks, f"{model}/{metric}/ensemble", ensemble[index],
                        summary.at[model, f"ensemble_{metric}"])
        results[metric] = {
            "paired_seed_mean_difference": mean,
            "paired_seed_t_ci95": [float(low), float(high)],
            "ensemble_point_difference": ensemble[1] - ensemble[0],
        }
    observed = results["accuracy"]["ensemble_point_difference"]
    full_summary = summary.loc["Full IBD-OWM"]
    check_close(checks, "accuracy/ensemble/point_difference", observed,
                full_summary["endpoint_delta_accuracy_from_D"])
    from run_ibd_ablation import paired_player_bootstrap

    ensemble_ci = paired_player_bootstrap(
        reference["action"].to_numpy(),
        reference["prediction"].to_numpy(),
        full["prediction"].to_numpy(),
        reference.index.get_level_values("pid").to_numpy(),
        repetitions=2000,
        seed=2526,
    )
    for column, value in zip(
        ["ci_low", "ci_high", "bootstrap_p_value"], ensemble_ci, strict=True
    ):
        check_close(checks, f"accuracy/ensemble/{column}", value,
                    full_summary[f"endpoint_accuracy_{column}" if column.startswith("ci_")
                                 else "endpoint_player_bootstrap_p_value"])
    results["accuracy"]["ensemble_student_bootstrap_ci95"] = list(ensemble_ci[:2])
    results["accuracy"]["ensemble_student_bootstrap_p_value"] = ensemble_ci[2]
    margin = 0.005
    results["accuracy"]["noninferiority_lower_bound_check"] = {
        "absolute_accuracy_margin": margin,
        "paired_seeds_on_fixed_test_students": results["accuracy"]["paired_seed_t_ci95"][0] > -margin,
        "ensembles_under_student_resampling": ensemble_ci[0] > -margin,
        "rule": "Conservative lower endpoint of the respective two-sided 95% interval exceeds the negative margin.",
    }
    if not all(check["passed"] for check in checks):
        raise AssertionError(f"OULAD metric mismatch: {[c for c in checks if not c['passed']]}")
    return {
        "paired_seeds": pairs.index.astype(int).tolist(),
        "ensemble_test_origins": len(reference),
        "ensemble_test_students": int(reference.index.get_level_values("pid").nunique()),
        "metrics": results,
        "checks": checks,
        "source_sha256": {p.name: sha256(p) for p in (summary_path, trials_path, predictions_path)},
        "scope": "Seed intervals condition on fixed test students. Ensemble effects are distinct.",
    }


def audit_historical_evidence(manifest: Path, source_git: Path) -> dict[str, object]:
    inventory = {
        name: (int(size.replace(",", "")), checksum)
        for name, size, checksum in re.findall(
            r"\| \x60([^\x60]+)\x60 \| ([\d,]+) \| \x60([0-9a-f]{64})\x60 \|",
            manifest.read_text(encoding="utf-8"),
        )
    }
    paths = {
        "subgroups": "results/functional_diagnostics_subgroups.csv",
        "diagnostics_metadata": "results/functional_diagnostics_metadata.json",
        "oulad_confusion": "results/functional_diagnostics_classification.csv",
        "oulad_predictions": "results/cross_dataset_validation_predictions.parquet",
    }
    matches = {}
    for key, relative in paths.items():
        path = ROOT / relative
        observed = (path.stat().st_size, sha256(path))
        if observed != inventory[relative]:
            raise AssertionError(f"Not byte-identical to the historical manifest: {relative}")
        matches[key] = {"path": relative, "bytes": observed[0], "sha256": observed[1]}

    runner = "scripts/run_functional_diagnostics.py"
    o_runner = "scripts/run_cross_dataset_validation.py"
    sources = {
        filename: subprocess.check_output(["git", "-C", str(source_git), "show",
                                           f"{PUBLIC_COMMIT}:{filename}"])
        for filename in (runner, o_runner)
    }
    metadata = json.loads((ROOT / paths["diagnostics_metadata"]).read_text(encoding="utf-8"))
    runner_hash = hashlib.sha256(sources[runner]).hexdigest()
    if runner_hash != metadata["script_sha256"]:
        raise AssertionError("Public subgroup runner does not match the historical run metadata.")
    tree = subprocess.check_output(
        ["git", "-C", str(source_git), "ls-tree", "-r", "--name-only", PUBLIC_COMMIT], text=True,
    ).splitlines()
    license_files = [name for name in tree if Path(name).name.lower().startswith(("license", "copying"))]

    strata = pd.read_csv(ROOT / paths["subgroups"])
    overall = strata.loc[strata["family"].eq("overall")].squeeze()
    candidates = strata.loc[~strata["family"].eq("overall")].copy()
    if len(strata) != metadata["result_rows"]["subgroups"] or len(candidates) + 1 != len(strata):
        raise AssertionError("Missing or extra historical subgroup rows.")
    gap = candidates["action_accuracy"] - overall["action_accuracy"]
    support = [f"{endpoint}_support" for endpoint in ("orientation", "belief", "owm", "governance")]
    quality = pd.DataFrame({
        "orientation": candidates["orientation_macro_f1"] / overall["orientation_macro_f1"],
        **{endpoint: overall[f"{endpoint}_rmse"] / candidates[f"{endpoint}_rmse"]
           for endpoint in ("belief", "owm", "governance")},
    })
    worst = quality.min(axis=1)
    np.testing.assert_allclose(gap, candidates["action_accuracy_gap"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(worst, candidates["worst_module_quality_vs_overall"], atol=1e-12, rtol=0)
    if not quality.idxmin(axis=1).equals(candidates["worst_module"]):
        raise AssertionError("Worst-endpoint labels disagree with the candidate scores.")
    eligibility = candidates["rows"].ge(100) & candidates[support].min(axis=1).ge(100) & gap.abs().le(0.02)
    eligible = candidates.loc[eligibility].assign(recomputed_worst=worst[eligibility])
    if eligible.empty:
        raise AssertionError("The historical principal selector unexpectedly requires fallback.")
    selected = eligible.sort_values(["recomputed_worst", "rows"], ascending=[True, False]).iloc[0]
    if strata.loc[strata["selected_audit_case"], "stratum"].tolist() != [selected["stratum"]]:
        raise AssertionError("The historical subgroup selection cannot be reproduced.")

    confusion = pd.read_csv(ROOT / paths["oulad_confusion"])
    confusion = confusion.loc[confusion["dataset"].eq("OULAD") & confusion["record_type"].eq("confusion")]
    predictions = pd.read_parquet(ROOT / paths["oulad_predictions"])
    panel = predictions.loc[predictions["evaluation"].eq("student_disjoint")]
    ensemble_counts = {}
    for model in ("D", "Full IBD-OWM"):
        rows = confusion.loc[confusion["model"].eq(model)]
        prediction = panel.loc[panel["configuration"].eq(model)]
        raw_counts = prediction.groupby(["action", "prediction"]).size()
        historical_counts = rows.set_index(["true_class", "predicted_class"])["count"]
        if not np.array_equal(raw_counts.reindex(historical_counts.index, fill_value=0), historical_counts):
            raise AssertionError(f"Historical OULAD confusion cells do not match predictions for {model}.")
        ensemble_counts[model] = {
            "correct": int(rows.loc[rows["true_class"].eq(rows["predicted_class"]), "count"].sum()),
            "test_origins": int(rows["count"].sum()),
        }
    scores = {model: v["correct"] / v["test_origins"] for model, v in ensemble_counts.items()}
    delta = scores["Full IBD-OWM"] - scores["D"]
    published_code = sources[o_runner].decode("utf-8").splitlines()
    endpoints = {name: next(i for i, line in enumerate(published_code, 1) if token in line)
                 for name, token in {
                     "ensemble_delta": 'endpoint["ensemble_accuracy"] - summary_rows[0]["ensemble_accuracy"]',
                     "figure_endpoint": 'float(summary.iloc[-1]["endpoint_delta_accuracy_from_D"])',
                 }.items()}
    independent = audit_oulad_estimands()
    np.testing.assert_allclose(delta, independent["metrics"]["accuracy"]["ensemble_point_difference"],
                               atol=1e-12, rtol=0)
    if f"{delta:.4f}" != "-0.0031":
        raise AssertionError("The authentic ensemble contrast does not round to the reported value.")
    return {
        "historical_manifest_sha256": sha256(manifest),
        "byte_verified_artifacts": matches,
        "public_commit": PUBLIC_COMMIT,
        "license_files_at_public_commit": license_files,
        "subgroups": {
            "run_metadata_script_sha256": metadata["script_sha256"], "public_runner_sha256": runner_hash,
            "runner_exact_match": True, "locked_split_sha256": metadata["split_sha256"],
            "total_export_rows": len(strata), "selectable_candidate_definitions": len(candidates),
            "overall_reference_rows": 1, "eligible_candidates": candidates.loc[eligibility, "stratum"].tolist(),
            "selected": selected["stratum"], "selected_origins": int(selected["rows"]),
            "selected_players": int(selected["players"]), "worst_module": selected["worst_module"],
            "selected_risk_rmse": float(selected["governance_rmse"]),
            "overall_risk_rmse": float(overall["governance_rmse"]),
            "selected_accuracy_gap": float(selected["action_accuracy_gap"]),
            "scope": "Replayed the original aggregate selection, not model fitting or confirmation-cohort crosswalk.",
        },
        "oulad": {
            "public_runner_sha256": hashlib.sha256(sources[o_runner]).hexdigest(),
            "code_lines": endpoints, "historical_prediction_bytes_matched": True,
            "confusion_cell_checks": 32, "ensemble_counts": ensemble_counts,
            "ensemble_accuracy": scores,
            "ensemble_full_minus_d": delta, "rerun_accuracy_estimands": independent["metrics"]["accuracy"],
            "scope": "The archived plot's endpoint is the difference of ensemble accuracies, not of seed means.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oulad-only", action="store_true")
    parser.add_argument("--historical-manifest", type=Path)
    parser.add_argument("--source-git", type=Path)
    parser.add_argument("--record-source-release", type=Path, metavar="SNAPSHOT_ROOT")
    parser.add_argument("--verify-source-release", type=Path, metavar="SNAPSHOT_ROOT")
    args = parser.parse_args()
    if args.verify_source_release:
        verify_source_release(args.verify_source_release)
        return
    if args.record_source_release:
        if args.source_git is None:
            parser.error("--record-source-release requires --source-git")
        record_source_release(args.record_source_release, args.source_git)
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if args.historical_manifest or args.source_git:
        if args.historical_manifest is None or args.source_git is None or args.oulad_only:
            parser.error("Provide both --historical-manifest and --source-git for the historical audit.")
        report = audit_historical_evidence(args.historical_manifest, args.source_git)
        HISTORICAL_OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[audit] original subgroup and OULAD provenance verified: {HISTORICAL_OUTPUT}")
        return
    oulad = audit_oulad_estimands()
    OULAD_OUTPUT.write_text(json.dumps(oulad, indent=2) + "\n", encoding="utf-8")
    if args.oulad_only:
        print(f"[audit] paired OULAD score and ensemble checks passed: {OULAD_OUTPUT}")
        return
    from run_unified_protocol import DATA_VERSION, EXPECTED_FINGERPRINTS

    ablation_metadata = json.loads(
        (RESULTS / "strengthened_ablation_metadata.json").read_text(encoding="utf-8")
    )
    baseline_metadata = json.loads(
        (RESULTS / "external_baselines_metadata.json").read_text(encoding="utf-8")
    )
    if (ablation_metadata["protocol_fingerprints"] != EXPECTED_FINGERPRINTS
            or ablation_metadata["data_version_id"] != DATA_VERSION["data_version_id"]):
        raise AssertionError("PowerWash ablation is not from the locked rerun data version.")
    expected_external = {key: EXPECTED_FINGERPRINTS[key]
                         for key in ("dataset_sha256", "input_sha256", "split_sha256")}
    if baseline_metadata["fingerprints"] != expected_external:
        raise AssertionError("External baselines are not from the locked rerun data version.")

    checks: list[dict[str, object]] = []
    source: dict[str, object] = {"oulad_rerun_estimands": oulad}

    action_checks, action_source = audit_action_predictions(
        RESULTS / "strengthened_ablation_predictions.parquet",
        RESULTS / "strengthened_ablation_seed_metrics.csv",
        "configuration",
        "configuration",
        "test_accuracy",
        "test_macro_f1",
    )
    checks.extend(action_checks)
    source["strengthened_ablation"] = action_source

    baseline_checks, baseline_source = audit_action_predictions(
        RESULTS / "external_baselines_predictions.parquet",
        RESULTS / "external_baselines_seed_metrics.csv",
        "model",
        "model",
        "accuracy",
        "macro_f1",
    )
    checks.extend(baseline_checks)
    source["external_baselines"] = baseline_source

    prior_checks, prior_source = audit_action_predictions(
        RESULTS / "hgb_prior_fairness_predictions.parquet",
        RESULTS / "hgb_prior_fairness_seed_metrics.csv",
        "configuration",
        "configuration",
        "test_accuracy",
        "test_macro_f1",
        standalone_summary_path=RESULTS / "hgb_prior_fairness_results.csv",
    )
    checks.extend(prior_checks)
    source["hgb_prior_fairness"] = prior_source

    rollouts_path = RESULTS / "governance_validation_rollouts.parquet"
    rollouts = pd.read_parquet(rollouts_path)
    if not rollouts["risk_score"].map(np.isfinite).all():
        raise ValueError("Governance rollout contains non-finite risk scores")
    source["governance_rollouts"] = {
        "rows": int(len(rollouts)),
        "players": int(rollouts["pid"].nunique()),
        "policies": sorted(rollouts["policy"].dropna().unique().tolist()),
        "strengths": sorted(rollouts["strength"].dropna().unique().tolist()),
        "source_sha256": sha256(rollouts_path),
    }

    result = {
        "audit": "revision_model_output_recomputation",
        "data_version_id": DATA_VERSION["data_version_id"],
        "status": "passed" if all(item["passed"] for item in checks) else "failed",
        "checks": checks,
        "check_count": len(checks),
        "failed_checks": [item for item in checks if not item["passed"]],
        "sources": source,
        "scope": [
            "Recomputed row-level action accuracy and Macro-F1 for every stored seed.",
            "Checked the recomputed metrics against canonical seed summaries.",
            "Verified finite Governance rollout scores and declared policy grid.",
            "No model fitting, database reconstruction, or new observations were performed.",
        ],
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[audit] {result['status']}: {len(checks)} seed-level metric checks; {OUTPUT}")
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
