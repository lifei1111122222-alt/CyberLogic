"""Fixed-threshold PowerWash audit on a disjoint public-data player block."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

import run_architecture_study as arch
import run_functional_diagnostics as diag
import run_ibd_ablation as ibd
import run_unified_protocol as unified
from run_revision_audit import sha256


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "revision_validation"
PREFIX = "subgroup_replication"
OFFSET, PLAYERS = 8000, 2000
THRESHOLD = 120
HELDOUT_PER_ACTION = 32_000
DRAWS, SEED = 20_000, 92641
GROUPS = ("at_most_120", "over_120")
ENDPOINTS = ("full_rmse_gap", "risk_only_rmse_gap", "rmse_interaction", "full_action_accuracy_gap")


def summarize(pooled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origins, labeled, _, _, full_error, single_error, correct = np.moveaxis(pooled, -1, 0)
    if np.any(labeled == 0) or np.any(origins == 0):
        raise ValueError("A resample has no outcome support.")
    full, single, action = np.sqrt(full_error / labeled), np.sqrt(single_error / labeled), correct / origins
    return full, single, action


def contrasts(pooled: np.ndarray) -> np.ndarray:
    full, single, action = summarize(pooled)
    gaps = [metric[..., 1] - metric[..., 0] for metric in (full, single, action)]
    return np.stack([gaps[0], gaps[1], gaps[0] - gaps[1], gaps[2]], axis=-1)


def intervals(cluster_stats: np.ndarray) -> list[dict]:
    n_seed, n_player, _, _ = cluster_stats.shape
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(DRAWS // 200):
        seed_weights = rng.multinomial(n_seed, np.full(n_seed, 1 / n_seed), size=200)
        player_weights = rng.multinomial(n_player, np.full(n_player, 1 / n_player), size=200)
        draws.append(contrasts(np.einsum("bs,spgc,bp->bgc", seed_weights, cluster_stats,
                                         player_weights, optimize=True)))
    point = contrasts(cluster_stats.sum(axis=(0, 1)))
    samples = np.concatenate(draws)
    tail = 0.05 / (2 * len(ENDPOINTS))
    lower, upper = np.quantile(samples, [tail, 1 - tail], axis=0)
    return [dict(endpoint=name, estimate=float(est), lower=float(lo), upper=float(hi))
            for name, est, lo, hi in zip(ENDPOINTS, point, lower, upper, strict=True)]


def matched_reference(groups: np.ndarray, cluster: np.ndarray, observed: np.ndarray,
                      errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match both the number of labeled players and their labeled-origin counts."""
    by_player = [np.flatnonzero(observed & (cluster == i)) for i in range(int(cluster.max()) + 1)]
    requested = sorted((int((groups[rows] == 1).sum()) for rows in by_player), reverse=True)
    requested = np.array([size for size in requested if size], dtype=int)
    by_player = [rows for rows in by_player if len(rows)]
    support = np.array([len(rows) for rows in by_player])
    pools = {int(n): np.flatnonzero(support >= n) for n in np.unique(requested)}
    rng = np.random.default_rng(SEED + 1)
    out = np.empty((DRAWS, errors.shape[0]), dtype=np.float64)
    for draw in range(DRAWS):
        used = np.zeros(len(by_player), dtype=bool)
        value = np.zeros(errors.shape[0], dtype=np.float64)
        for n in requested:
            pool = pools[int(n)]
            free = pool[~used[pool]]
            player = free[rng.integers(len(free))]
            used[player] = True
            rows = by_player[player]
            selected = rows if len(rows) == n else rng.choice(rows, size=n, replace=False)
            value += errors[:, selected].sum(axis=1)
        out[draw, :] = np.sqrt(value / requested.sum())
    return out, requested


def run(device: str) -> None:
    settings = diag.powerwash_args(argparse.Namespace(device=device, epochs=80,
                                                      evaluation_interval=4, patience=5))
    core = arch.load_data(settings)
    frame, split, original = core["frame"], core["split"], core["bundle"]
    fingerprints = unified.protocol_fingerprints(frame, split, original)
    unified.validate_fingerprints(fingerprints, smoke=False)
    held = ibd.load_action_sample(settings.database, PLAYERS, OFFSET,
                                  HELDOUT_PER_ACTION, settings.max_gap_minutes)
    players = set(held["pid"])
    overlap = {part: len(players & set(frame.iloc[getattr(split, part)]["pid"]))
               for part in ("train", "validation", "test")}
    if any(overlap.values()):
        raise AssertionError("External player block is not disjoint from the locked run.")
    combined = pd.concat([frame, held], ignore_index=True)
    test = np.arange(len(frame), len(combined), dtype=np.int64)
    wide_split = ibd.SplitIndices(split.train, split.validation, np.r_[split.test, test])
    bundle = ibd.build_multitask_bundle(combined, wide_split)
    if original.input_feature_names != bundle.input_feature_names or original.diagnostics["governance_target_scaling"] != bundle.diagnostics["governance_target_scaling"]:
        raise AssertionError("Held-out evaluation changed the fitted feature or risk scale.")
    for key in ("input_matrix", "governance_mask", "governance_target"):
        np.testing.assert_array_equal(getattr(original, key), getattr(bundle, key)[:len(frame)])
    wide = arch.build_data_from_components(combined, wide_split, bundle, ibd.labels_to_indices(combined["action"]),
                                            settings.max_sequence_length, settings.split_seed, core["device"])
    for key in ("tree_logits", "sequence", "lengths"):
        np.testing.assert_array_equal(core["tensors"][key].cpu().numpy(), wide["tensors"][key][:len(frame)].cpu().numpy())
    play = pd.to_numeric(held["playtime_min"], errors="coerce").to_numpy()
    groups = np.where(np.isfinite(play), (play > THRESHOLD).astype(int), -1)
    _, cluster = np.unique(held["pid"], return_inverse=True)
    observed = bundle.governance_mask[test, 0] & (groups >= 0)
    target = bundle.governance_target[test, 0].astype(float)
    support = [int((observed & (groups == group)).sum()) for group in range(2)]
    print(f"[subgroup] {len(players)} held-out players; risk-label support {support}", flush=True)
    for group in range(2):
        if len(np.unique(cluster[observed & (groups == group)])) < 10:
            raise RuntimeError("Too few labeled player clusters for fixed-threshold inference.")
    directory = ROOT / "results" / "strengthened_checkpoints"
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    candidate = diag.frozen_candidate()
    if (metadata["split_sha256"] != fingerprints["split_sha256"]
            or metadata["sequence_sha256"] != core["sequence_index"].fingerprint
            or metadata["candidate"] != asdict(candidate) or metadata["epochs"] != 80):
        raise ValueError("Incompatible Full checkpoints.")
    fits, sums, errors = [], [], []
    for seed in diag.POWERWASH_SEEDS:
        print(f"[subgroup] paired seed {seed}", flush=True)
        path = directory / f"Full_{seed}.pt"
        full, loaded, identity = arch.load_strengthened_checkpoint(path, bundle.input_matrix.shape[1], core["device"])
        if loaded != candidate or identity["seed"] != seed or identity["configuration"] != "Full IBD-OWM":
            raise ValueError(f"Incompatible checkpoint identity: {path.name}")
        joint = arch.predict_outputs(full, test, candidate, wide)
        del full
        single, fit = diag.train_single_task(core, candidate, "G", seed, 80, 4, 5)
        standalone = arch.predict_outputs(single, test, candidate, wide)["governance"][:, 0]
        del single
        error = np.stack([(joint["governance"][:, 0] - target) ** 2, (standalone - target) ** 2])
        correct = joint["decision"].argmax(axis=1) == wide["y"][test]
        table = np.zeros((int(cluster.max()) + 1, 2, 7))
        valid = groups >= 0
        values = np.column_stack([np.ones(len(test)), observed, np.where(observed, target, 0),
                                  np.where(observed, target ** 2, 0),
                                  np.where(observed, error[0], 0), np.where(observed, error[1], 0), correct])
        np.add.at(table, (cluster[valid], groups[valid]), values[valid])
        sums.append(table)
        errors.append(error)
        fits.append({"seed": seed, "full_checkpoint_sha256": sha256(path), **fit})
    stats = np.stack(sums)
    full, single, action = summarize(stats.sum(axis=(0, 1)))
    draws, requested = matched_reference(groups, cluster, observed, np.mean(errors, axis=0))
    deciles = np.quantile(draws, [0.025, 0.5, 0.975], axis=0)
    endpoints = intervals(stats)
    strata = []
    for i, name in enumerate(GROUPS):
        target_values = target[observed & (groups == i)]
        strata.append(dict(group=name, origins=int((groups == i).sum()),
                           players=len(np.unique(cluster[groups == i])),
                           risk_labels=len(target_values), risk_labeled_players=len(np.unique(cluster[observed & (groups == i)])),
                           target_mean=float(target_values.mean()), target_sd=float(target_values.std(ddof=1)),
                           full_rmse=float(full[i]), risk_only_rmse=float(single[i]), full_action_accuracy=float(action[i])))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive = OUTPUT / f"{PREFIX}_cluster_stats.npz"
    np.savez_compressed(archive, stats=stats, draws=draws)
    report = dict(data_version_id=unified.DATA_VERSION["data_version_id"], canonical_fingerprints=fingerprints,
                  heldout_fingerprint=ibd.frame_fingerprint(held), eligible_player_offset=OFFSET,
                  max_requested_players=PLAYERS, heldout_per_action_cap=HELDOUT_PER_ACTION,
                  heldout_players=len(players), thresholds_minutes=THRESHOLD,
                  minimum_100_risk_labels_each_stratum=bool(min(support) >= 100),
                  coverage_adaptation="The origin cap was increased four-fold on the same player block after a label-support-only failure; no model results were scored before the change.",
                  heldout_origins=len(held), missing_playtime=int((groups < 0).sum()), player_overlap=overlap,
                  target_scaling=bundle.diagnostics["governance_target_scaling"],
                  target_scope="Locked public-data four-transition risk proxy; not private historical risk or clinical risk.",
                  fit_scope="Full replays locked checkpoints; independent G is validation-selected on the same locked training block. External block is not used to fit or select.",
                  fixed_but_not_preregistered=True, strata=strata, intervals=endpoints,
                  simultaneous_confidence=0.95, action_equivalence_margin=0.01,
                  action_equivalence_established=endpoints[-1]["lower"] > -0.01 and endpoints[-1]["upper"] < 0.01,
                  reference=dict(draws=DRAWS, rng_seed=SEED + 1, matched_players=len(requested),
                                 matched_risk_labels=int(requested.sum()), quantiles=deciles.tolist(),
                                 full_upper_tail_fraction=float(np.mean(draws[:, 0] >= full[1])),
                                 risk_only_upper_tail_fraction=float(np.mean(draws[:, 1] >= single[1])),
                                 scope="Descriptive fixed-threshold reference, not an original selection-adjusted p-value."),
                  bootstrap_seed=SEED, bootstrap_draws=DRAWS, fits=fits,
                  anonymous_archive_sha256=sha256(archive))
    (OUTPUT / f"{PREFIX}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("strata", "intervals", "reference")}, indent=2), flush=True)


def verify(directory: Path) -> None:
    report = json.loads((directory / f"{PREFIX}.json").read_text(encoding="utf-8"))
    archive = directory / f"{PREFIX}_cluster_stats.npz"
    if sha256(archive) != report["anonymous_archive_sha256"]:
        raise ValueError("Anonymous subgroup archive checksum does not match.")
    with np.load(archive, allow_pickle=False) as saved:
        stats, draws = saved["stats"], saved["draws"]
        full, single, action = summarize(stats.sum(axis=(0, 1)))
        moments = stats[0].sum(axis=0)
        for group, row in enumerate(report["strata"]):
            origins, size, total, square = moments[group, :4]
            expected = [origins, size, (stats[0, :, group, 0] > 0).sum(), (stats[0, :, group, 1] > 0).sum(),
                        total / size, np.sqrt((square - total**2 / size) / (size - 1)),
                        full[group], single[group], action[group]]
            keys = ("origins", "risk_labels", "players", "risk_labeled_players", "target_mean", "target_sd",
                    "full_rmse", "risk_only_rmse", "full_action_accuracy")
            np.testing.assert_allclose(expected, [row[key] for key in keys], atol=1e-10)
        for row, expected in zip(intervals(stats), report["intervals"], strict=True):
            if row["endpoint"] != expected["endpoint"]:
                raise AssertionError("Mismatched endpoint.")
            np.testing.assert_allclose([row[k] for k in ("estimate", "lower", "upper")],
                                       [expected[k] for k in ("estimate", "lower", "upper")], atol=1e-10)
        np.testing.assert_allclose(np.quantile(draws, [0.025, 0.5, 0.975], axis=0), report["reference"]["quantiles"])
        np.testing.assert_allclose(np.mean(draws >= [full[1], single[1]], axis=0),
                                   [report["reference"][key] for key in ("full_upper_tail_fraction", "risk_only_upper_tail_fraction")])
    print("[audit] Anonymous subgroup intervals and matched-reference quantiles verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--verify-records", type=Path)
    args = parser.parse_args()
    if args.verify_records:
        verify(args.verify_records)
    else:
        run(args.device)
