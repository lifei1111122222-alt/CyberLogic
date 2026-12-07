"""Subject-disjoint future-interface test from the UCI HAPT raw streams."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "revision_validation"
DOI = "https://doi.org/10.24432/C54G7M"
ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/341/smartphone%2Bbased%2Brecognition%2Bof%2Bhuman%2Bactivities%2Band%2Bpostural%2Btransitions.zip"
WINDOW, HISTORY, CLASSES = 128, 8, 12
SEEDS = (3035, 4044, 5053, 6062, 7071, 8080, 9089, 10098, 11107, 12116)
EPOCHS, PATIENCE, BATCH = 32, 6, 256
METRICS = ("action_macro_f1", "orientation_macro_f1", "state_nrmse", "owm_nrmse",
           "owm_transition_brier", "risk_brier", "risk_auroc", "risk_auprc")
MODELS = ("persistence_and_training_prior", "shared", "independent")


def read_raw(archive: ZipFile) -> tuple[np.ndarray, ...]:
    names = {PurePosixPath(name).name: name for name in archive.namelist()
             if "rawdata" in name.replace("-", "").replace("_", "").lower()}
    if "labels.txt" not in names:
        nested = [name for name in archive.namelist() if name.lower().endswith(".zip")]
        if len(nested) != 1:
            raise ValueError("HAPT raw data not found in official archive.")
        with ZipFile(io.BytesIO(archive.read(nested[0]))) as inner:
            return read_raw(inner)

    def read(name: str, dtype):
        return np.loadtxt(io.BytesIO(archive.read(names[name])), dtype=dtype)

    labels = read("labels.txt", int)
    subsets = []
    for name in sorted(names):
        match = re.fullmatch(r"acc_exp(\d+)_user(\d+)\.txt", name)
        if not match:
            continue
        experiment, subject = map(int, match.groups())
        acceleration, rotation = read(name, np.float32), read(name.replace("acc_", "gyro_"), np.float32)
        if acceleration.shape != rotation.shape or acceleration.shape[1] != 3:
            raise AssertionError(f"Unaligned raw sensors in experiment {experiment}.")
        n = len(acceleration) // WINDOW
        if n < HISTORY + 5:
            continue
        x = np.concatenate((acceleration, rotation), axis=1)[:n * WINDOW].reshape(n, WINDOW, 6)
        annotation = np.zeros(len(acceleration), dtype=np.int32)
        for _, _, activity, start, end in labels[(labels[:, 0] == experiment) & (labels[:, 1] == subject)]:
            if start < 1 or end < start or end > len(annotation):
                raise ValueError("HAPT source interval outside its raw recording.")
            annotation[start - 1:end] = activity
        annotation = annotation[:n * WINDOW].reshape(n, WINDOW)
        counts = np.stack([(annotation == i).sum(axis=1) for i in range(1, CLASSES + 1)], axis=1)
        annotated = counts.sum(axis=1) >= WINDOW // 2
        dominant = counts.argmax(axis=1)
        transition = (annotation > 6).any(axis=1)
        means = x.mean(axis=1)
        variances = x.var(axis=1)
        features = np.concatenate((means, np.sqrt(variances), np.ptp(x, axis=1)), axis=1)
        state = np.linalg.norm(x[:, :, :3], axis=2).mean(axis=1)
        world = np.column_stack([means[:, 3:], variances[:, 3:]])
        origins = np.arange(HISTORY - 1, n - 5)
        origins = origins[np.stack([annotated[origins + j] for j in range(6)], axis=1).all(axis=1)]
        horizon = origins[:, None] + np.arange(2, 6)
        orientation = np.stack([(dominant[horizon] == j).sum(axis=1) for j in range(CLASSES)], axis=1).argmax(axis=1)
        features = features[origins[:, None] - np.arange(HISTORY - 1, -1, -1)].reshape(len(origins), HISTORY * 18)
        future = np.column_stack([dominant[origins + 1], orientation, state[origins + 1], world[origins + 1],
                                  transition[origins + 1], transition[horizon[:, :3]].any(axis=1)])
        reference = np.column_stack([dominant[origins], dominant[origins], state[origins], world[origins],
                                     np.zeros((len(origins), 2))])
        subsets.append((features, future, reference, np.full(len(origins), subject)))
    if not subsets:
        raise ValueError("No eligible chronological activity windows.")
    return tuple(np.concatenate(parts) for parts in zip(*subsets, strict=True))


def new_model(width: int) -> nn.Module:
    return nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.1),
                         nn.Linear(96, 96), nn.GELU(), nn.Linear(96, 2 * CLASSES + 9))


def task_losses(out: torch.Tensor, actual: torch.Tensor, weight: list[torch.Tensor]) -> torch.Tensor:
    d, i, b, world, binary_owm, risk = torch.split(out, [CLASSES, CLASSES, 1, 6, 1, 1], dim=1)
    return torch.stack([F.cross_entropy(d, actual[:, 0].long(), weight=weight[0]),
                        F.cross_entropy(i, actual[:, 1].long(), weight=weight[1]),
                        F.mse_loss(b[:, 0], actual[:, 2]),
                        F.mse_loss(world, actual[:, 3:9]) + F.binary_cross_entropy_with_logits(binary_owm[:, 0], actual[:, 9]),
                        F.binary_cross_entropy_with_logits(risk[:, 0], actual[:, 10])])


def fit_model(x, y, train, valid, weights, seed, task) -> tuple[nn.Module, int]:
    torch.manual_seed(seed)
    net = new_model(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for idx in np.array_split(rng.permutation(train), int(np.ceil(len(train) / BATCH))):
            optimizer.zero_grad(set_to_none=True)
            losses = task_losses(net(x[idx]), y[idx], weights)
            (losses.mean() if task is None else losses[task]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            losses = task_losses(net(x[valid]), y[valid], weights)
            score = float(losses.mean() if task is None else losses[task])
        if score < best - 1e-8:
            best, best_epoch = score, epoch
            best_state = {name: value.detach().clone() for name, value in net.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    net.load_state_dict(best_state)
    return net, best_epoch


def decode(pred: np.ndarray) -> np.ndarray:
    return np.column_stack([pred[:, :CLASSES].argmax(axis=1), pred[:, CLASSES:2 * CLASSES].argmax(axis=1),
                            pred[:, 2 * CLASSES:2 * CLASSES + 7],
                            1 / (1 + np.exp(-np.clip(pred[:, -2:], -50, 50)))])


def confusion(truth: np.ndarray, predict: np.ndarray) -> np.ndarray:
    return np.bincount(truth.astype(int) * CLASSES + predict.astype(int), minlength=CLASSES**2).reshape(CLASSES, CLASSES)


def macro_f1(matrix: np.ndarray) -> np.ndarray:
    total = matrix.sum(axis=-1) + matrix.sum(axis=-2)
    return np.mean(2 * np.diagonal(matrix, axis1=-2, axis2=-1) / np.maximum(total, 1), axis=-1)


def metrics(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.array([macro_f1(confusion(y[:, 0], p[:, 0])), macro_f1(confusion(y[:, 1], p[:, 1])),
                     np.sqrt(np.mean((p[:, 2] - y[:, 2])**2)),
                     np.sqrt(np.mean((p[:, 3:9] - y[:, 3:9])**2, axis=0)).mean(),
                     np.mean((p[:, 9] - y[:, 9])**2), np.mean((p[:, 10] - y[:, 10])**2),
                     roc_auc_score(y[:, 10], p[:, 10]), average_precision_score(y[:, 10], p[:, 10])])


def results(truth: np.ndarray, pred: np.ndarray, subject: np.ndarray) -> dict:
    pooled = {name: dict(zip(METRICS, np.mean([metrics(truth, s) for s in pred[:, i]], axis=0).tolist()))
              for i, name in enumerate(MODELS)}
    groups = [subject == value for value in np.unique(subject)]
    matrix = np.array([[[confusion(truth[g, 0], p[g, 0]) for g in groups] for p in models[1:]] for models in pred])
    brier = np.array([[[(np.square(truth[g, 10] - p[g, 10])).sum() for g in groups] for p in models[1:]] for models in pred])
    n_s, n_g = len(matrix), len(groups)
    counts = np.array([g.sum() for g in groups])
    rng = np.random.default_rng(77931)
    sw = rng.multinomial(n_s, np.ones(n_s) / n_s, 10_000)
    gw = rng.multinomial(n_g, np.ones(n_g) / n_g, 10_000)
    f1 = macro_f1(np.einsum("bs,bg,smgij->bmij", sw, gw, matrix, optimize=True))
    mse = np.einsum("bs,bg,smg->bm", sw, gw, brier, optimize=True) / (n_s * (gw @ counts)[:, None])
    intervals = dict(action_macro_f1=np.quantile(f1[:, 0] - f1[:, 1], [0.0125, 0.9875]).tolist(),
                     risk_brier=np.quantile(mse[:, 0] - mse[:, 1], [0.0125, 0.9875]).tolist())
    return dict(pooled_metrics=pooled, shared_minus_independent_simultaneous_intervals=intervals,
                risk_event_prevalence=float(truth[:, 10].mean()), owm_transition_prevalence=float(truth[:, 9].mean()))


def run(archive: Path) -> None:
    torch.set_num_threads(1)
    with ZipFile(archive) as file:
        x, y, base, subject = read_raw(file)
    people = np.unique(subject)
    assert len(people) == 30
    membership = np.array_split(np.random.default_rng(69399).permutation(people), 5)
    pred = np.empty((len(SEEDS), len(MODELS), len(x), y.shape[1]))
    truth = np.empty_like(y)
    folds = []
    partition = np.full(len(x), -1, dtype=np.int8)
    for k, test_people in enumerate(membership):
        print(f"[hapt] subject fold {k + 1}/5", flush=True)
        test = np.flatnonzero(np.isin(subject, test_people))
        valid = np.flatnonzero(np.isin(subject, membership[(k + 1) % 5]))
        train = np.flatnonzero(~np.isin(subject, np.r_[test_people, membership[(k + 1) % 5]]))
        partition[test] = k
        std = np.maximum(x[train].std(axis=0), 1e-8)
        xt = torch.tensor((x - x[train].mean(axis=0)) / std, dtype=torch.float32)
        mean, s = y[train, 2:9].mean(axis=0), np.maximum(y[train, 2:9].std(axis=0), 1e-8)
        yt = y.copy()
        yt[:, 2:9] = (y[:, 2:9] - mean) / s
        truth[test] = yt[test]
        yt = torch.tensor(yt, dtype=torch.float32)
        reference = base[test].copy()
        reference[:, 2:9] = (reference[:, 2:9] - mean) / s
        reference[:, 9:11] = y[train, 9:11].mean(axis=0)
        weights = [torch.tensor(np.sqrt(len(train) / np.maximum(np.bincount(y[train, i].astype(int), minlength=CLASSES), 1)), dtype=torch.float32) for i in range(2)]
        ranges = [slice(0, CLASSES), slice(CLASSES, 2 * CLASSES), slice(2 * CLASSES, 2 * CLASSES + 1),
                  slice(2 * CLASSES + 1, 2 * CLASSES + 8), slice(-1, None)]
        epochs = []
        for j, seed in enumerate(SEEDS):
            shared, shared_epoch = fit_model(xt, yt, train, valid, weights, seed, None)
            isolated = []
            pred[j, 0, test] = reference
            with torch.no_grad():
                pred[j, 1, test] = decode(shared(xt[test]).numpy())
            independent = np.zeros((len(test), 2 * CLASSES + 9), dtype=np.float32)
            for task, section in enumerate(ranges):
                model, epoch = fit_model(xt, yt, train, valid, weights, seed, task)
                with torch.no_grad():
                    independent[:, section] = model(xt[test]).numpy()[:, section]
                isolated.append(epoch)
            pred[j, 2, test] = decode(independent)
            epochs.append(dict(seed=seed, shared=shared_epoch, independent=isolated))
        folds.append(dict(fold=k + 1, train_subjects=18, validation_subjects=6, test_subjects=6,
                          origins=[len(train), len(valid), len(test)], best_epochs=epochs))
    if (partition < 0).any() or not np.isfinite(pred).all():
        raise AssertionError("Missing outer-fold predictions.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = OUTPUT / "hapt_sensor_validation_predictions.npz"
    np.savez_compressed(out, truth=truth, pred=pred, subject=np.searchsorted(people, subject), fold=partition)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = dict(scope="Independent new refit from raw public HAPT; not a reconstruction of the historical table.",
                  source=DOI, source_url=ARCHIVE_URL, archive_sha256=digest(archive), license="CC BY 4.0",
                  sample_rate_hz=50, window_samples=WINDOW, observed_windows=HISTORY, features_per_window=18,
                  eligible_origin_condition="Every window t through t+5 has at least 64 annotated samples; no file boundary crossed.",
                  origins=len(x), subjects=len(people), partitions=folds, seeds=SEEDS, epochs=EPOCHS,
                  patience=PATIENCE, batch_size=BATCH, parameters_per_network=sum(p.numel() for p in new_model(x.shape[1]).parameters()),
                  objective_selection="Fixed hyperparameters; one rotating subject fold for validation; shared uses five-task mean; each isolated fit uses its own objective.",
                  predictions_sha256=digest(out), **results(truth, pred, subject))
    (OUTPUT / "hapt_sensor_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["pooled_metrics"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/raw/hapt_data.zip")
    parser.add_argument("--verify-records", type=Path)
    args = parser.parse_args()
    if args.verify_records:
        record = json.loads((args.verify_records / "hapt_sensor_validation.json").read_text(encoding="utf-8"))
        archive = args.verify_records / "hapt_sensor_validation_predictions.npz"
        if hashlib.sha256(archive.read_bytes()).hexdigest() != record["predictions_sha256"]:
            raise ValueError("HAPT prediction archive checksum mismatch.")
        with np.load(archive, allow_pickle=False) as data:
            for key, actual in results(data["truth"], data["pred"], data["subject"]).items():
                if actual != record[key]:
                    raise AssertionError(f"HAPT recomputation failed for {key}.")
        print("[audit] HAPT metrics and paired subject/seed intervals reproduced.")
    else:
        run(args.archive)
