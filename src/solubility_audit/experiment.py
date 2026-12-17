"""Run the locked ESOL comparison without using calibration or test data for training."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from rdkit import Chem, DataStructs
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits
from . import graph
from .models import MODELS, SEEDS, WIDTHS, EPOCHS, fit_tabular
from .conformal import conformal_radius
from .features import featurize, scaffold, DESCRIPTOR_NAMES
from .data import download, clean_frame, sha256, SOURCE_URL

ROTATION = (0, 2, 1, 3, 4)
DESIGNS = ("similarity", "random", "scaffold")
EXPECTED = "ffa7b6a1906f9ba2cda35979738e8e30950f079bf15b0fa65e37ef0d332bd84d"


def check_manifest(path, frame, groups):
    if sha256(path) != EXPECTED:
        raise ValueError("Assignments differ from the approved manifest")
    folds = pd.read_csv(path)
    if not folds.molecule_id.equals(frame.molecule_id):
        raise ValueError("Molecule IDs or ordering changed")
    for design in DESIGNS:
        values = folds[design]
        if set(values) != set(ROTATION):
            raise ValueError("Incomplete folds")
        for key in (groups[design], groups["random"]):
            if values.groupby(key).nunique().max() > 1:
                raise ValueError("Cross-fold identity or group")
    return folds


def partition(folds, design, fold):
    """Rotate the designated whole test and calibration folds."""
    values = folds[design].to_numpy()
    calibration = ROTATION[(ROTATION.index(fold) + 1) % 5]
    return (np.flatnonzero(~np.isin(values, [fold, calibration])),
            np.flatnonzero(values == calibration), np.flatnonzero(values == fold))


def masked_target(y, train, control, seed, fold):
    """Shuffle only the training labels for a negative control."""
    labels = np.full(len(y), np.nan)
    labels[train] = y[train]
    if control:
        rng = np.random.default_rng([2026, seed, fold])
        labels[train] = rng.permutation(labels[train])
    return labels


def one_fit(model, seed, control, design, fold, data, fold_data):
    """Return per-fit metrics and out-of-fold rows, never a pickled estimator."""
    train, cal, test, similarity = fold_data
    frame, features, hybrid, graphs, groups = data
    y = frame.y.to_numpy()
    labels = masked_target(y, train, control, seed, fold)
    elapsed = time.perf_counter()
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if model == "gnn":
            pred, info = graph.fit_graph(graphs, labels, train, seed)
        else:
            pred, info = fit_tabular(model, features, hybrid, labels, train, seed)
    elapsed = time.perf_counter() - elapsed
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    q = conformal_radius(y[cal] - pred[cal])
    error = pred[test] - y[test]
    lower, upper = pred[test] - q, pred[test] + q
    key = dict(design=design, fold=fold, seed=seed, model=model, control=control)
    metrics = dict(**key, n_train=len(train), n_cal=len(cal), n_test=len(test),
                   rmse=np.sqrt(np.mean(error ** 2)), mae=np.mean(np.abs(error)),
                   coverage=np.mean((lower <= y[test]) & (y[test] <= upper)), width=2*q,
                   train_rmse=np.sqrt(np.mean((pred[train]-labels[train])**2)),
                   seconds=elapsed)
    metrics.update({k: info[k] for k in ("model_bytes","n_parameters","epochs","mean_depth",
                                         "mean_leaves","candidates") if k in info})
    rows = frame.iloc[test][["molecule_id","compound_id","canonical_smiles"]].copy()
    for k, v in key.items():
        rows[k] = v
    rows["y_true"], rows["y_pred"] = y[test], pred[test]
    rows["lower"], rows["upper"] = lower, upper
    rows["similarity"] = similarity
    rows["group_id"] = groups[design][test]
    rows["scaffold"] = groups["scaffold"][test]
    return metrics, rows


def prepare(source, manifest, out):
    """Derive groups from structures, then verify exact alignment and separation."""
    raw = pd.read_csv(download(source))
    frame, duplicates = clean_frame(raw)
    folder = out/"private"
    folder.mkdir(exist_ok=True, parents=True)
    frame.to_csv(folder/"cleaned_molecules.csv", index=False)
    duplicates.to_csv(folder/"duplicate_audit.csv", index=False)
    smiles = frame.canonical_smiles.tolist()
    x, bits, fps = featurize(smiles)
    matrix = np.asarray([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    _, component = connected_components(matrix >= .50, directed=False)
    groups = {"similarity": component,
              "random": np.asarray([Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False)
                                     for s in smiles]),
              "scaffold": np.asarray([scaffold(s) for s in smiles])}
    folds = check_manifest(manifest, frame, groups)
    data = frame, x, np.column_stack([x,bits]), graph.make_graphs(smiles), groups
    split_data = {}
    for design in DESIGNS:
        for fold in ROTATION:
            train, cal, test = partition(folds, design, fold)
            similarity = matrix[np.ix_(test, train)].max(axis=1)
            if design == "similarity" and similarity.max() >= .50:
                raise ValueError("Unexpected close neighbor in primary test")
            split_data[design,fold] = (train, cal, test, similarity)
    return data, split_data


def schedule():
    # Spread graph fits through the worker pool. No model uses the result of another.
    for design in DESIGNS:
        for fold in ROTATION:
            for model in reversed(MODELS):
                for seed in ((0,) if model in ("mean","ridge") else SEEDS):
                    yield model, seed, 0, design, fold
            if design == "similarity":
                for seed in SEEDS:
                    yield "mlp_large", seed, 1, design, fold


def run(source, manifest, out, workers):
    start = time.perf_counter()
    data, splits = prepare(source, manifest, out)
    tasks = list(schedule())
    print(f"Validated {len(data[0])} molecules, {len(splits)} split rotations, {len(tasks)} fits.",flush=True)
    jobs = (delayed(one_fit)(*task, data, splits[task[-2:]]) for task in tasks)
    result = Parallel(n_jobs=workers, backend="loky", verbose=10, batch_size=1)(jobs)
    fits, rows = zip(*result)
    fit_table = pd.DataFrame(fits)
    all_rows = pd.concat(rows, ignore_index=True)
    fit_table.to_csv(out/"fits.csv",index=False)
    all_rows.to_csv(out/"private/predictions.csv",index=False)
    packages = ("rdkit","numpy","scipy","scikit-learn","pandas","torch","joblib","matplotlib")
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
                  source=SOURCE_URL, source_sha256=sha256(source), assignment_hash=sha256(manifest),
                  versions={p:metadata.version(p) for p in packages}, python=platform.python_version(),
                  workers=workers, tasks=len(tasks), rows=len(all_rows), unique_structures=len(data[0]),
                  raw_rows=int(data[0].source_count.sum()), duplicate_groups=int((data[0].source_count>1).sum()),
                  conflicting_groups=int((data[0].target_range>0).sum()),
                  models=MODELS, seeds=SEEDS, rotation=ROTATION, descriptor_names=DESCRIPTOR_NAMES,
                  widths=WIDTHS, descriptor_epochs=EPOCHS, graph_epochs=graph.EPOCHS,
                  architecture_selection="fixed before scoring, no tuning", alpha=.1,
                  seconds=round(time.perf_counter()-start,3))
    (out/"provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"Completed {len(fits)} fits in {report['seconds']} seconds.",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--output",type=Path,default=Path("results"))
    parser.add_argument("--source",type=Path,default=Path("data/raw/delaney-processed.csv"))
    parser.add_argument("--manifest",type=Path,default=Path("protocol/candidate_folds.csv"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.source, args.manifest, args.output, args.workers)


if __name__ == "__main__":
    main()
