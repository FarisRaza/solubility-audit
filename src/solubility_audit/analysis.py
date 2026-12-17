"""Prespecified OOF evaluation for Solubility Audit (no fitting or model selection).

Run ``python -m solubility_audit.analysis OUTPUT_DIRECTORY`` after all fits finish.
Positive gains always mean reference RMSE minus comparison RMSE. Bootstrap
intervals are descriptive, conditional on fitted OOF predictions, and do not
include refitting uncertainty or independent replication of training folds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DESIGNS = ("similarity", "random", "scaffold")
MODELS = ("mean", "ridge", "rf_shallow", "rf_deep", "rf_hybrid", "mlp_small", "mlp_large", "gnn")
SEEDS = (11, 22, 33)
METRICS = ("rmse", "mae", "coverage", "width")
PAIRS = (("mlp_small", "mlp_large"), ("rf_shallow", "rf_deep"),
         ("rf_deep", "rf_hybrid"), ("mlp_large", "gnn"), ("rf_hybrid", "gnn"))
KEY = ["design", "fold", "seed", "model", "control"]


def _metrics(frame: pd.DataFrame, group_weighted: bool = False) -> dict:
    values = pd.DataFrame({
        "mse": (frame.y_pred - frame.y_true) ** 2,
        "mae": abs(frame.y_pred - frame.y_true),
        "coverage": ((frame.lower <= frame.y_true) & (frame.y_true <= frame.upper)).astype(float),
        "width": frame.upper - frame.lower,
        "group_id": frame.group_id,
    })
    if group_weighted:
        values = values.groupby("group_id", sort=False)[["mse", "mae", "coverage", "width"]].mean()
    means = values[["mse", "mae", "coverage", "width"]].mean()
    return {"rmse": float(np.sqrt(means.mse)), "mae": float(means.mae),
            "coverage": float(means.coverage), "width": float(means.width)}


def _table(frame: pd.DataFrame, by: list[str], group_weighted: bool = False) -> pd.DataFrame:
    rows = []
    for key, subset in frame.groupby(by, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(by, key), **_metrics(subset, group_weighted),
                         n_molecules=len(subset), n_groups=subset.group_id.nunique()))
    return pd.DataFrame(rows)


def _average_seeds(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Average metrics AFTER pooling all OOF rows within each seed."""
    result = table.groupby(by, sort=True, as_index=False)[list(METRICS)].mean()
    for metric in METRICS:
        spread = table.groupby(by, sort=True)[metric].std(ddof=1).fillna(0).reset_index(name=f"{metric}_seed_sd")
        result = result.merge(spread, on=by, validate="one_to_one")
    counts = table.groupby(by, sort=True).agg(n_seeds=("seed", "nunique"),
                    n_molecules=("n_molecules", "first"), n_groups=("n_groups", "first")).reset_index()
    return result.merge(counts, on=by, validate="one_to_one")


def _comparisons(table: pd.DataFrame, strata: list[str]) -> pd.DataFrame:
    rows = []
    for keys, subset in table.groupby(strata, sort=True, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for reference, comparison in PAIRS:
            left, right = subset[subset.model == reference], subset[subset.model == comparison]
            paired = left.merge(right, on="seed", suffixes=("_reference", "_comparison"), validate="one_to_one")
            for _, row in paired.iterrows():
                record = dict(zip(strata, keys), reference=reference, comparison=comparison, seed=int(row.seed))
                for metric in METRICS:
                    record[f"{metric}_gain"] = float(row[f"{metric}_reference"] - row[f"{metric}_comparison"])
                rows.append(record)
    return pd.DataFrame(rows)


def _validate(pred: pd.DataFrame, fits: pd.DataFrame) -> dict:
    required = set(KEY + ["molecule_id", "compound_id", "canonical_smiles", "y_true", "y_pred", "lower", "upper", "similarity", "group_id", "scaffold"])
    if missing := required - set(pred.columns):
        raise ValueError(f"Predictions missing columns: {sorted(missing)}")
    if missing := set(KEY + ["n_train", "n_cal", "n_test", *METRICS, "seconds", "model_bytes"]) - set(fits.columns):
        raise ValueError(f"Fit table missing columns: {sorted(missing)}")
    for frame in (pred, fits):
        for col in ("fold", "seed", "control"):
            frame[col] = pd.to_numeric(frame[col], errors="raise")
            if not np.equal(frame[col], np.floor(frame[col])).all():
                raise ValueError(f"{col} must be integer-valued")
            frame[col] = frame[col].astype(int)
    for col in ("y_true", "y_pred", "lower", "upper", "similarity"):
        pred[col] = pd.to_numeric(pred[col], errors="raise")
    if not np.isfinite(pred[["y_true", "y_pred", "similarity"]].to_numpy()).all():
        raise ValueError("Targets, predictions and similarities must be finite")
    if pred[["lower", "upper"]].isna().any().any() or (pred.lower > pred.upper).any():
        raise ValueError("Invalid prediction interval")
    if not pred.similarity.between(0, 1).all():
        raise ValueError("Similarity must lie in [0,1]")
    if pred.duplicated(KEY + ["molecule_id"]).any() or fits.duplicated(KEY).any():
        raise ValueError("Duplicate prediction or fit keys")
    expected = {(d, f, s, m, 0) for d in DESIGNS for f in range(5) for m in MODELS
                for s in ((0,) if m in ("mean", "ridge") else SEEDS)}
    expected |= {("similarity", f, s, "mlp_large", 1) for f in range(5) for s in SEEDS}
    for name, frame in (("predictions", pred), ("fits", fits)):
        observed = set(frame[KEY].itertuples(index=False, name=None))
        if observed != expected:
            raise ValueError(f"Incomplete/unexpected {name} grid: missing={sorted(expected-observed)}, extra={sorted(observed-expected)}")
    if (pred.molecule_id == "").any() or (pred.canonical_smiles == "").any():
        raise ValueError("Missing molecule identity")
    if (pred.groupby("molecule_id").y_true.nunique() != 1).any():
        raise ValueError("Targets differ across predictions for a molecule")
    if (pred.groupby("molecule_id").canonical_smiles.nunique() != 1).any():
        raise ValueError("Canonical identities differ across fits")
    identities = pred[["molecule_id", "canonical_smiles"]].drop_duplicates()
    if identities.canonical_smiles.duplicated().any():
        raise ValueError("Canonical structure has more than one molecule ID")
    base_ids = set(pred.molecule_id)
    for key, frame in pred.groupby(["design", "model", "seed", "control"]):
        if frame.molecule_id.duplicated().any() or set(frame.molecule_id) != base_ids:
            raise ValueError(f"Each molecule must be predicted exactly once OOF: {key}")
    for design, frame in pred.groupby("design"):
        if (frame.groupby("molecule_id").fold.nunique() != 1).any():
            raise ValueError(f"Mismatched folds across models: {design}")
        if (frame.groupby("molecule_id").group_id.nunique() != 1).any():
            raise ValueError(f"Mismatched group definitions: {design}")
        if (frame.groupby("group_id").fold.nunique() != 1).any():
            raise ValueError(f"Group crosses OOF folds: {design}")
    if not (pred.loc[pred.design == "similarity", "similarity"] < 0.5).all():
        raise ValueError("Similarity-separated test contains similarity >= 0.50")
    return {"n_molecules": len(base_ids), "n_prediction_rows": len(pred), "n_fits": len(fits),
            "canonical_identity_unique": True, "one_oof_prediction_per_molecule_per_seed": True,
            "groups_do_not_cross_folds": True,
            "scope": "Verifies supplied OOF records; training/calibration identity separation also requires split-generation audit."}


def component_bootstrap(pred: pd.DataFrame, repeats: int = 2000, seed: int = 2026) -> dict:
    """Resample whole groups, paired across models AND initializations.

    The statistic is mean_seed(sqrt(sum SSE_small / n) -
    sqrt(sum SSE_large / n)). This is not RMSE of seed-averaged predictions.
    A repeated component repeats all its molecules. Group sizes therefore
    determine the denominator in each molecule-weighted bootstrap replicate.
    """
    selected = pred[(pred.design == "similarity") & (pred.control == 0)
                    & pred.model.isin(["mlp_small", "mlp_large"])].copy()
    numeric_groups = pd.to_numeric(selected.group_id, errors="raise")
    if not np.equal(numeric_groups, np.floor(numeric_groups)).all():
        raise ValueError("Similarity component IDs must be integers")
    selected["numeric_group"] = numeric_groups.astype(int)
    groups = sorted(selected.numeric_group.unique())
    seeds = sorted(selected.seed.unique())
    group_counts = selected[(selected.seed == seeds[0]) & (selected.model == "mlp_small")].groupby("numeric_group").size().reindex(groups).to_numpy()
    sums = np.empty((2, len(seeds), len(groups)), dtype=float)
    for j, model in enumerate(("mlp_small", "mlp_large")):
        for k, initialization in enumerate(seeds):
            rows = selected[(selected.model == model) & (selected.seed == initialization)].copy()
            rows["squared_error"] = (rows.y_pred - rows.y_true) ** 2
            grouped = rows.groupby("numeric_group").squared_error.agg(["sum", "size"]).reindex(groups)
            if not np.array_equal(grouped["size"].to_numpy(), group_counts):
                raise ValueError("Unpaired component membership in bootstrap")
            sums[j, k] = grouped["sum"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(repeats, len(groups)))
    gains = np.empty(repeats)
    for start in range(0, repeats, 100):
        batch = draws[start:start + 100]
        denominator = group_counts[batch].sum(axis=1)
        rmses = np.sqrt(sums[:, :, batch].sum(axis=-1) / denominator[None, None, :])
        gains[start:start + len(batch)] = (rmses[0] - rmses[1]).mean(axis=0)
    point = (np.sqrt(sums[0].sum(axis=1) / group_counts.sum())
             - np.sqrt(sums[1].sum(axis=1) / group_counts.sum())).mean()
    low, high = np.quantile(gains, [0.025, 0.975], method="linear")
    return {"gain": float(point), "ci_low": float(low), "ci_high": float(high),
            "n_components": len(groups), "n_molecules": int(group_counts.sum()),
            "repeats": repeats, "seed": seed, "gains": gains}


def analyze(out: Path) -> dict:
    """Write aggregate tables and return the primary decision, never refitting."""
    out = Path(out)
    source, fit_source = out / "private/predictions.csv", out / "fits.csv"
    # Preserve both the runner's [ACYCLIC] marker and legacy empty scaffold strings.
    pred = pd.read_csv(source, keep_default_na=False, dtype={"molecule_id": str, "group_id": str, "scaffold": str})
    fits = pd.read_csv(fit_source)
    audit = _validate(pred, fits)
    real = pred[pred.control == 0]
    per_seed = _table(real, ["design", "model", "seed"])
    summary = _average_seeds(per_seed, ["design", "model"])
    per_fold = _table(real, ["design", "fold", "model", "seed"])
    pair_seed = _comparisons(per_seed, ["design"])
    pair_fold_seed = _comparisons(per_fold, ["design", "fold"])
    pair_fold = pair_fold_seed.groupby(["design", "fold", "reference", "comparison"], as_index=False)[[f"{m}_gain" for m in METRICS]].mean()
    recomputed = _table(pred, KEY).rename(columns={m: f"{m}_recomputed" for m in METRICS})
    fit_check = fits.merge(recomputed, on=KEY, validate="one_to_one")
    if not (fit_check.n_test == fit_check.n_molecules).all():
        raise ValueError("Fit n_test differs from prediction count")
    for metric in METRICS:
        fit_check[f"{metric}_delta"] = fit_check[f"{metric}_recomputed"] - fit_check[metric]
        if not np.allclose(fit_check[metric], fit_check[f"{metric}_recomputed"], rtol=1e-7, atol=1e-8):
            raise ValueError(f"Fit-level {metric} disagrees with supplied predictions")
    group_seed = _table(real, ["design", "model", "seed"], group_weighted=True)
    group_summary = _average_seeds(group_seed, ["design", "model"])
    unique_similarity = real[real.design == "similarity"][["molecule_id", "group_id"]].drop_duplicates()
    counts = unique_similarity.groupby("group_id").size()
    largest = sorted(counts[counts == counts.max()].index, key=int)[0]
    masks = {
        "similarity_drop_largest_component": (real.design == "similarity") & (real.group_id != largest),
        "scaffold_drop_acyclic": (real.design == "scaffold") & (~real.scaffold.isin(["", "[ACYCLIC]"])),
        "scaffold_drop_benzene": (real.design == "scaffold") & (real.scaffold != "c1ccccc1"),
        "scaffold_drop_both_large_scaffolds": (real.design == "scaffold") & ~real.scaffold.isin(["", "[ACYCLIC]", "c1ccccc1"]),
        "scaffold_acyclic_only": (real.design == "scaffold") & (real.scaffold.isin(["", "[ACYCLIC]"])),
        "scaffold_benzene_only": (real.design == "scaffold") & (real.scaffold == "c1ccccc1"),
    }
    sensitivity_seed = pd.concat([_table(real[mask], ["design", "model", "seed"]).assign(sensitivity=name)
                                    for name, mask in masks.items() if mask.any()], ignore_index=True)
    sensitivity = _average_seeds(sensitivity_seed, ["sensitivity", "design", "model"])
    sensitivity_pairs = _comparisons(sensitivity_seed, ["sensitivity", "design"])
    distribution_change = summary.merge(summary[summary.design == "random"][["model", *METRICS]], on="model", suffixes=("", "_random"))
    for metric in METRICS:
        distribution_change[f"{metric}_change_from_random"] = distribution_change[metric] - distribution_change[f"{metric}_random"]
    shuffle_seed = _table(pred[pred.design == "similarity"], ["design", "model", "control", "seed"])
    shuffle_summary = _average_seeds(shuffle_seed, ["design", "model", "control"])
    costs = fits.groupby(["design", "model", "control"]).agg(
        n_fits=("seconds", "size"), total_seconds=("seconds", "sum"), mean_seconds=("seconds", "mean"),
        median_seconds=("seconds", "median"), max_seconds=("seconds", "max"),
        mean_model_bytes=("model_bytes", "mean"), max_model_bytes=("model_bytes", "max"),
        min_n_train=("n_train", "min"), max_n_train=("n_train", "max"),
        min_n_cal=("n_cal", "min"), max_n_cal=("n_cal", "max"),
        min_n_test=("n_test", "min"), max_n_test=("n_test", "max")).reset_index()
    bins = real.copy()
    bins["similarity_bin"] = pd.cut(bins.similarity, [-0.000001, .25, .5, .75, 1],
                                    labels=["[0,0.25)", "[0.25,0.50)", "[0.50,0.75)", "[0.75,1]"], right=False)
    bins.loc[bins.similarity == 1, "similarity_bin"] = "[0.75,1]"
    bins["similarity_bin"] = bins.similarity_bin.astype(str)
    bin_seed = _table(bins, ["design", "model", "seed", "similarity_bin"])
    similarity_bins = _average_seeds(bin_seed, ["design", "model", "similarity_bin"])
    errors = real.copy()
    errors["absolute_error"] = abs(errors.y_pred - errors.y_true)
    errors["covered"] = (errors.lower <= errors.y_true) & (errors.y_true <= errors.upper)
    error_cases = errors.sort_values("absolute_error", ascending=False).groupby(["design", "model", "seed"], sort=False).head(10)
    boot = component_bootstrap(pred)
    primary_folds = pair_fold[(pair_fold.design == "similarity") & (pair_fold.reference == "mlp_small") & (pair_fold.comparison == "mlp_large")]
    favorable = int((primary_folds.rmse_gain > 0).sum())
    reaches = boot["gain"] >= .05
    excludes = boot["ci_low"] > 0
    convincing = bool(reaches and excludes and favorable >= 4)
    primary = {k: v for k, v in boot.items() if k != "gains"}
    primary.update({"comparison": "mlp_small minus mlp_large", "design": "similarity", "metric": "RMSE in log10 mol/L",
        "primary_gain": boot["gain"], "ci_95": [boot["ci_low"], boot["ci_high"]], "favorable_fold_count": favorable,
        "total_folds": 5, "useful_gain_threshold": .05, "reaches_useful_gain": bool(reaches),
        "interval_excludes_zero_favorably": bool(excludes), "convincing_improvement": convincing,
        "significance_decision": "convincing_benchmark_improvement" if convincing else "criterion_not_met",
        "decision_is_statistical_significance_test": False,
        "decision_rule": "gain >= 0.05, 95% paired component-bootstrap lower bound > 0, and >=4/5 favorable folds",
        "bootstrap_estimand": "Mean over matched seeds of paired molecule-weighted pooled-OOF RMSE differences",
        "bootstrap_method": "Percentile interval; numerically sorted whole similarity components; shared draws across seeds and models",
        "uncertainty_scope": "Descriptive conditional on fitted predictions; no refitting uncertainty; overlapping training folds are not independent replications",
        "largest_component_dropped_in_sensitivity": str(largest), "largest_component_size": int(counts.loc[largest])})
    tables = {"summary.csv": summary, "per_seed.csv": per_seed, "per_fold_seed.csv": per_fold,
        "paired_seed_gains.csv": pair_seed, "paired_fold_seed_gains.csv": pair_fold_seed,
        "paired_fold_gains.csv": pair_fold, "group_weighted.csv": group_summary, "group_weighted_seed.csv": group_seed,
        "group_weighted_paired_gains.csv": _comparisons(group_seed, ["design"]),
        "sensitivity.csv": sensitivity, "sensitivity_seed.csv": sensitivity_seed,
        "sensitivity_paired_gains.csv": sensitivity_pairs, "change_from_random.csv": distribution_change,
        "shuffle_control.csv": shuffle_summary, "runtime_and_size.csv": costs, "similarity_bins.csv": similarity_bins,
        "fit_metric_checks.csv": fit_check,
        "primary_bootstrap.csv": pd.DataFrame({"replicate": np.arange(2000), "rmse_gain": boot["gains"]})}
    # Compound identities remain with the private source; aggregate CSVs contain no SMILES.
    error_cases.to_csv(out / "private/largest_errors.csv", index=False)
    for name, table in tables.items():
        table.to_csv(out / name, index=False)
    audit.update({"predictions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "fits_sha256": hashlib.sha256(fit_source.read_bytes()).hexdigest(),
                  "fit_metrics_recomputed_match": True, "outputs": sorted(tables),
                  "zero_seed_sd_for_deterministic_models": "One deterministic seed, not a claim of zero sampling uncertainty",
                  "group_weighting": "Equal group weight on squared errors before square root; equal group weight for MAE, coverage, width"})
    (out / "primary.json").write_text(json.dumps(primary, indent=2, allow_nan=False) + "\n")
    (out / "analysis_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    return primary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.out), indent=2))
