"""Independently audit saved study outputs without importing training/scoring code.

Run from any directory after the full study and summary have completed:
    python scripts/verify_results.py
Only results/verification.json is written. This is an output-consistency audit,
not proof that fitted models never accessed test labels or that models are valid
outside this benchmark. No models are trained or deserialized here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ('random', 'scaffold', 'similarity')
SEEDS = (11, 22, 33)
MODELS = ('mean', 'ridge', 'rf_shallow', 'rf_deep', 'rf_hybrid',
          'mlp_small', 'mlp_large', 'gnn')
ROTATION = (0, 2, 1, 3, 4)
CALIBRATION = dict(zip(ROTATION, ROTATION[1:] + ROTATION[:1]))
FIT_KEY = ['design', 'fold', 'seed', 'model', 'control']
TARGET = 'measured log solubility in mols per litre'
SOURCE_SHA = '8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189'


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def close(actual, expected, message):
    if not np.allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                       atol=1e-10, rtol=1e-9, equal_nan=False):
        raise ValueError(f'{message}: stored and independently calculated values differ')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measured_metrics(frame):
    """Compute scores directly from saved predictions, without project helpers."""
    error = frame.y_true.to_numpy() - frame.y_pred.to_numpy()
    return {
        'rmse': float(np.sqrt(np.mean(error ** 2))),
        'mae': float(np.mean(np.abs(error))),
        'coverage': float(np.mean((frame.y_true >= frame.lower) & (frame.y_true <= frame.upper))),
        'width': float(np.mean(frame.upper - frame.lower)),
    }


def components(adjacency):
    """Independent graph traversal; labels follow the first member's row index."""
    labels = np.full(len(adjacency), -1, dtype=int)
    group = 0
    for start in range(len(labels)):
        if labels[start] != -1:
            continue
        labels[start] = group
        pending = [start]
        while pending:
            current = pending.pop()
            neighbors = np.flatnonzero(adjacency[current] & (labels == -1))
            labels[neighbors] = group
            pending.extend(neighbors.tolist())
        group += 1
    return labels


def reconstruct_data(raw_path):
    require(digest(raw_path) == SOURCE_SHA, 'Raw source checksum does not match pinned ESOL bytes')
    raw = pd.read_csv(raw_path)
    require(len(raw) == 1128, 'Expected 1,128 source records')
    mols = [Chem.MolFromSmiles(value) for value in raw['smiles']]
    require(all(m is not None and m.GetNumAtoms() for m in mols), 'Invalid source molecule')
    canonical = [Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) for m in mols]
    frame = pd.DataFrame({'canonical_smiles': canonical, 'y_true': raw[TARGET]})
    require(np.isfinite(frame.y_true).all(), 'Nonfinite source target')
    frame = frame.groupby('canonical_smiles', sort=True, as_index=False).y_true.median()
    frame.insert(0, 'molecule_id', [f'ESOL_{i:04d}' for i in range(len(frame))])
    require(len(frame) == 1117, 'Expected 1,117 canonical structures')
    mols = [Chem.MolFromSmiles(value) for value in frame.canonical_smiles]
    frame['connectivity'] = [Chem.MolToSmiles(m, isomericSmiles=False) for m in mols]
    frame['scaffold'] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                         or '[ACYCLIC]' for m in mols]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = [generator.GetFingerprint(m) for m in mols]
    similarity = np.array([DataStructs.BulkTanimotoSimilarity(fp, fingerprints)
                           for fp in fingerprints], dtype=float)
    close(similarity, similarity.T, 'Symmetric Tanimoto matrix')
    close(np.diag(similarity), np.ones(len(frame)), 'Self-similarity')
    frame['component'] = components(similarity >= 0.5)
    require(frame.component.nunique() == 442, 'Expected 442 similarity components')
    return frame, similarity


def expected_fits():
    result = set()
    for design in DESIGNS:
        for fold in range(5):
            for model in MODELS:
                for seed in ((0,) if model in ('mean', 'ridge') else SEEDS):
                    result.add((design, fold, seed, model, 0))
    result.update(('similarity', fold, seed, 'mlp_large', 1)
                  for fold in range(5) for seed in SEEDS)
    return result


def validate_groups(group_ids, keys, description):
    pairs = pd.DataFrame({'reported': group_ids.astype(str), 'expected': keys.astype(str)})
    require(pairs.groupby('reported').expected.nunique().max() == 1,
            f'{description}: reported group merges distinct expected groups')
    require(pairs.groupby('expected').reported.nunique().max() == 1,
            f'{description}: reported group splits an expected group')


def primary_estimate(predictions, data, bootstrap_draws=2000):
    """Molecule-weighted OOF RMSE difference; pair whole components across models."""
    chosen = predictions[(predictions.design == 'similarity') & (predictions.control == 0)
                         & predictions.model.isin(['mlp_small', 'mlp_large'])]
    truth = data.set_index('molecule_id').y_true
    cluster = data.set_index('molecule_id').component
    ids = data.molecule_id.tolist()
    losses = {}
    seed_effects = []
    for seed in SEEDS:
        frame = chosen[chosen.seed == seed].pivot(index='molecule_id', columns='model', values='y_pred').loc[ids]
        small = (truth.loc[ids].to_numpy() - frame.mlp_small.to_numpy()) ** 2
        large = (truth.loc[ids].to_numpy() - frame.mlp_large.to_numpy()) ** 2
        losses[seed] = (small, large)
        seed_effects.append({'seed': seed, 'small_rmse': float(np.sqrt(small.mean())),
                            'large_rmse': float(np.sqrt(large.mean())),
                            'difference': float(np.sqrt(small.mean()) - np.sqrt(large.mean())),
                            'mae_difference': float(np.sqrt(small).mean() - np.sqrt(large).mean())})
    point = float(np.mean([row['difference'] for row in seed_effects]))
    groups = cluster.loc[ids].to_numpy(dtype=int)
    count = np.bincount(groups)
    require(np.all(count > 0), 'Nonconsecutive component labels')
    draws = np.random.default_rng(2026).integers(0, len(count), size=(bootstrap_draws, len(count)))
    denominator = count[draws].sum(axis=1)
    draws_effects = []
    for seed in SEEDS:
        small, large = losses[seed]
        small_sum = np.bincount(groups, weights=small)
        large_sum = np.bincount(groups, weights=large)
        draws_effects.append(np.sqrt(small_sum[draws].sum(axis=1) / denominator)
                             - np.sqrt(large_sum[draws].sum(axis=1) / denominator))
    lower, upper = np.quantile(np.mean(draws_effects, axis=0), [0.025, 0.975])
    fold_effects = []
    for fold in range(5):
        local = chosen[chosen.fold == fold]
        diffs = []
        for seed in SEEDS:
            frame = local[local.seed == seed]
            diffs.append(measured_metrics(frame[frame.model == 'mlp_small'])['rmse']
                         - measured_metrics(frame[frame.model == 'mlp_large'])['rmse'])
        fold_effects.append({'fold': fold, 'difference_mean_over_seeds': float(np.mean(diffs))})
    positive_folds = sum(row['difference_mean_over_seeds'] > 0 for row in fold_effects)
    return {
        'comparison': 'mlp_small RMSE minus mlp_large RMSE; positive favors larger model',
        'design': 'similarity', 'point_estimate': point,
        'paired_component_bootstrap': {'draws': bootstrap_draws, 'rng_seed': 2026,
            'groups': int(len(count)), 'largest_group_molecules': int(count.max()),
            'largest_group_fraction': float(count.max()/count.sum()), 'percentile_interval_95': [float(lower), float(upper)],
            'definition': 'Resample whole components with replacement, pool squared errors per seed, '
                          'compute RMSE difference per seed, then average seed differences'},
        'per_seed': seed_effects, 'per_fold': fold_effects,
        'positive_folds': positive_folds, 'practical_threshold': 0.05,
        'decision_rule_met': bool(point >= 0.05 and lower > 0 and positive_folds >= 4),
        'limitation': 'Descriptive interval conditional on these fitted predictions. '
                      'Overlapping training folds and one dataset limit inference.',
    }


def verify(root=ROOT):
    root = Path(root)
    result = root / 'results'
    receipt = {'status': 'running', 'created_utc': datetime.now(timezone.utc).isoformat(),
               'verifier_sha256': digest(__file__), 'inputs': {}, 'checks': [], 'warnings': []}
    files = {'raw': root/'data/raw/delaney-processed.csv',
             'assignments': root/'protocol/candidate_folds.csv',
             'fold_provenance': root/'protocol/fold_provenance.json',
             'predictions': result/'private/predictions.csv',
             'fits': result/'fits.csv', 'summary': result/'summary.csv',
             'primary': result/'primary.json'}
    try:
        for name, path in files.items():
            require(path.is_file(), f'Missing input: {path}')
            receipt['inputs'][name] = {'relative_path': str(path.relative_to(root)),
                                     'sha256': digest(path), 'bytes': path.stat().st_size}
        provenance = json.loads(files['fold_provenance'].read_text())
        require(receipt['inputs']['assignments']['sha256'] == provenance['assignment_hash'],
                'Assignment manifest hash differs from frozen protocol')
        require(provenance['rotation'] == list(ROTATION), 'Calibration rotation differs from protocol')
        require(provenance['cutoff'] == 0.5, 'Similarity threshold differs from protocol')
        require(provenance['rdkit'] == rdBase.rdkitVersion, 'RDKit version differs from frozen fold generator')
        data, similarity = reconstruct_data(files['raw'])
        assignment = pd.read_csv(files['assignments']).set_index('molecule_id')
        require(assignment.index.is_unique, 'Duplicate molecule in assignments')
        require(set(assignment.index) == set(data.molecule_id), 'Assignment identity mismatch')
        assignment = assignment.loc[data.molecule_id]
        n = len(data)
        require(provenance['n'] == n, 'Protocol molecule count mismatch')
        keys = {'random': data.connectivity, 'scaffold': data.scaffold, 'similarity': data.component}
        similarities = {}
        partitions = {}
        split_checks = []
        for design in DESIGNS:
            fold_ids = assignment[design].to_numpy()
            require(set(fold_ids) == set(range(5)), f'{design}: invalid or absent fold')
            for grouping in (keys[design], data.connectivity):
                grouping_table = pd.DataFrame({'group': grouping.to_numpy(), 'fold': fold_ids})
                require(grouping_table.groupby('group').fold.nunique().max() == 1,
                        f'{design}: a protected structure group crosses folds')
            if design == 'similarity':
                require(not np.any((similarity >= .5) & (fold_ids[:, None] != fold_ids[None, :])),
                        'A pair at Tanimoto >=0.50 crosses similarity folds')
            for fold in range(5):
                test = np.flatnonzero(fold_ids == fold)
                cal = np.flatnonzero(fold_ids == CALIBRATION[fold])
                train = np.flatnonzero(~np.isin(fold_ids, [fold, CALIBRATION[fold]]))
                require(len(train) + len(cal) + len(test) == n and min(len(train), len(cal), len(test)) > 0,
                        f'{design}/{fold}: incomplete or empty partition')
                closest = similarity[np.ix_(test, train)].max(axis=1)
                similarities[(design, fold)] = pd.Series(closest, index=data.iloc[test].molecule_id)
                partitions[(design, fold)] = (train, cal, test)
                split_checks.append({'design': design, 'fold': fold, 'calibration_fold': CALIBRATION[fold],
                                     'n_train': len(train), 'n_cal': len(cal), 'n_test': len(test),
                                     'max_training_similarity': float(closest.max())})
        receipt['checks'].append('Pinned raw data, canonical targets, connectivity/scaffold/component groups and frozen assignments')
        predictions = pd.read_csv(files['predictions'])
        fits = pd.read_csv(files['fits'])
        summary = pd.read_csv(files['summary'])
        require(not predictions.empty and not fits.empty and not summary.empty, 'Empty result file')
        require(not predictions.duplicated(FIT_KEY + ['molecule_id']).any(), 'Duplicate test prediction in one fit')
        require(not fits.duplicated(FIT_KEY).any(), 'Duplicate fit metric row')
        actual_keys = set(map(tuple, fits[FIT_KEY].to_numpy()))
        expected = expected_fits()
        require(actual_keys == expected, f'Fit grid mismatch: {len(expected - actual_keys)} missing, '
                                        f'{len(actual_keys - expected)} unexpected; expected 315')
        pred_keys = set(map(tuple, predictions[FIT_KEY].drop_duplicates().to_numpy()))
        require(pred_keys == expected, 'Prediction fit grid differs from expected fits')
        require(len(predictions) == 70371, 'Expected 70,371 test predictions including shuffled controls')
        for column in ('y_true', 'y_pred', 'lower', 'upper', 'similarity'):
            require(np.isfinite(predictions[column].to_numpy(dtype=float)).all(), f'Nonfinite {column}')
        require(predictions.similarity.between(0, 1).all(), 'Tanimoto outside [0,1]')
        require((predictions.lower <= predictions.upper).all(), 'Reversed interval bounds')
        require((fits.seconds >= 0).all() and np.isfinite(fits.seconds).all(), 'Invalid reported runtime')
        require((fits.model_bytes > 0).all() and np.isfinite(fits.model_bytes).all(), 'Invalid reported model size')
        for model, count in (('mlp_small', 897), ('mlp_large', 9729)):
            require((fits.loc[fits.model == model, 'n_parameters'] == count).all(),
                    f'{model}: parameter count differs from the approved architecture')
            require((fits.loc[fits.model == model, 'epochs'] == 350).all(),
                    f'{model}: fixed training budget differs from implementation')
        require((fits.loc[fits.model == 'gnn', 'epochs'] == 100).all(),
                'Graph model: fixed training budget differs from implementation')
        require((fits.loc[fits.model == 'rf_shallow', 'mean_depth'] <= 4).all(),
                'Shallow forest exceeds its depth cap')
        for model, candidate_count in (('rf_shallow', 3), ('rf_deep', 3), ('rf_hybrid', 679)):
            require((fits.loc[fits.model == model, 'candidates'] == candidate_count).all(),
                    f'{model}: feature-sampling candidate count differs from implementation')
        reference = data.set_index('molecule_id')
        require(set(predictions.molecule_id) == set(reference.index), 'Prediction identity set differs from source')
        mapped = reference.loc[predictions.molecule_id]
        require(np.array_equal(mapped.canonical_smiles.to_numpy(), predictions.canonical_smiles.to_numpy()),
                'Prediction SMILES do not match canonical source identities')
        require(np.array_equal(mapped.scaffold.to_numpy(), predictions.scaffold.to_numpy()),
                'Prediction scaffold keys do not match independent RDKit derivation')
        close(predictions.y_true, mapped.y_true, 'Prediction targets versus independently aggregated measurements')
        for design in DESIGNS:
            subset = predictions[predictions.design == design].drop_duplicates('molecule_id')
            expected_groups = reference.loc[subset.molecule_id, {'random': 'connectivity',
                              'scaffold': 'scaffold', 'similarity': 'component'}[design]]
            validate_groups(subset.group_id.reset_index(drop=True), expected_groups.reset_index(drop=True), design)
            if design == 'similarity':
                close(pd.to_numeric(subset.group_id), expected_groups, 'Similarity component numeric IDs')
        require(predictions.groupby(['design', 'molecule_id']).group_id.nunique().max() == 1,
                'A molecule changes group identity between fits')
        for fit in fits.itertuples(index=False):
            mask = np.ones(len(predictions), dtype=bool)
            for column in FIT_KEY:
                mask &= predictions[column].to_numpy() == getattr(fit, column)
            frame = predictions.loc[mask]
            train, cal, test = partitions[(fit.design, fit.fold)]
            require((fit.n_train, fit.n_cal, fit.n_test) == (len(train), len(cal), len(test)),
                    f'{fit.design}/{fit.fold}/{fit.model}: partition counts differ')
            require(set(frame.molecule_id) == set(data.iloc[test].molecule_id), 'A fit predicts the wrong test set')
            close(frame.similarity, similarities[(fit.design, fit.fold)].loc[frame.molecule_id],
                  'Maximum similarity must use the corresponding training partition only')
            close((frame.lower + frame.upper)/2, frame.y_pred, 'Prediction interval centering')
            close(frame.upper - frame.lower, np.repeat(float(fit.width), len(frame)), 'Constant split-conformal width')
            recomputed = measured_metrics(frame)
            for metric, value in recomputed.items():
                close(getattr(fit, metric), value, f'{fit.design}/{fit.fold}/{fit.seed}/{fit.model}/{metric}')
            if fit.model == 'mean' and int(fit.control) == 0:
                close(frame.y_pred, np.repeat(float(data.iloc[train].y_true.mean()), len(frame)),
                      'Training-mean baseline must use the training targets only')
                residuals = np.sort(np.abs(data.iloc[cal].y_true.to_numpy() - data.iloc[train].y_true.mean()))
                rank = int(np.ceil((len(cal) + 1) * .9))
                close(fit.width, 2 * residuals[rank - 1], 'Independent conformal calibration of mean baseline')
        receipt['checks'].append('315-fit grid, 70,371 predictions, identities, targets, train/cal/test counts, nearest-training similarity')
        receipt['checks'].append('All per-fit RMSE/MAE/coverage/width; interval centering; mean-baseline predictions and conformal quantile')
        real = predictions[predictions.control == 0]
        pooled = []
        for (design, model, seed), frame in real.groupby(['design', 'model', 'seed']):
            require(len(frame) == n and frame.molecule_id.is_unique and set(frame.molecule_id) == set(reference.index),
                    f'{design}/{model}/{seed}: OOF predictions must include every molecule exactly once')
            pooled.append({'design': design, 'model': model, 'seed': int(seed), **measured_metrics(frame)})
        pooled = pd.DataFrame(pooled)
        expected_summary = pooled.groupby(['design', 'model'])[['rmse', 'mae', 'coverage', 'width']].mean()
        require(not summary.duplicated(['design', 'model']).any(), 'Duplicate summary row')
        require(set(map(tuple, summary[['design', 'model']].to_numpy())) == set(expected_summary.index),
                'Summary must contain exactly 24 real model/design rows')
        for row in summary.itertuples(index=False):
            for metric in ('rmse', 'mae', 'coverage', 'width'):
                close(getattr(row, metric), expected_summary.loc[(row.design, row.model), metric],
                      f'{row.design}/{row.model}: summary must pool OOF per seed before averaging seeds')
        receipt['checks'].append('All 60 real model/design/seed OOF sets and 24 pooled-then-seed-averaged summaries')
        receipt['primary'] = primary_estimate(predictions, data)
        stored_primary = json.loads(files['primary'].read_text())
        independent = receipt['primary']
        interval = independent['paired_component_bootstrap']['percentile_interval_95']
        close(stored_primary['gain'], independent['point_estimate'], 'Primary pooled-OOF gain')
        close(stored_primary['ci_low'], interval[0], 'Primary paired-bootstrap lower endpoint')
        close(stored_primary['ci_high'], interval[1], 'Primary paired-bootstrap upper endpoint')
        require(stored_primary['favorable_fold_count'] == independent['positive_folds'],
                'Primary favorable-fold count differs from independent calculation')
        require(isinstance(stored_primary['convincing_improvement'], bool)
                and stored_primary['convincing_improvement'] == independent['decision_rule_met'],
                'Primary decision differs from the prespecified rule')
        require(stored_primary['n_components'] == 442 and stored_primary['repeats'] == 2000
                and stored_primary['seed'] == 2026 and stored_primary['useful_gain_threshold'] == .05,
                'Primary bootstrap or decision settings differ from approved protocol')
        receipt['checks'].append('Primary gain, 2,000 paired-component bootstrap endpoints, favorable-fold count and operational decision')
        shuffled = predictions[predictions.control == 1]
        control_scores = []
        for seed, frame in shuffled.groupby('seed'):
            require(len(frame) == n and frame.molecule_id.is_unique, 'Shuffled-control OOF duplication or missing molecule')
            control_scores.append({'seed': int(seed), **measured_metrics(frame)})
        real_large = float(pooled[(pooled.design == 'similarity') & (pooled.model == 'mlp_large')].rmse.mean())
        shuffled_rmse = float(np.mean([row['rmse'] for row in control_scores]))
        receipt['shuffled_label_diagnostic'] = {'per_seed': control_scores, 'mean_shuffled_rmse': shuffled_rmse,
             'mean_real_large_rmse': real_large, 'shuffled_minus_real_rmse': shuffled_rmse - real_large,
             'interpretation': 'A diagnostic, not a hard pass/fail rule. Saved outputs cannot prove how labels were shuffled.'}
        if shuffled_rmse <= real_large + .05:
            receipt['warnings'].append('Shuffled-label model is within 0.05 RMSE of or better than real-label large MLP; investigate training/control behavior.')
        receipt.update(status='passed', canonical_molecules=n, fit_rows_checked=len(fits),
                       predictions_checked=len(predictions), summary_rows_checked=len(summary),
                       oof_sets_checked=len(pooled), split_checks=split_checks,
                       independent_rdkit_version=rdBase.rdkitVersion,
                       limitations=['No model training, artifact loading, or mutation of scientific inputs.',
                                    'Checks consistency with the frozen assignments; cannot prove actual training used only those rows.',
                                    'Runtime/model-size fields receive plausibility checks, not independent timing or serialization.',
                                    'Non-mean calibration scores are not saved, so their quantiles cannot be independently reconstructed here.'])
    except Exception as error:
        receipt.update(status='failed', error_type=type(error).__name__, error=str(error))
    result.mkdir(parents=True, exist_ok=True)
    (result/'verification.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    receipt = verify(args.root)
    print(json.dumps(receipt, indent=2, allow_nan=False))
    return 0 if receipt['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
