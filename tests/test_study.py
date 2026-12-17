"""Fast, offline tests for the experimental design and statistics."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from solubility_audit.analysis import component_bootstrap
from solubility_audit.conformal import conformal_radius
from solubility_audit.data import TARGET, canonical_smiles, clean_frame, download, sha256
from solubility_audit.experiment import (
    DESIGNS, EXPECTED, ROTATION, check_manifest, masked_target, partition, schedule,
)
from solubility_audit.features import featurize, nearest_similarity, scaffold
from solubility_audit.models import fit_mlp

MANIFEST = Path(__file__).resolve().parents[1] / "protocol" / "candidate_folds.csv"


class TestInputs(unittest.TestCase):
    def test_duplicate_median_and_exclusion_of_supplied_predictions(self):
        source = pd.DataFrame({"Compound ID": ["a", "b", "c"], "smiles": ["OCC", "CCO", "CC"],
                               TARGET: [-4., -2., 2.], "ESOL predicted": [55., 55., 55.]})
        cleaned, duplicates = clean_frame(source)
        self.assertEqual((len(cleaned), len(duplicates)), (2, 1))
        self.assertEqual(duplicates.iloc[0].y, -3.)
        self.assertEqual(duplicates.iloc[0].target_range, 2.)
        self.assertNotIn("ESOL predicted", cleaned.columns)
        source.loc[2, TARGET] = np.nan
        with self.assertRaises(ValueError):
            clean_frame(source)

    def test_structure_features_and_scaffolds(self):
        self.assertNotEqual(canonical_smiles("F[C@H](Br)Cl"), canonical_smiles("F[C@@H](Br)Cl"))
        x, fp, objects = featurize(["CCO", "OCC", "Cc1ccccc1"])
        self.assertEqual((x.shape, fp.shape), ((3, 10), (3, 2048)))
        np.testing.assert_array_equal(x[0], x[1])
        self.assertEqual(nearest_similarity(objects[:1], objects[1:])[0], 1.)
        self.assertEqual(scaffold("CCO"), "[ACYCLIC]")
        self.assertEqual(scaffold("Cc1ccccc1"), "c1ccccc1")

    def test_corrupt_files_rejected_before_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "altered.csv"
            path.write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                download(path)
            with self.assertRaisesRegex(ValueError, "manifest"):
                check_manifest(path, None, None)


class TestDesign(unittest.TestCase):
    def test_one_calibration_and_test_and_three_training_appearances(self):
        self.assertEqual(sha256(MANIFEST), EXPECTED)
        folds = pd.read_csv(MANIFEST)
        self.assertEqual(folds.molecule_id.nunique(), 1117)
        for design in DESIGNS:
            count = np.zeros((3, len(folds)), dtype=int)
            for fold in ROTATION:
                subsets = partition(folds, design, fold)
                np.testing.assert_array_equal(np.sort(np.concatenate(subsets)), np.arange(len(folds)))
                for j, ids in enumerate(subsets):
                    count[j, ids] += 1
            np.testing.assert_array_equal(count, np.repeat([[3], [1], [1]], len(folds), axis=1))

    def test_grid_and_controls(self):
        tasks = list(schedule())
        self.assertEqual(len(tasks), len(set(tasks)))
        self.assertEqual(len(tasks), 315)
        controls = [task for task in tasks if task[2]]
        self.assertEqual(len(controls), 15)
        self.assertEqual({(t[0], t[3]) for t in controls}, {("mlp_large", "similarity")})

    def test_mask_and_reproducible_label_shuffle(self):
        y = np.arange(25, dtype=float)
        train = np.arange(2, 20)
        labels = masked_target(y, train, False, 11, 0)
        randomized = masked_target(y, train, True, 11, 0)
        np.testing.assert_array_equal(randomized, masked_target(y, train, True, 11, 0))
        self.assertTrue(np.isnan(randomized[np.isnan(labels)]).all())
        np.testing.assert_array_equal(labels[train], np.sort(randomized[train]))
        self.assertFalse(np.array_equal(labels[train], randomized[train]))

    def test_two_widths_and_no_held_out_scaling(self):
        torch.set_num_threads(1)
        x = np.random.default_rng(2026).normal(size=(15, 10))
        train = np.arange(12)
        y = masked_target(np.arange(15.), train, False, 11, 0)
        # Two steps suffice to test width, reproducibility and preprocessing.
        with patch("solubility_audit.models.EPOCHS", 2):
            for name, size in [("mlp_small", 897), ("mlp_large", 9729)]:
                pred, info = fit_mlp(name, x, y, train, 11)
                self.assertEqual(info["n_parameters"], size)
                altered = x.copy()
                altered[-1] = 1e6
                other, _ = fit_mlp(name, altered, y, train, 11)
                np.testing.assert_allclose(pred[:-1], other[:-1], rtol=0, atol=1e-6)


class TestInference(unittest.TestCase):
    def test_quantile_uses_finite_sample_correction(self):
        self.assertEqual(conformal_radius(-np.arange(1, 11)), 10.)
        self.assertTrue(np.isinf(conformal_radius([1., 2.])))
        for bad in ([], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                conformal_radius(bad)

    def test_whole_component_draws_keep_seeds_and_models_paired(self):
        groups = np.array([0, 0, 1])
        rows = []
        errors = np.array([[[2, 2, 9], [1, 3, 6]], [[1, 1, 8], [4, 5, 2]]])
        for j, model in enumerate(["mlp_small", "mlp_large"]):
            for k, seed in enumerate([11, 22]):
                for idx, group in enumerate(groups):
                    rows.append(dict(design="similarity", control=0, group_id=group, model=model,
                                     seed=seed, y_true=0., y_pred=errors[j, k, idx]))
        boot = component_bootstrap(pd.DataFrame(rows), repeats=25, seed=2026)
        brute = []
        for draw in np.random.default_rng(2026).integers(0, 2, size=(25, 2)):
            indices = np.concatenate([np.flatnonzero(groups == g) for g in draw])
            rmse = np.sqrt((errors[:, :, indices] ** 2).mean(axis=2))
            brute.append((rmse[0] - rmse[1]).mean())
        np.testing.assert_allclose(boot["gains"], brute, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
