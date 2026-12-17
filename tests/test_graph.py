"""Graph isolation, invariance, and masked-label regression checks."""
import unittest
import numpy as np
import torch
from solubility_audit.graph import MoleculeGraph, _GraphRegressor, _batch, make_graphs, fit_graph


class TestGraph(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_invalid_and_atom_only_graph(self):
        for bad in ['', 'not-smiles']:
            with self.assertRaises(ValueError):
                make_graphs([bad])
        graph = make_graphs(['C'])[0]
        self.assertEqual(graph.atoms.shape, (1, 40))
        self.assertEqual(graph.edges.shape, (2, 0))
        model = _GraphRegressor(40)
        self.assertTrue(torch.isfinite(model(_batch([graph]))).all())

    def test_atom_permutation_and_batch_isolation(self):
        graphs = make_graphs(['CC(=O)Oc1ccccc1C(=O)O', 'CCO'])
        graph = graphs[0]
        permutation = np.arange(len(graph.atoms))[::-1].copy()
        inverse = np.argsort(permutation)
        shuffled = MoleculeGraph(graph.atoms[permutation], inverse[graph.edges], graph.bonds)
        model = _GraphRegressor(40).eval()
        with torch.no_grad():
            original = model(_batch([graph])).numpy()
            renumbered = model(_batch([shuffled])).numpy()
            batched = model(_batch(graphs)).numpy()
            separate = np.concatenate([model(_batch([g])).numpy() for g in graphs])
        np.testing.assert_allclose(original, renumbered, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(batched, separate, rtol=1e-5, atol=1e-6)

    def test_reproducibility_and_training_only_labels(self):
        graphs = make_graphs(['C', 'CC', 'CCC', 'CCCC', 'CCO', 'CCN'])
        train = np.array([0, 1, 2, 3])
        y = np.array([0.1, 0.2, 0.3, 0.4, np.nan, np.nan])
        first, info = fit_graph(graphs, y, train, 11)
        second, _ = fit_graph(graphs, y, train, 11)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (6,))
        self.assertTrue(np.isfinite(first).all())
        self.assertEqual(info['n_parameters'], 8033)
        self.assertEqual(info['epochs'], 100)
        self.assertGreater(info['model_bytes'], 8033 * 4)
        self.assertAlmostEqual(info['target_mean_train'], 0.25)
        bad = y.copy()
        bad[4] = 1000
        with self.assertRaisesRegex(ValueError, 'Only training targets'):
            fit_graph(graphs, bad, train, 11)


if __name__ == '__main__':
    unittest.main()
