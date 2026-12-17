"""Compact, fixed-budget molecular message passing without PyTorch Geometric.

The graph comparison changes representation; it is not a controlled model-capacity
comparison. All preprocessing involving labels uses only the training indices.
The architecture and 100-epoch budget are fixed, with no test/calibration tuning.
"""
from __future__ import annotations
from dataclasses import dataclass
import io
import time
import numpy as np
from rdkit import Chem
import torch
from torch import nn

WIDTH = 32
MESSAGE_LAYERS = 2
EPOCHS = 100
LEARNING_RATE = 0.003
WEIGHT_DECAY = 0.0001


@dataclass(frozen=True)
class MoleculeGraph:
    """Numpy graph arrays with directed edges in both bond directions."""
    atoms: np.ndarray
    edges: np.ndarray
    bonds: np.ndarray


def _onehot(value, choices):
    return [float(value == candidate) for candidate in choices] + [float(value not in choices)]


def make_graphs(smiles: list[str]) -> list[MoleculeGraph]:
    graphs = []
    for text in smiles:
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Every SMILES must be a nonempty string')
        molecule = Chem.MolFromSmiles(text)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError(f'Invalid SMILES: {text!r}')
        atoms, edges, bonds = [], [], []
        for atom in molecule.GetAtoms():
            atoms.append(
                _onehot(atom.GetAtomicNum(), [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53])
                + _onehot(atom.GetDegree(), [0, 1, 2, 3, 4, 5])
                + _onehot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
                + _onehot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
                + _onehot(atom.GetHybridization(), [Chem.HybridizationType.SP,
                    Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
                    Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2])
                + [float(atom.GetIsAromatic()), float(atom.IsInRing())])
        for bond in molecule.GetBonds():
            feature = _onehot(bond.GetBondType(), [Chem.BondType.SINGLE,
                Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC])
            feature += [float(bond.GetIsConjugated()), float(bond.IsInRing())]
            begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edges.extend([(begin, end), (end, begin)])
            bonds.extend([feature, feature])
        graphs.append(MoleculeGraph(np.asarray(atoms, dtype=np.float32),
            np.asarray(edges, dtype=np.int64).reshape(-1, 2).T,
            np.asarray(bonds, dtype=np.float32).reshape(-1, 7)))
    if not graphs:
        raise ValueError('At least one molecule is required')
    return graphs


def _batch(graphs):
    """Pack molecules into one disconnected graph, preserving molecule order."""
    atoms, edges, bonds, membership, counts = [], [], [], [], []
    offset = 0
    for i, graph in enumerate(graphs):
        count = len(graph.atoms)
        atoms.append(graph.atoms)
        edges.append(graph.edges + offset)
        bonds.append(graph.bonds)
        membership.extend([i] * count)
        counts.append(count)
        offset += count
    return (torch.from_numpy(np.concatenate(atoms)),
            torch.from_numpy(np.concatenate(edges, axis=1)),
            torch.from_numpy(np.concatenate(bonds)),
            torch.tensor(membership, dtype=torch.long),
            torch.tensor(counts, dtype=torch.float32).unsqueeze(1))


class _MessageLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.sender = nn.Linear(WIDTH, WIDTH, bias=False)
        self.bond = nn.Linear(7, WIDTH, bias=False)
        self.self_transform = nn.Linear(WIDTH, WIDTH)

    def forward(self, h, edges, bonds):
        source, destination = edges[0], edges[1]
        messages = torch.relu(self.sender(h[source]) + self.bond(bonds))
        aggregate = h.new_zeros(h.shape)
        aggregate.index_add_(0, destination, messages)
        degree = torch.bincount(destination, minlength=h.shape[0]).clamp_min(1).unsqueeze(1)
        return torch.relu(self.self_transform(h) + aggregate / degree)


class _GraphRegressor(nn.Module):
    def __init__(self, atom_features):
        super().__init__()
        self.embedding = nn.Linear(atom_features, WIDTH)
        self.message_layers = nn.ModuleList([_MessageLayer() for _ in range(MESSAGE_LAYERS)])
        self.readout = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1))

    def forward(self, batch):
        atoms, edges, bonds, membership, counts = batch
        h = torch.relu(self.embedding(atoms))
        for layer in self.message_layers:
            h = layer(h, edges, bonds)
        pooled = h.new_zeros((len(counts), WIDTH))
        pooled.index_add_(0, membership, h)
        return self.readout(torch.cat([pooled, pooled / counts], dim=1)).squeeze(1)


def fit_graph(graphs, y, train, seed):
    """Fit only finite training labels and predict every supplied graph.

    Caller must replace ALL nontraining targets by NaN. Training is CPU-only,
    deterministic and full-batch. Calibration labels never select an epoch.
    """
    start = time.perf_counter()
    y = np.asarray(y, dtype=np.float64)
    train = np.asarray(train, dtype=np.int64)
    if y.ndim != 1 or len(y) != len(graphs):
        raise ValueError('y must have exactly one value per graph')
    if train.ndim != 1 or len(train) < 2 or len(np.unique(train)) != len(train):
        raise ValueError('Training indices must be unique and contain at least two molecules')
    if np.any(train < 0) or np.any(train >= len(graphs)):
        raise ValueError('Training index out of range')
    outside = np.ones(len(y), dtype=bool)
    outside[train] = False
    if not np.isfinite(y[train]).all() or not np.isnan(y[outside]).all():
        raise ValueError('Only training targets may be finite; all other targets must be NaN')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(int(seed))
    training = _batch([graphs[i] for i in train])
    target_mean = float(np.mean(y[train]))
    target_std = max(float(np.std(y[train])), 1e-8)
    target = torch.tensor((y[train] - target_mean) / target_std, dtype=torch.float32)
    model = _GraphRegressor(training[0].shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    model.train()
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean((model(training) - target) ** 2)
        if not torch.isfinite(loss):
            raise RuntimeError('Graph training loss became nonfinite')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
    model.eval()
    # Bound inference memory while preserving the caller's molecular order.
    predicted = []
    with torch.no_grad():
        for begin in range(0, len(graphs), 256):
            predicted.append(model(_batch(graphs[begin:begin + 256])).numpy())
    prediction = np.concatenate(predicted).astype(np.float64) * target_std + target_mean
    if prediction.shape != y.shape or not np.isfinite(prediction).all():
        raise RuntimeError('Graph predictions must be finite and match the input length')
    serialized = io.BytesIO()
    torch.save(model.state_dict(), serialized)
    info = {'n_parameters': int(sum(p.numel() for p in model.parameters())),
            'epochs': EPOCHS, 'model_bytes': int(serialized.tell()),
            'hidden_width': WIDTH, 'message_layers': MESSAGE_LAYERS,
            'atom_features': int(training[0].shape[1]), 'bond_features': 7,
            'learning_rate': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY,
            'optimizer': 'AdamW', 'gradient_clip_norm': 5.0,
            'batching': 'one disconnected training graph, inference batches of 256 molecules',
            'readout': 'concatenated sum and mean atom embeddings',
            'target_mean_train': target_mean, 'target_std_train': target_std,
            'final_standardized_train_mse': float(loss.detach()),
            'training_examples': len(train), 'seed': int(seed),
            'runtime_seconds': round(time.perf_counter() - start, 6),
            'torch_version': torch.__version__, 'device': 'cpu', 'threads': 1,
            'stopping': 'fixed 100 epochs; no calibration or test labels used'}
    return prediction, info
