"""Generate structure-only candidate folds for a model-capacity audit.

Usage: python preview_folds.py path/to/results/cleaned_molecules.csv
No experimental outcomes, model predictions or source ESOL estimates are read.
"""
from collections import defaultdict
from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold


def balanced_folds(keys, seed):
    """Keep groups intact and balance molecule counts. Permute groups of equal size."""
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    ordered = list(groups.values())
    np.random.default_rng(seed).shuffle(ordered)
    sizes = np.zeros(5, dtype=int)
    assignment = np.full(len(keys), -1, dtype=int)
    for indices in sorted(ordered, key=len, reverse=True):
        k = int(np.argmin(sizes))
        assignment[indices] = k
        sizes[k] += len(indices)
    if not np.all(sizes > 0) or np.any(assignment < 0):
        raise ValueError("A fold is empty or a molecule is missing.")
    return assignment


def main(source):
    # Read identities alone, in the same canonical order for every model.
    df = pd.read_csv(source, usecols=["molecule_id", "canonical_smiles"]).sort_values("molecule_id")
    if not df.molecule_id.is_unique or not df.canonical_smiles.is_unique:
        raise ValueError("The cleaned data must have one row per canonical molecule.")
    mols = [Chem.MolFromSmiles(s) for s in df.canonical_smiles]
    parent = [Chem.MolToSmiles(m, isomericSmiles=False) for m in mols]
    scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                 or "[ACYCLIC]" for m in mols]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [generator.GetFingerprint(m) for m in mols]
    similarity = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    threshold = 0.50
    _, clusters = connected_components(similarity >= threshold, directed=False)
    designs = {"random": parent, "scaffold": scaffolds, "similarity": clusters}
    # Separate the two largest scaffold groups in the test/calibration rotation.
    rotation = [0, 2, 1, 3, 4]
    assignments = df[["molecule_id"]].copy()
    preview = []
    for name, groups in designs.items():
        assigned = balanced_folds(groups, 223)
        assignments[name] = assigned
        for key in (groups, parent):
            if pd.DataFrame({"key": key, "fold": assigned}).groupby("key").fold.nunique().max() > 1:
                raise ValueError(f"{name} has a group crossing folds.")
        if name == "similarity" and np.any((similarity >= threshold)
                                            & (assigned[:, None] != assigned[None, :])):
            raise ValueError("High-similarity pair crosses a fold.")
        for j, fold in enumerate(rotation):
            test = np.flatnonzero(assigned == fold)
            cal = np.flatnonzero(assigned == rotation[(j+1) % 5])
            train = np.flatnonzero(~np.isin(assigned, [fold, rotation[(j+1) % 5]]))
            maximum = similarity[np.ix_(test, train)].max(axis=1)
            preview.append(dict(design=name, fold=fold, calibration_fold=rotation[(j+1)%5],
                                train=len(train), calibration=len(cal), test=len(test),
                                groups=len(set(groups)), test_median_nearest=round(float(np.median(maximum)),5),
                                max_train_test_similarity=round(float(max(maximum)),6),
                                test_with_neighbour_ge_050=int((maximum >= threshold).sum())))
    out = Path(__file__).resolve().parent
    manifest = out / "candidate_folds.csv"
    assignments.to_csv(manifest, index=False, lineterminator="\n")
    summary = pd.DataFrame(preview)
    summary.to_csv(out / "fold_diagnostics.csv",index=False)
    receipt = dict(phase="proposed design, no models fit", rdkit=rdBase.rdkitVersion,
                   seed=223, rotation=rotation, n=len(mols), cutoff=threshold,
                   assignment_hash=hashlib.sha256(manifest.read_bytes()).hexdigest())
    (out / "fold_provenance.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(summary.to_string(index=False))
    print(receipt)


if __name__ == "__main__":
    main(sys.argv[1])

