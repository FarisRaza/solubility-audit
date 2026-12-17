"""Structure-only RDKit descriptors and Morgan fingerprints."""
from __future__ import annotations
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from .data import canonical_smiles

DESCRIPTOR_NAMES = ['molecular_weight', 'logp', 'tpsa', 'hbond_donors', 'hbond_acceptors',
                    'rotatable_bonds', 'ring_count', 'fraction_csp3', 'heavy_atoms', 'aromatic_proportion']
FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048


def featurize(smiles: list[str]) -> tuple[np.ndarray, np.ndarray, list]:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS)
    descriptors, arrays, fingerprints = [], [], []
    for text in smiles:
        molecule = Chem.MolFromSmiles(canonical_smiles(text))
        heavy_atoms = molecule.GetNumHeavyAtoms()
        aromatic_atoms = sum(a.GetIsAromatic() for a in molecule.GetAtoms())
        descriptors.append([
            Descriptors.MolWt(molecule), Crippen.MolLogP(molecule), rdMolDescriptors.CalcTPSA(molecule),
            rdMolDescriptors.CalcNumHBD(molecule), rdMolDescriptors.CalcNumHBA(molecule),
            rdMolDescriptors.CalcNumRotatableBonds(molecule), rdMolDescriptors.CalcNumRings(molecule),
            rdMolDescriptors.CalcFractionCSP3(molecule), heavy_atoms, aromatic_atoms / max(heavy_atoms, 1),
        ])
        fingerprint = generator.GetFingerprint(molecule)
        array = np.zeros(FINGERPRINT_BITS, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fingerprint, array)
        arrays.append(array)
        fingerprints.append(fingerprint)
    return np.asarray(descriptors, dtype=float), np.asarray(arrays, dtype=np.uint8), fingerprints


def scaffold(text: str) -> str:
    molecule = Chem.MolFromSmiles(canonical_smiles(text))
    result = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=False)
    # All acyclic structures stay together. Splitting this group would leak scaffolds.
    return result if result else '[ACYCLIC]'


def nearest_similarity(query_fps: list, training_fps: list) -> np.ndarray:
    if not training_fps:
        raise ValueError('At least one training molecule is required for similarity')
    return np.asarray([max(DataStructs.BulkTanimotoSimilarity(fp, training_fps)) for fp in query_fps])
