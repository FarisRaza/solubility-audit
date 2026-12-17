"""Download, validate and canonicalize the public ESOL dataset."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from rdkit import Chem

SOURCE_URL = 'https://raw.githubusercontent.com/deepchem/deepchem/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv'
SOURCE_SHA256 = '8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189'
TARGET = 'measured log solubility in mols per litre'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(path: Path) -> Path:
    """Fetch only the pinned version, then validate its byte-level fingerprint."""
    path = Path(path)
    if not path.exists():
        request = urllib.request.Request(SOURCE_URL, headers={'User-Agent': 'Solubility-Audit/0.1'})
        content = urllib.request.urlopen(request, timeout=60).read()
        if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
            raise ValueError('Downloaded dataset checksum mismatch; refusing to use changed data')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if sha256(path) != SOURCE_SHA256:
        raise ValueError('Dataset checksum mismatch; use the pinned ESOL source')
    return path


def canonical_smiles(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError('SMILES must be a nonempty string')
    molecule = Chem.MolFromSmiles(text.strip())
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f'Invalid SMILES: {text!r}')
    return Chem.MolToSmiles(molecule, isomericSmiles=True, canonical=True)


def clean_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate identical canonical structures before any data partition.

    This is exact structure canonicalization, not tautomer/salt standardization.
    Conflicting replicate labels are represented by their median and remain audited.
    Only source identity, structure and measured target are read as model inputs.
    """
    required = {'Compound ID', 'smiles', TARGET}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(frame.columns))}')
    working = frame[['Compound ID', 'smiles', TARGET]].copy()
    working['canonical_smiles'] = working['smiles'].map(canonical_smiles)
    working['y'] = pd.to_numeric(working[TARGET], errors='raise')
    if not np.isfinite(working['y']).all():
        raise ValueError('Measured targets must all be finite')
    records = []
    for canonical, group in working.groupby('canonical_smiles', sort=True):
        records.append({
            'canonical_smiles': canonical,
            'compound_id': '; '.join(sorted(set(group['Compound ID'].astype(str)))),
            'y': float(group['y'].median()),
            'source_count': len(group),
            'target_min': float(group['y'].min()),
            'target_max': float(group['y'].max()),
            'target_range': float(group['y'].max() - group['y'].min()),
            'source_rows': ';'.join(str(int(i)) for i in group.index),
        })
    clean = pd.DataFrame.from_records(records)
    clean.insert(0, 'molecule_id', [f'ESOL_{i:04d}' for i in range(len(clean))])
    return clean, clean.loc[clean['source_count'] > 1].copy()
