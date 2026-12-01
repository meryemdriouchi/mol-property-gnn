"""Classical baselines: ECFP fingerprints and RDKit descriptors + sklearn models.

These answer the first half of the research question: do GNNs actually beat
fingerprints? The baselines share the SAME cleaned molecules and the SAME
splits as the GNN runs (enforced by run_baselines.py), so the comparison is fair.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

RDLogger.DisableLog("rdApp.*")

# Compact, classic set of 2D descriptors (fast and deterministic).
DESCRIPTOR_FUNCS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("NumAromaticRings", Descriptors.NumAromaticRings),
    ("RingCount", Descriptors.RingCount),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("MolMR", Descriptors.MolMR),
    ("BertzCT", Descriptors.BertzCT),
]


def smiles_to_ecfp(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray | None:
    """Morgan/ECFP fingerprint as a 0/1 numpy vector (None if SMILES invalid)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp = gen.GetFingerprintAsNumPy(mol)
    return fp.astype(np.float32)


def smiles_to_descriptors(smiles: str) -> np.ndarray | None:
    """Classic RDKit 2D descriptor vector (None if SMILES invalid; NaN -> 0)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    values = []
    for _, func in DESCRIPTOR_FUNCS:
        try:
            v = func(mol)
        except Exception:
            v = float("nan")
        values.append(0.0 if v is None or not np.isfinite(v) else float(v))
    return np.asarray(values, dtype=np.float32)


def featurize_smiles_list(smiles_list: Sequence[str], kind: str) -> np.ndarray:
    """Feature matrix X for a list of SMILES.

    kind: "ecfp" (Morgan radius 2, 2048 bits) or "desc" (RDKit descriptors).
    Rows of invalid SMILES become all-zero vectors; call sites are expected to
    pass already-cleaned SMILES so this never triggers in practice.
    """
    if kind == "ecfp":
        rows = [smiles_to_ecfp(s) for s in smiles_list]
    elif kind == "desc":
        rows = [smiles_to_descriptors(s) for s in smiles_list]
    else:
        raise ValueError(f"Unknown featurization kind '{kind}'")
    X = np.array([np.zeros_like(rows[0]) if r is None else r for r in rows], dtype=np.float32)
    return X


def get_baseline_model(name: str, task_type: str, seed: int, n_tasks: int = 1) -> Any:
    """Construct a fresh baseline estimator for a task type.

    name: "ecfp_rf" | "ecfp_xgb" | "ecfp_mlp" | "desc_xgb". The "ecfp_/desc_"
    prefix is stripped here; featurization is done by the caller. The MLP is
    wrapped in a StandardScaler pipeline (sklearn MLP is scale-sensitive).
    """
    cls = task_type == "classification"
    base = name.split("_", 1)[1] if "_" in name else name
    if base == "rf":
        model = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed) if cls \
            else RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=seed)
    elif base == "xgb":
        model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                              tree_method="hist", n_jobs=-1, random_state=seed) if cls \
            else XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                              tree_method="hist", n_jobs=-1, random_state=seed)
    elif base == "mlp":
        mlp = MLPClassifier(hidden_layer_sizes=(256, 64), max_iter=300, early_stopping=True,
                            random_state=seed) if cls else \
            MLPRegressor(hidden_layer_sizes=(256, 64), max_iter=300, early_stopping=True,
                         random_state=seed)
        model = Pipeline([("scaler", StandardScaler()), ("mlp", mlp)])
    else:
        raise ValueError(f"Unknown baseline model '{name}'")
    return model
