# mol-property-gnn

**Predicting molecular properties from molecular graphs with a Graph Isomorphism Network (GIN) — with honest evaluation: scaffold splits, fingerprint baselines, ablations, and self-supervised pretraining.**

## Motivation

Machine learning for molecular property prediction is full of inflated numbers:
random splits put near-identical molecules in train and test, and deep models are
often compared against weak baselines. This project asks a sharper question and
answers it carefully. It predicts three pharmacologically relevant properties —
blood-brain barrier penetration (BBBP), toxicity (Tox21, 12 assays), and aqueous
solubility (ESOL) — from molecular graphs, and compares a from-scratch GIN
against classic fingerprint models under a strict scaffold split, then tests
whether self-supervised pretraining (atom-attribute masking) helps, especially
when labels are scarce.

## Research question

> **Do GNNs beat classic fingerprint models on scaffold-split molecular property
> prediction, and does self-supervised pretraining help, especially when labeled
> data is scarce?**

## Approach / architecture

Molecules are converted from SMILES to graphs: atoms are nodes with one-hot
features (element, degree, formal charge, H count, hybridization, aromaticity,
ring membership), bonds are directed edges with one-hot bond features.

```
SMILES ──RDKit──► graph ──► AtomEncoder (Linear to hidden)
                                 │
        ┌────────────────────────┼────────────────────────┐
        │ GIN layer 1..L         │  h_v ← MLP((1+ε)h_v + Σ h_u)   ε=0 (GIN-0)
        │  (sum/mean/max aggr,   │  batch norm on hidden layers
        │   1- or 2-layer MLP)   │
        └────────────────────────┼────────────────────────┘
                                 ▼
        readout at EVERY depth (incl. input), concatenated
                                 ▼
        MLP head (+dropout) ──► logits ──► BCE / masked multi-task BCE / MSE
```

- **GIN** (Xu et al. 2019): sum aggregation is the default because it can count
  neighbours (max/mean cannot) and the MLP makes the update maximally expressive
  up to the Weisfeiler-Lehman limit.
- **GINE** variant adds bond features into the message (`ReLU(x_j + bond_emb)`).
- **Baselines**: ECFP (Morgan radius 2, 2048 bits) + RandomForest / XGBoost / MLP,
  and RDKit 2D descriptors + XGBoost, trained on the *same cleaned molecules and
  the same splits*.
- **Pretraining** (Hu et al. 2020): mask ~15% of atom feature vectors in
  unlabeled molecules and train the encoder to predict them; then fine-tune the
  whole model on the downstream task.
- **Evaluation**: Bemis-Murcko scaffold split (80/10/10), early stopping on the
  validation metric only, test set touched once per run, mean ± std over seeds.
  ROC-AUC + PR-AUC (classification), RMSE + MAE (regression); Tox21 is the mean
  over tasks with both classes present, with a masked loss for missing labels.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10+ (dev: 3.13)
pip install -r requirements.txt
pip install -e .          # installs the `molgnn` package from src/
pytest                    # 33 tests should pass
```

> macOS note: `molgnn/__init__.py` imports xgboost before torch on purpose —
> loading torch's OpenMP first makes xgboost segfault. Do not reorder.

## Quick start

```bash
# 1. Download data (MoleculeNet; stored in data/raw, not committed)
python scripts/download_data.py

# 2. Fingerprint / descriptor baselines (all datasets, 5 seeds)
python scripts/run_baselines.py --dataset bbbp
python scripts/run_baselines.py --dataset tox21
python scripts/run_baselines.py --dataset esol

# 3. GIN from scratch (config-driven, 5 seeds)
python scripts/run_gnn.py --config configs/bbbp_gin.yaml
python scripts/run_gnn.py --config configs/tox21_gin.yaml
python scripts/run_gnn.py --config configs/esol_gin.yaml

# 4. Self-supervised pretraining, then fine-tune
python scripts/run_pretrain.py --config configs/pretrain.yaml \
    -o smiles_file=data/pretrain_corpus.txt      # or a ZINC/ChEMBL SMILES file
python scripts/run_gnn.py --config configs/bbbp_gin.yaml --tag gnn_pretrained \
    -o pretrain.enabled=true -o pretrain.checkpoint=checkpoints/pretrain_encoder.pt

# 5. Ablations (aggregator, MLP depth, epsilon, readout, depth)
python scripts/run_ablations.py --dataset bbbp --ablation all --seeds 0 1 2

# 6. Low-data curves (10/25/50/100% of training labels)
python scripts/run_lowdata.py --dataset bbbp --methods gnn gnn_pretrained ecfp_xgb

# 7. TU sanity benchmark (validates the GIN implementation vs the paper)
python scripts/run_tu_benchmark.py --datasets MUTAG PTC_MR NCI1 PROTEINS

# 8. Aggregate everything into tables + figures
python scripts/make_report.py
```

Any config key can be overridden from the CLI, e.g.
`python scripts/run_gnn.py --config configs/bbbp_gin.yaml -o model.aggr=max -o train.epochs=50`.

## Results

Numbers below are **produced by this code** (scaffold split, test set, mean ± std
over seeds) unless a cell says TBD (not run) or "paper reference" (from the
literature, shown for comparison only). Regenerate with `python scripts/make_report.py`;
see `results/report.md` for the machine-generated version.

### Main table: test ROC-AUC (BBBP, Tox21) / RMSE (ESOL), scaffold split

| Dataset | ecfp_rf | ecfp_xgb | ecfp_mlp | desc_xgb | GIN (scratch) | GIN (pretrained) |
|---|---|---|---|---|---|---|
| BBBP (ROC-AUC) | TBD | TBD | TBD | TBD | TBD | TBD |
| Tox21 (ROC-AUC, 12-task mean) | TBD | TBD | TBD | TBD | TBD | — |
| ESOL (RMSE) | TBD | TBD | TBD | TBD | TBD | — |

### Ablations on BBBP (test ROC-AUC)

| Ablation | Values | Result |
|---|---|---|
| aggregator | add / mean / max | TBD |
| MLP layers | 2 / 1 | TBD |
| epsilon | fixed / learned | TBD |
| readout | add / mean / max | TBD |
| #layers | 3 / 4 / 5 | TBD |

### Low-data curve (BBBP, test ROC-AUC at 10/25/50/100% labels)

| Method | 10% | 25% | 50% | 100% |
|---|---|---|---|---|
| GIN scratch | TBD | TBD | TBD | TBD |
| GIN pretrained | TBD | TBD | TBD | TBD |
| ecfp_xgb | TBD | TBD | TBD | TBD |

### TU sanity benchmark (implementation check vs paper)

10-fold CV, best epoch chosen on the held-out fold — the **paper's optimistic
protocol**, used ONLY to validate the implementation. `paper reference` values
are from Xu et al. 2019 and are **not** produced by this code.

| Dataset | GIN-0 (this code) | Paper reference |
|---|---|---|
| MUTAG | TBD | 89.4 |
| PTC_MR | TBD | 64.6 |
| NCI1 | TBD | 82.7 |
| PROTEINS | TBD | 76.2 |

## Limitations

- **Small datasets** (1-8k molecules): results have high variance; 5 seeds help
  but error bars remain large, especially on ESOL.
- **Scaffold split caveats**: it is harder than random splitting by construction
  and numbers are not comparable to random-split literature values; which
  scaffolds land in test depends on the greedy assignment.
- **Single dataset family**: three MoleculeNet datasets, all small-molecule
  ADMET-flavoured tasks; conclusions may not transfer to other property types.
- **No wet-lab validation**: predictions are computational only.
- **Plain GIN ignores bond features** (single/double/aromatic) — use the GINE
  variant (`model.architecture=gine`) when bond types matter.
- **Expressiveness is bounded by the Weisfeiler-Lehman test**: GIN cannot
  distinguish some non-isomorphic graphs (e.g. certain regular graphs); more
  expressive architectures exist.
- **Pretraining corpus here is small** (~9.6k unlabeled molecules from the same
  datasets' structures); the pretraining arm uses unlabeled structures only, but
  a larger external corpus (ZINC/ChEMBL) is the proper setup — pass any SMILES
  file to `run_pretrain.py -o smiles_file=...`.

## Reproducibility

- Config-driven (YAML) with CLI overrides; every run logs its full config and
  history to `results/runs/*.json`.
- Fixed seeds; reported numbers are mean ± std over seeds (5 by default).
- Data cleaning (invalid/duplicate removal) happens BEFORE splitting;
  featurization is deterministic and cached.
- Dependency versions pinned in `requirements.txt`; developed on Python 3.13 /
  macOS arm64 (CPU/MPS), runs on CPU-only machines and Colab.
- Datasets and checkpoints are NOT committed (see `.gitignore`); a small
  `data/sample_smiles.txt` is bundled so the pretraining pipeline is testable
  offline.

## References

- Xu, Hu, Leskovec, Jegelka. **How Powerful are Graph Neural Networks?** ICLR 2019. (GIN)
- Hu et al. **Strategies for Pre-training Graph Neural Networks.** ICLR 2020. (attribute masking)
- Yang et al. **Analyzing Learned Molecular Representations for Property Prediction.** J. Chem. Inf. Model. 2019. (D-MPNN / Chemprop)
- Wu et al. **MoleculeNet: A Benchmark for Molecular Machine Learning.** Chem. Sci. 2018. (datasets)
