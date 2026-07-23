# QGKD

Quality-guided knowledge distillation for molecular property prediction. The
pipeline trains a Uni-Mol-based teacher on 3D molecular representations, then
distills its logits and projected features into a ChemBERTa student. A
conformer-quality score weights both distillation terms.

Supported classification benchmarks:

- BACE
- BBBP
- ClinTox
- SIDER
- Tox21

## Pipeline

1. Convert pre-split CSV files into the common processed table.
2. Generate RDKit conformers and a quality score for each molecule.
3. Extract Uni-Mol representations from valid conformers.
4. Train the teacher and cache its logits and projected features.
5. Train the ChemBERTa student with supervised, logits-distillation, and
   representation-distillation losses.
6. Evaluate the saved student checkpoint with mean ROC-AUC across valid tasks.

## Setup

Python 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The reviewed environment used NumPy 1.26.4, pandas 1.5.3, PyTorch 2.10.0,
scikit-learn 1.5.2, Transformers 4.57.6, RDKit 2025.9.5, and
`unimol-tools` 0.1.4.post1.

## Required local assets

Large datasets, pretrained weights, caches, and checkpoints are intentionally
excluded from Git.

Place the [MoLFormer benchmark splits](https://github.com/IBM/molformer#data)
under:

```text
data/molformer_splits/<task>/train.csv
data/molformer_splits/<task>/valid.csv
data/molformer_splits/<task>/test.csv
```

Download
[`seyonec/ChemBERTa-zinc-base-v1`](https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1)
to `pretrained/chemberta_zinc_base_v1`:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='seyonec/ChemBERTa-zinc-base-v1', local_dir='pretrained/chemberta_zinc_base_v1')"
```

Download the Uni-Mol all-hydrogen weight and dictionary to
`pretrained/unimol`, then point `UNIMOL_WEIGHT_DIR` at that directory:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='dptech/Uni-Mol-Models', local_dir='pretrained/unimol', allow_patterns=['mol_pre_all_h_220816.pt', 'mol.dict.txt'])"
export UNIMOL_WEIGHT_DIR="$PWD/pretrained/unimol"
```

## Run

Run commands from the repository root. The example below uses BACE; replace
`bace` with any supported task.

```bash
python -m src.import_presplit --task bace
python -m src.prepare_conformers --task bace
python -m src.extract_unimol_features --task bace
python -m src.train_teacher --task bace
python -m src.train_student --task bace
python -m src.evaluate --task bace --split test
```

Use `--cpu` on feature extraction, training, or evaluation commands when a
CUDA device is unavailable. Conformer generation can be slow because each
molecule is optimized independently and protected by a per-molecule timeout.

Generated artifacts are written to:

```text
data/processed/<task>/
cache/<task>/
outputs/<task>/
```

## Tests

The lightweight tests cover cache validation and the quality-weighted
representation loss:

```bash
python -m unittest discover -s tests -v
```
