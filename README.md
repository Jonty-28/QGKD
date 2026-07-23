# QGKD

QGKD distills 3D molecular knowledge from Uni-Mol into a ChemBERTa student for
molecular property prediction. The teacher learns from Uni-Mol
representations, while the student works directly with SMILES strings.

For each molecule, RDKit generates several conformers and keeps the
lowest-energy valid structure. Its optimization success rate and energy per
heavy atom are combined into a quality score, which controls how strongly the
student follows the teacher's logits and projected features.

The current implementation supports BACE, BBBP, ClinTox, SIDER, and Tox21.

## Installation

Python 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data preparation

Download the [MoLFormer benchmark splits](https://github.com/IBM/molformer#data)
and arrange each task as follows:

```text
data/molformer_splits/<task>/train.csv
data/molformer_splits/<task>/valid.csv
data/molformer_splits/<task>/test.csv
```

Convert the original splits to the table used by the training scripts, then
generate conformers and quality scores:

```bash
python -m src.import_presplit --task bace
python -m src.prepare_conformers --task bace
```

Replace `bace` with any supported task.

## Pretrained models

Download
[`seyonec/ChemBERTa-zinc-base-v1`](https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1)
to `pretrained/chemberta_zinc_base_v1`:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='seyonec/ChemBERTa-zinc-base-v1', local_dir='pretrained/chemberta_zinc_base_v1')"
```

The Uni-Mol teacher uses the all-hydrogen checkpoint and molecular dictionary:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='dptech/Uni-Mol-Models', local_dir='pretrained/unimol', allow_patterns=['mol_pre_all_h_220816.pt', 'mol.dict.txt'])"
export UNIMOL_WEIGHT_DIR="$PWD/pretrained/unimol"
```

## Training

After preparing a task, extract its Uni-Mol representations, train the teacher,
and distill the student:

```bash
python -m src.extract_unimol_features --task bace
python -m src.train_teacher --task bace
python -m src.train_student --task bace
python -m src.evaluate --task bace --split test
```

Add `--cpu` to feature extraction, training, or evaluation commands to run
without CUDA.

Intermediate features and checkpoints are saved under:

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
