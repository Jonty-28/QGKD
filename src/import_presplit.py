import argparse
import os

import numpy as np
import pandas as pd

from .tasks import TASKS


def find_first_existing(columns, candidates):
    cols = set(columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def load_one_split(path, split_name, cfg):
    df = pd.read_csv(path)

    smiles_col = find_first_existing(df.columns, cfg["smiles_candidates"])
    if smiles_col is None:
        raise ValueError(f"cannot find smiles column in {path}")

    out = pd.DataFrame()
    out["smiles"] = df[smiles_col].astype(str)

    for src_candidates, dst_col in zip(cfg["label_candidates"], cfg["out_label_cols"]):
        src_col = find_first_existing(df.columns, src_candidates)
        if src_col is None:
            raise ValueError(f"cannot find label column for {dst_col} in {path}")
        out[dst_col] = pd.to_numeric(df[src_col], errors="coerce")

    out["split"] = split_name
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TASKS.keys()))
    parser.add_argument("--split-root", default="data/molformer_splits")
    parser.add_argument("--out-root", default="data/processed")
    args = parser.parse_args()

    cfg = TASKS[args.task]
    task_root = os.path.join(args.split_root, args.task)

    train_path = os.path.join(task_root, "train.csv")
    val_path = os.path.join(task_root, "valid.csv")
    test_path = os.path.join(task_root, "test.csv")

    train_df = load_one_split(train_path, "train", cfg)
    val_df = load_one_split(val_path, "valid", cfg)
    test_df = load_one_split(test_path, "test", cfg)

    df = pd.concat([train_df, val_df, test_df], axis=0, ignore_index=True)
    df.insert(0, "uid", np.arange(len(df), dtype=np.int64))
    df["q"] = 0.0

    out_dir = os.path.join(args.out_root, args.task)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "table.csv")
    df.to_csv(out_path, index=False)

    for split in ["train", "valid", "test"]:
        n = int((df["split"] == split).sum())
        print(f"[{args.task}] {split}: {n}")

    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
