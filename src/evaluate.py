import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import load_task_bundle
from .models import ChemBERTaStudent
from .utils import compute_classification_auc, get_device


class EvalDataset(Dataset):
    def __init__(self, df, label_cols):
        self.df = df.reset_index(drop=True)
        self.label_cols = label_cols

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        y = row[self.label_cols].to_numpy(dtype=np.float32)
        mask = (~np.isnan(y)).astype(np.float32)
        y = np.nan_to_num(y, nan=0.0)
        return str(row["smiles"]), y, mask


def collate_fn(batch):
    smiles = [b[0] for b in batch]
    y = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.float32)
    mask = torch.tensor(np.stack([b[2] for b in batch]), dtype=torch.float32)
    return smiles, y, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--save-root", default="outputs")
    parser.add_argument("--student-model-path", default="pretrained/chemberta_zinc_base_v1")
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = get_device(args.cpu)
    bundle = load_task_bundle(args.data_root, args.task)
    label_cols = bundle.task_cfg["out_label_cols"]

    df = bundle.table[bundle.table["split"] == args.split].reset_index(drop=True)
    ds = EvalDataset(df, label_cols)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    ckpt_path = os.path.join(args.save_root, args.task, "student.pt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"missing {ckpt_path}")

    model = ChemBERTaStudent(args.student_model_path, n_tasks=len(label_cols)).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    preds, ys, masks = [], [], []
    with torch.no_grad():
        for smiles, y, mask in loader:
            logits, _ = model(smiles, device)
            preds.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(y.numpy())
            masks.append(mask.numpy())

    pred = np.concatenate(preds, axis=0)
    y = np.concatenate(ys, axis=0)
    mask = np.concatenate(masks, axis=0)
    auc = compute_classification_auc(y, pred, mask)

    msg = f"{args.task} {args.split} roc_auc = {auc:.6f}"
    print(msg)


if __name__ == "__main__":
    main()
