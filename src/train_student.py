import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .data import load_task_bundle, load_teacher_outputs
from .models import ChemBERTaStudent
from .utils import compute_classification_auc, get_device, set_seed


class StudentDataset(Dataset):
    def __init__(self, df, label_cols, teacher_uid_to_idx, teacher_logits, teacher_proj):
        self.df = df.reset_index(drop=True)
        self.label_cols = label_cols
        self.teacher_uid_to_idx = teacher_uid_to_idx
        self.teacher_logits = teacher_logits
        self.teacher_proj = teacher_proj

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        uid = int(row["uid"])
        t_idx = self.teacher_uid_to_idx[uid]
        y = row[self.label_cols].to_numpy(dtype=np.float32)
        mask = (~np.isnan(y)).astype(np.float32)
        y = np.nan_to_num(y, nan=0.0)
        return {
            "smiles": str(row["smiles"]),
            "y": y,
            "mask": mask,
            "q": np.float32(row["q"]),
            "t_logits": self.teacher_logits[t_idx],
            "t_proj": self.teacher_proj[t_idx],
        }


def collate_fn(batch):
    smiles = [b["smiles"] for b in batch]
    y = torch.tensor(np.stack([b["y"] for b in batch]), dtype=torch.float32)
    mask = torch.tensor(np.stack([b["mask"] for b in batch]), dtype=torch.float32)
    q = torch.tensor(np.stack([b["q"] for b in batch]), dtype=torch.float32)
    t_logits = torch.tensor(np.stack([b["t_logits"] for b in batch]), dtype=torch.float32)
    t_proj = torch.tensor(np.stack([b["t_proj"] for b in batch]), dtype=torch.float32)
    return smiles, y, mask, q, t_logits, t_proj


def cls_loss(logits, y, mask, pos_weight=None):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def kd_loss(logits_s, logits_t, mask, q, tau=2.0):
    p_s = torch.sigmoid(logits_s / tau)
    p_t = torch.sigmoid(logits_t / tau)
    loss = F.binary_cross_entropy(p_s, p_t, reduction="none")
    q = q.unsqueeze(1)
    return (loss * mask * q).sum() / (mask * q).sum().clamp_min(1.0)


def rep_loss(proj_s, proj_t, q):
    loss = ((proj_s - proj_t) ** 2).mean(dim=1)
    return (loss * q).sum() / q.sum().clamp_min(1.0)


def eval_split(model, df, label_cols, teacher_uid_to_idx, teacher_logits, teacher_proj, batch_size, device, pos_weight):
    ds = StudentDataset(df, label_cols, teacher_uid_to_idx, teacher_logits, teacher_proj)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    model.eval()

    preds, ys, masks = [], [], []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for smiles, y, mask, q, t_logits, t_proj in loader:
            y = y.to(device)
            mask = mask.to(device)
            q = q.to(device)
            t_logits = t_logits.to(device)
            t_proj = t_proj.to(device)

            logits_s, proj_s = model(smiles, device)
            sup = cls_loss(logits_s, y, mask, pos_weight=pos_weight)
            kd = kd_loss(logits_s, t_logits, mask, q)
            rep = rep_loss(proj_s, t_proj, q)
            loss = sup + 1.0 * kd + 0.2 * rep

            total_loss += loss.item()
            n_batches += 1

            preds.append(torch.sigmoid(logits_s).cpu().numpy())
            ys.append(y.cpu().numpy())
            masks.append(mask.cpu().numpy())

    pred = np.concatenate(preds, axis=0)
    y = np.concatenate(ys, axis=0)
    mask = np.concatenate(masks, axis=0)
    auc = compute_classification_auc(y, pred, mask)
    return total_loss / max(1, n_batches), auc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--cache-root", default="cache")
    parser.add_argument("--save-root", default="outputs")
    parser.add_argument("--student-model-path", default="pretrained/chemberta_zinc_base_v1")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.cpu)

    bundle = load_task_bundle(args.data_root, args.task)
    cfg = bundle.task_cfg
    label_cols = cfg["out_label_cols"]
    table = bundle.table.reset_index(drop=True)

    teacher_uid_to_idx, teacher_logits, teacher_proj = load_teacher_outputs(args.cache_root, args.task)

    train_df = table[table["split"] == "train"].reset_index(drop=True)
    valid_df = table[table["split"] == "valid"].reset_index(drop=True)

    train_ds = StudentDataset(train_df, label_cols, teacher_uid_to_idx, teacher_logits, teacher_proj)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    y_train = train_df[label_cols].to_numpy(dtype=np.float32)
    m_train = (~np.isnan(y_train)).astype(np.float32)
    y_train_fill = np.nan_to_num(y_train, nan=0.0)
    pos = (y_train_fill * m_train).sum(axis=0)
    neg = (m_train.sum(axis=0) - pos)
    pos_weight = torch.tensor(neg / np.clip(pos, 1.0, None), dtype=torch.float32, device=device)

    model = ChemBERTaStudent(args.student_model_path, n_tasks=len(label_cols)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    save_dir = os.path.join(args.save_root, args.task)
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, "student.pt")

    best_val_loss = 1e9
    for epoch in range(1, args.epochs + 1):
        model.train()
        for smiles, y, mask, q, t_logits, t_proj in tqdm(train_loader, desc=f"student {args.task} epoch {epoch}", leave=False):
            y = y.to(device)
            mask = mask.to(device)
            q = q.to(device)
            t_logits = t_logits.to(device)
            t_proj = t_proj.to(device)

            logits_s, proj_s = model(smiles, device)
            sup = cls_loss(logits_s, y, mask, pos_weight=pos_weight)
            kd = kd_loss(logits_s, t_logits, mask, q)
            rep = rep_loss(proj_s, t_proj, q)
            loss = sup + 1.0 * kd + 0.2 * rep

            opt.zero_grad()
            loss.backward()
            opt.step()

        val_loss, val_auc = eval_split(
            model,
            valid_df,
            label_cols,
            teacher_uid_to_idx,
            teacher_logits,
            teacher_proj,
            args.batch_size,
            device,
            pos_weight,
        )
        print(f"epoch={epoch} valid_loss={val_loss:.6f} valid_roc_auc={val_auc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)

    print(f"saved -> {ckpt_path}")


if __name__ == "__main__":
    main()
