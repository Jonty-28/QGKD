import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .data import load_task_bundle, load_unimol_repr
from .models import TeacherMLP
from .utils import compute_classification_auc, get_device, set_seed


def filter_df_with_repr(df, uid_to_idx):
    keep = df["uid"].map(lambda x: int(x) in uid_to_idx).to_numpy(dtype=bool)
    return df.loc[keep].reset_index(drop=True)


def make_arrays(df, label_cols, uid_to_idx, reprs):
    rows = df["uid"].tolist()
    x = np.stack([reprs[uid_to_idx[int(uid)]] for uid in rows]).astype(np.float32)
    y = df[label_cols].to_numpy(dtype=np.float32)
    mask = (~np.isnan(y)).astype(np.float32)
    y = np.nan_to_num(y, nan=0.0)
    return x, y, mask


def cls_loss(logits, y, mask, pos_weight=None):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--cache-root", default="cache")
    parser.add_argument("--save-root", default="outputs")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.cpu)

    bundle = load_task_bundle(args.data_root, args.task)
    cfg = bundle.task_cfg
    label_cols = cfg["out_label_cols"]
    uid_to_idx, reprs = load_unimol_repr(args.cache_root, args.task)

    full_df = bundle.table.reset_index(drop=True)
    train_df = filter_df_with_repr(full_df[full_df["split"] == "train"].reset_index(drop=True), uid_to_idx)
    valid_df = filter_df_with_repr(full_df[full_df["split"] == "valid"].reset_index(drop=True), uid_to_idx)
    full_with_repr = filter_df_with_repr(full_df, uid_to_idx)

    x_train, y_train, m_train = make_arrays(train_df, label_cols, uid_to_idx, reprs)
    x_valid, y_valid, m_valid = make_arrays(valid_df, label_cols, uid_to_idx, reprs)
    x_full, _, _ = make_arrays(full_with_repr, label_cols, uid_to_idx, reprs)

    model = TeacherMLP(in_dim=x_train.shape[1], n_tasks=len(label_cols)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    pos = (y_train * m_train).sum(axis=0)
    neg = (m_train.sum(axis=0) - pos)
    pos_weight = torch.tensor(neg / np.clip(pos, 1.0, None), dtype=torch.float32, device=device)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(x_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
            torch.tensor(m_train, dtype=torch.float32),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )

    save_dir = os.path.join(args.save_root, args.task)
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, "teacher.pt")

    best_val_loss = 1e9
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb, mb in tqdm(loader, desc=f"teacher {args.task} epoch {epoch}", leave=False):
            xb = xb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)
            logits, _ = model(xb)
            loss = cls_loss(logits, yb, mb, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vx = torch.tensor(x_valid, dtype=torch.float32, device=device)
            vy = torch.tensor(y_valid, dtype=torch.float32, device=device)
            vm = torch.tensor(m_valid, dtype=torch.float32, device=device)
            vlogits, _ = model(vx)
            val_loss = cls_loss(vlogits, vy, vm, pos_weight=pos_weight).item()
            vpred = torch.sigmoid(vlogits).cpu().numpy()
            val_auc = compute_classification_auc(y_valid, vpred, m_valid)

        print(f"epoch={epoch} valid_loss={val_loss:.6f} valid_roc_auc={val_auc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        fx = torch.tensor(x_full, dtype=torch.float32, device=device)
        logits, proj = model(fx)
        logits = logits.cpu().numpy().astype(np.float32)
        proj = proj.cpu().numpy().astype(np.float32)

    n_full = len(full_df)
    n_tasks = len(label_cols)
    proj_dim = proj.shape[1]
    logits_all = np.zeros((n_full, n_tasks), dtype=np.float32)
    proj_all = np.zeros((n_full, proj_dim), dtype=np.float32)

    uid_to_full_pos = {int(uid): i for i, uid in enumerate(full_df["uid"].tolist())}
    for i, uid in enumerate(full_with_repr["uid"].tolist()):
        pos = uid_to_full_pos[int(uid)]
        logits_all[pos] = logits[i]
        proj_all[pos] = proj[i]

    cache_dir = os.path.join(args.cache_root, args.task)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez(
        os.path.join(cache_dir, "teacher_outputs.npz"),
        uids=full_df["uid"].to_numpy(dtype=np.int64),
        logits=logits_all,
        proj=proj_all,
    )
    print(f"saved -> {ckpt_path}")
    print(f"saved -> {os.path.join(cache_dir, 'teacher_outputs.npz')}")


if __name__ == "__main__":
    main()
