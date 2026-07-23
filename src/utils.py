import os
import random

import numpy as np
from sklearn.metrics import roc_auc_score


def set_seed(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(force_cpu: bool = False):
    import torch

    if force_cpu or (not torch.cuda.is_available()):
        return torch.device("cpu")
    return torch.device("cuda")


def compute_classification_auc(y_true, y_pred, mask):
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)

    vals = []
    for j in range(y_true.shape[1]):
        m = mask[:, j] > 0
        if m.sum() == 0:
            continue
        yy = y_true[m, j]
        pp = y_pred[m, j]
        if len(np.unique(yy)) < 2:
            continue
        vals.append(roc_auc_score(yy, pp))
    if len(vals) == 0:
        return float("nan")
    return float(np.mean(vals))
