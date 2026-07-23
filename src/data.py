import os
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .tasks import TASKS


def load_task_bundle(data_root, task, need_conformers=False):
    if task not in TASKS:
        choices = ", ".join(sorted(TASKS))
        raise ValueError(f"unknown task {task!r}; choose one of: {choices}")

    task_dir = os.path.join(data_root, task)
    table_path = os.path.join(task_dir, "table.csv")
    if not os.path.isfile(table_path):
        raise FileNotFoundError(f"missing {table_path}")
    table = pd.read_csv(table_path)

    conformers = None
    if need_conformers:
        conf_path = os.path.join(task_dir, "conformers.pkl")
        if not os.path.isfile(conf_path):
            raise FileNotFoundError(f"missing {conf_path}")
        with open(conf_path, "rb") as f:
            conformers = pickle.load(f)

    return SimpleNamespace(
        task_cfg=TASKS[task],
        table=table,
        conformers=conformers,
    )


def load_unimol_repr(cache_root, task):
    path = os.path.join(cache_root, task, "unimol_repr.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing {path}")
    with np.load(path) as obj:
        uids = obj["uids"].astype(np.int64)
        reprs = obj["reprs"].astype(np.float32)
    if len(uids) != len(reprs):
        raise ValueError(f"mismatched uids and representations in {path}")
    uid_to_idx = {int(uid): i for i, uid in enumerate(uids.tolist())}
    return uid_to_idx, reprs


def load_teacher_outputs(cache_root, task):
    path = os.path.join(cache_root, task, "teacher_outputs.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing {path}")
    with np.load(path) as obj:
        uids = obj["uids"].astype(np.int64)
        logits = obj["logits"].astype(np.float32)
        proj = obj["proj"].astype(np.float32)
    if len(uids) != len(logits) or len(uids) != len(proj):
        raise ValueError(f"mismatched teacher output rows in {path}")
    uid_to_idx = {int(uid): i for i, uid in enumerate(uids.tolist())}
    return uid_to_idx, logits, proj
