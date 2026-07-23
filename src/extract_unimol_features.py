import argparse
import os

import numpy as np
from unimol_tools import UniMolRepr

from .data import load_task_bundle
from .utils import set_seed


def extract_repr_array(out):
    if isinstance(out, dict):
        for key in ["cls_repr", "molecule_repr", "repr", "mol_repr", "features", "atomic_reprs"]:
            if key in out:
                arr = np.asarray(out[key], dtype=np.float32)
                if arr.ndim >= 2:
                    return arr
        first_key = next(iter(out.keys()))
        return np.asarray(out[first_key], dtype=np.float32)

    if isinstance(out, np.ndarray):
        return out.astype(np.float32, copy=False)

    if isinstance(out, list):
        try:
            arr = np.asarray(out, dtype=np.float32)
            if arr.ndim >= 2:
                return arr
        except Exception:
            pass

    raise TypeError(f"Unsupported Uni-Mol output type: {type(out)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--cache-root", default="cache")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)

    weight_dir = os.environ.get("UNIMOL_WEIGHT_DIR", None)
    if not weight_dir:
        raise EnvironmentError("UNIMOL_WEIGHT_DIR is not set")
    if not os.path.isfile(os.path.join(weight_dir, "mol_pre_all_h_220816.pt")):
        raise FileNotFoundError("missing mol_pre_all_h_220816.pt in UNIMOL_WEIGHT_DIR")
    if not os.path.isfile(os.path.join(weight_dir, "mol.dict.txt")):
        raise FileNotFoundError("missing mol.dict.txt in UNIMOL_WEIGHT_DIR")

    bundle = load_task_bundle(args.data_root, args.task, need_conformers=True)
    df = bundle.table
    conformers = bundle.conformers

    uids, atoms, coords = [], [], []
    for uid in df["uid"].tolist():
        item = conformers[int(uid)]
        if item["atoms"] is None:
            continue
        uids.append(int(uid))
        atoms.append(item["atoms"])
        coords.append(item["coordinates"])

    if not uids:
        raise ValueError(f"no valid conformers found for task {args.task!r}")

    model = UniMolRepr(
        data_type="molecule",
        batch_size=args.batch_size,
        remove_hs=False,
        use_cuda=not args.cpu,
    )
    out = model.get_repr({"atoms": atoms, "coordinates": coords})
    reprs = extract_repr_array(out)
    if len(reprs) != len(uids):
        raise ValueError(
            f"Uni-Mol returned {len(reprs)} representations for {len(uids)} molecules"
        )

    save_dir = os.path.join(args.cache_root, args.task)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "unimol_repr.npz")
    np.savez(save_path, uids=np.asarray(uids, dtype=np.int64), reprs=reprs.astype(np.float32))
    print(f"saved -> {save_path} | shape={reprs.shape}")


if __name__ == "__main__":
    main()
