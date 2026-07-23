import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np
from tqdm import tqdm

from .data import load_task_bundle
from .utils import set_seed


def _load_rdkit():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    return Chem, AllChem


def build_best_conformer(smiles, n_confs=10, seed=0):
    Chem, AllChem = _load_rdkit()
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol_h = Chem.AddHs(mol, addCoords=False)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed) & 0xFFFFFFFF
        params.useRandomCoords = True
        params.enforceChirality = True
        conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
        if not conf_ids:
            return None

        mmff_props = None
        try:
            mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94")
        except Exception:
            mmff_props = None

        valid = []
        for cid in conf_ids:
            energy = None
            if mmff_props is not None:
                try:
                    AllChem.MMFFOptimizeMolecule(mol_h, confId=cid, mmffVariant="MMFF94")
                    ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
                    if ff is not None:
                        energy = ff.CalcEnergy()
                except Exception:
                    energy = None
            if energy is None:
                try:
                    AllChem.UFFOptimizeMolecule(mol_h, confId=cid)
                    ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
                    if ff is not None:
                        energy = ff.CalcEnergy()
                except Exception:
                    energy = None
            if energy is not None and np.isfinite(energy):
                valid.append((cid, float(energy)))

        if not valid:
            return None

        best_cid, best_energy = min(valid, key=lambda x: x[1])
        conf = mol_h.GetConformer(best_cid)
        coords = conf.GetPositions().tolist()
        atoms = [a.GetSymbol() for a in mol_h.GetAtoms()]

        return {
            "atoms": atoms,
            "coordinates": coords,
            "valid_ratio": len(valid) / max(1, n_confs),
            "energy_per_heavy": best_energy / max(1, mol.GetNumHeavyAtoms()),
        }
    except Exception:
        return None


def _worker_main(smiles, n_confs, seed, out_json):
    item = build_best_conformer(smiles, n_confs=n_confs, seed=seed)
    with open(out_json, "w") as f:
        json.dump(item, f)


def build_best_conformer_safe(smiles, n_confs=10, seed=0, timeout_sec=120):
    project_root = os.path.dirname(os.path.dirname(__file__))
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_json = tmp.name

    cmd = [
        sys.executable, "-m", "src.prepare_conformers",
        "--worker-mode",
        "--worker-smiles", smiles,
        "--n-confs", str(n_confs),
        "--seed", str(seed),
        "--worker-out-json", out_json,
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=project_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or (not os.path.exists(out_json)):
            return None
        with open(out_json, "r") as f:
            return json.load(f)
    except Exception:
        return None
    finally:
        try:
            os.remove(out_json)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default=None)
    parser.add_argument("--data-root", default="data/processed")
    parser.add_argument("--n-confs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--worker-mode", action="store_true")
    parser.add_argument("--worker-smiles", default=None)
    parser.add_argument("--worker-out-json", default=None)
    args = parser.parse_args()

    if args.worker_mode:
        _worker_main(args.worker_smiles, args.n_confs, args.seed, args.worker_out_json)
        return

    set_seed(args.seed)
    bundle = load_task_bundle(args.data_root, args.task, need_conformers=False)
    df = bundle.table.copy()

    conformers = {}
    energies = []
    for uid, smi in tqdm(df[["uid", "smiles"]].itertuples(index=False), total=len(df), desc=args.task):
        item = build_best_conformer_safe(
            str(smi),
            n_confs=args.n_confs,
            seed=args.seed + int(uid),
            timeout_sec=args.timeout_sec,
        )
        if item is None:
            conformers[int(uid)] = {
                "atoms": None,
                "coordinates": None,
                "valid_ratio": 0.0,
                "energy_per_heavy": np.nan,
            }
        else:
            conformers[int(uid)] = item
            energies.append(item["energy_per_heavy"])

    e_min = float(np.nanmin(energies)) if len(energies) > 0 else 0.0
    e_max = float(np.nanmax(energies)) if len(energies) > 0 else 1.0

    q = []
    for uid in df["uid"].tolist():
        item = conformers[int(uid)]
        if item["atoms"] is None:
            q.append(0.0)
            continue
        norm_e = (item["energy_per_heavy"] - e_min) / max(1e-8, e_max - e_min)
        score = 0.5 * item["valid_ratio"] + 0.5 * (1.0 - norm_e)
        q.append(float(np.clip(score, 0.0, 1.0)))

    df["q"] = q

    task_dir = os.path.join(args.data_root, args.task)
    df.to_csv(os.path.join(task_dir, "table.csv"), index=False)
    with open(os.path.join(task_dir, "conformers.pkl"), "wb") as f:
        pickle.dump(conformers, f)

    ok = sum(1 for v in conformers.values() if v["atoms"] is not None)
    print(f"saved -> {task_dir}/conformers.pkl | conformers ok = {ok}/{len(conformers)}")


if __name__ == "__main__":
    main()
