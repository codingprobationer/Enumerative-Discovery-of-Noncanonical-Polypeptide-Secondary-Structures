#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# run_residue_sampling_dof0.py
"""
This script is dedicated to residues with zero degrees of freedom (DOF=0).
It saves the xyz coordinates in the original SDF index order.

- The AIMNet2Calculator is used directly via its __call__ method with a dictionary
  of {'coord', 'numbers', 'charge'}.
- Output is an HDF5 file containing:
    - points (empty, for compatibility)
    - values (kcal/mol)
    - xyzs (N, Nat, 3, float32)
    - Z (atomic numbers, int32)
"""
"""
Usage:
python run_residue_sampling_dof0.py \
    --residue GLY --rotamer 0 \
    --outdir _ensembles5
"""

import os
import sys
import glob
import argparse
import numpy as np
import h5py
import torch
from rdkit import Chem
from rdkit.Chem.rdmolfiles import SDMolSupplier

# Set BLAS threads to ensure reproducibility and speed.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Add AIMNet2 directory to Python path.
HERE = os.path.dirname(__file__)
AIMNET_DIR = os.path.join(HERE, "AIMNet2")
if AIMNET_DIR not in sys.path:
    sys.path.insert(0, AIMNET_DIR)

from aimnet2calc.calculator import AIMNet2Calculator
from residue_params import residue_params as RP

EV_PER_KCALMOL = 1.0 / 23.060548  # Conversion factor for eV to kcal/mol

def find_jpt(user_path: str | None) -> str:
    """Finds the AIMNet2 model file (.jpt)."""
    if user_path and os.path.isfile(user_path):
        return user_path

    search_roots = [
        os.path.join(HERE, "AIMNet2", "assets"),
        os.path.join(HERE, "assets"),
        os.path.join(HERE, "AIMNet2", "aimnet-model-zoo", "aimnet2"),
        HERE,
    ]

    candidates = []
    for root in search_roots:
        if os.path.isdir(root):
            candidates.extend(glob.glob(os.path.join(root, "**", "*.jpt"), recursive=True))

    if not candidates:
        raise FileNotFoundError("Could not find the .jpt model file. Please specify with --model_path.")

    return sorted(set(candidates), key=lambda p: (len(p), p))[0]

def eval_energy_kcal(calc: AIMNet2Calculator, Z: np.ndarray, P: np.ndarray) -> float | None:
    """Calculates energy using the AIMNet2Calculator directly."""
    data = {
        "coord": torch.tensor(P.astype(np.float32)),
        "numbers": torch.tensor(Z.astype(np.int64)),
        "charge": 0.0,
    }

    result = calc(data)
    energy_ev = None

    if isinstance(result, dict):
        for key in ("energy", "energy_total", "E", "y"):
            if key in result:
                try:
                    energy_ev = float(result[key])
                    break
                except (ValueError, TypeError):
                    continue
    else:
        try:
            energy_ev = float(result)
        except (ValueError, TypeError):
            return None

    if energy_ev is None or not np.isfinite(energy_ev):
        return None

    return float(energy_ev / EV_PER_KCALMOL)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--residue", required=True, help="Residue name (e.g., GLY).")
    parser.add_argument("--rotamer", type=int, default=0, help="Rotamer index to use.")
    parser.add_argument("--model_path", type=str, default=None, help="Path to the AIMNet2 .jpt model file.")
    parser.add_argument("--outdir", default="_ensembles5", help="Output directory for HDF5 files.")
    args = parser.parse_args()

    if args.residue not in RP:
        raise KeyError(f"Parameters for residue '{args.residue}' not found in residue_params.")

    # Load the AIMNet2 model.
    model_path = find_jpt(args.model_path)
    print(f"Found model file: {model_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(model_path, map_location=device).to(device).eval()
    calculator = AIMNet2Calculator(model)

    # Load the specified rotamer from the SDF file.
    sdf_path = os.path.join("_rotamers", f"{args.residue}.sdf")
    suppl = SDMolSupplier(sdf_path, sanitize=True, removeHs=False, strictParsing=False)
    mol = suppl[args.rotamer]
    if mol is None:
        raise ValueError(f"Failed to load molecule from SDF: {sdf_path} (rotamer index: {args.rotamer})")

    conformer = mol.GetConformer()
    atomic_numbers = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=np.int64)
    positions = np.array(conformer.GetPositions(), dtype=np.float64)

    print(f"[INFO] Processing residue={args.residue}, rotamer={args.rotamer}, natoms={len(atomic_numbers)}")

    energy = eval_energy_kcal(calculator, atomic_numbers, positions)
    if energy is None:
        raise RuntimeError("Energy evaluation failed.")

    # Create the output directory and save the results to an HDF5 file.
    os.makedirs(args.outdir, exist_ok=True)
    output_path = os.path.join(args.outdir, f"{args.residue}_{args.rotamer}.hdf5")

    with h5py.File(output_path, "w") as h5:
        h5.create_dataset("points", data=np.zeros((1, 0), np.float32))  # DOF=0
        h5.create_dataset("values", data=np.array([energy], np.float32))
        h5.create_dataset("xyzs", data=positions.reshape(1, len(atomic_numbers), 3).astype(np.float32))
        h5.create_dataset("Z", data=atomic_numbers.astype(np.int32))
        h5.attrs["residue"] = args.residue
        h5.attrs["rotamer_index"] = int(args.rotamer)
        h5.attrs["dof"] = 0
        h5.attrs["atom_order"] = "original"

    print(f"[DONE] Saved to {output_path} with energy = {energy:.3f} kcal/mol")

if __name__ == "__main__":
    main()
