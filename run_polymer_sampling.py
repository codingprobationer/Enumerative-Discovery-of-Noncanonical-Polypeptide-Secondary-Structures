#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# run_polymer_sampling.py
"""
This script performs conformational sampling of polymers by connecting pre-computed
residue structures. It uses the BoltzmannAdaptiveSampler to efficiently explore
the conformational space defined by the rotatable dihedral angles (DOFs) of the polymer.

Key Steps:
1.  Loads residue definitions from `residue_params.py`.
2.  Constructs a polymer by aligning and connecting residues using the Kabsch algorithm.
3.  Defines a `score` function that:
    - Builds a polymer conformation for a given set of dihedral angles.
    - Runs a geometry optimization using an AIMNet2+D4 calculator.
    - Returns the final energy and coordinates.
4.  Uses the `BoltzmannAdaptiveSampler` to find low-energy conformations.
5.  Saves the results (points, values, xyzs) to an HDF5 file.
"""
import argparse
import os
import sys
import itertools
import tqdm
import numpy as np
import h5py
import torch

from multiprocessing import Pool
from timeit import default_timer

from rdkit.Chem.rdmolfiles import SDMolSupplier
from rdkit.Chem.rdMolTransforms import SetDihedralDeg

from ase import Atoms
from ase.units import kcal, mol
from ase.optimize import BFGS
from ase.constraints import FixInternals

# Custom local imports
from align import align
from boltzmann_adaptive_sampler import BoltzmannAdaptiveSampler
from residue_params import residue_params

# Add AIMNet2 directory to Python path
HERE = os.path.dirname(__file__)
AIMNET_DIR = os.path.join(HERE, "AIMNet2")
if AIMNET_DIR not in sys.path:
    sys.path.insert(0, AIMNET_DIR)

from aimnet2calc.calculator import AIMNet2Calculator
from dftd4.ase import DFTD4

def find_jpt(user_path: str | None) -> str:
    """Finds the AIMNet2 model file (.jpt)."""
    if user_path and os.path.isfile(user_path):
        return user_path

    import glob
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

# --- Global Setup ---
# Initialize the AIMNet2+D4 calculator
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = find_jpt(None) # Assuming auto-detection is sufficient
model = torch.jit.load(model_path, map_location=device).to(device).eval()
calculator = DFTD4(xc='wB97x', calc=AIMNet2Calculator(model))

def build_polymer(dihedrals, molecules, residue_definitions):
    """
    Constructs an ASE Atoms object for a polymer chain given a set of dihedral angles.
    """
    dihedrals = np.asarray(dihedrals, dtype=float).flatten()

    molecule_dofs = [residue_definitions[res['name']]['dofs'] for res in residue_definitions]
    expected_dofs = sum(len(d) for d in molecule_dofs)
    if dihedrals.size != expected_dofs:
        raise ValueError(f"Dihedral size mismatch: expected {expected_dofs}, got {dihedrals.size}")

    # Apply dihedral rotations to each residue's molecule object
    dof_offset = 0
    for i, res_def in enumerate(residue_definitions):
        mol = molecules[i]
        dofs = res_def['dofs']
        for j, dof_indices in enumerate(dofs):
            SetDihedralDeg(mol.GetConformer(), *dof_indices, float(dihedrals[dof_offset + j]))
        dof_offset += len(dofs)

    # Get initial positions and atomic numbers
    _positions = [mol.GetConformer().GetPositions() for mol in molecules]
    _numbers = [np.array(res['atoms']) for res in residue_definitions]

    # Align and connect the residues sequentially
    for i in range(len(molecules) - 1):
        res_A = residue_definitions[i]
        res_B = residue_definitions[i+1]

        mapping = (
            res_A['upper_connect_indices'],
            res_B['lower_connect_indices']
        )

        if len(mapping[0]) != 3 or len(mapping[1]) != 3:
             raise ValueError(f"Alignment failed: Residue {res_A['name']} or {res_B['name']} does not have 3 connection indices.")

        _positions[i+1] = align(_positions[i], _positions[i+1], mapping=mapping)

    # --- Assemble the final polymer structure ---
    # The first residue includes its lower cap, the last includes its upper cap.
    # All intermediate residues use only their core atoms.
    final_positions = []
    final_numbers = []

    # First residue (core + lower cap)
    sel_first = residue_definitions[0]['residue_indices'] + residue_definitions[0]['lower_indices']
    final_positions.append(_positions[0][sel_first])
    final_numbers.append(_numbers[0][sel_first])

    # Intermediate residues (core only)
    for i in range(1, len(residue_definitions) - 1):
        sel_core = residue_definitions[i]['residue_indices']
        final_positions.append(_positions[i][sel_core])
        final_numbers.append(_numbers[i][sel_core])

    # Last residue (core + upper cap), if more than one residue
    if len(residue_definitions) > 1:
        sel_last = residue_definitions[-1]['residue_indices'] + residue_definitions[-1]['upper_indices']
        final_positions.append(_positions[-1][sel_last])
        final_numbers.append(_numbers[-1][sel_last])

    # Create the final ASE Atoms object
    atoms = Atoms(
        numbers=np.concatenate(final_numbers),
        positions=np.concatenate(final_positions),
        calculator=calculator
    )

    return atoms

def score_conformation(dihedrals, molecules, residue_definitions):
    """
    Scores a polymer conformation: builds the structure, runs geometry optimization,
    and returns the final energy.
    """
    try:
        atoms = build_polymer(dihedrals, molecules, residue_definitions)
        opt = BFGS(atoms, logfile='/dev/null')
        opt.run(steps=100, fmax=0.01) # Increased fmax for stability
        energy = atoms.get_potential_energy() * (1 / (kcal / mol))

        if not np.isfinite(energy):
            return 1e9 # Return a high energy for failed calculations

        return {
            'point': dihedrals,
            'value': energy,
            'xyz': atoms.get_positions()
        }
    except Exception as e:
        # print(f"Minimization failed for dihedrals {dihedrals}: {e}", file=sys.stderr)
        return {
            'point': dihedrals,
            'value': 1e9, # High energy for failures
            'xyz': np.zeros((1,3)) # Placeholder
        }

def run_sampling(args):
    """Main function to set up and run the polymer sampling."""

    name = '-'.join(f'{res}_{rot}' for res, rot in zip(args.residues, args.rotamers))

    # Load RDKit molecule objects for each residue
    molecules = [SDMolSupplier(f'_rotamers/{res}.sdf', True, False, False)[rot]
                 for res, rot in zip(args.residues, args.rotamers)]

    # Load the corresponding residue parameter definitions
    residue_definitions = [residue_params[res] for res in args.residues]

    dofs = [dof for res_def in residue_definitions for dof in res_def['dofs']]
    dims = len(dofs)

    # Set a reasonable limit for the number of points to sample
    limit_dict = {1: 100, 2: 1000, 3: 5000, 4: 10000, 5: 20000, 6: 30000}
    limit = limit_dict.get(dims, 50000)

    # --- Initial Point Generation ---
    output_h5 = f'_ensembles5/{name}.hdf5'
    os.makedirs('_ensembles5', exist_ok=True)

    if os.path.exists(output_h5):
        with h5py.File(output_h5, 'r') as h5f:
            points = h5f['points'][:]
            values = h5f['values'][:]
            xyzs = h5f['xyzs'][:]
    else:
        # Generate an initial grid of points if no data exists
        grid_points = list(itertools.product(np.linspace(-180, 180, 5), repeat=dims))

        with Pool(args.number_of_threads) as p:
            results = list(tqdm.tqdm(p.starmap(score_conformation, [(p, molecules, residue_definitions) for p in grid_points]), total=len(grid_points)))

        points = np.array([r['point'] for r in results])
        values = np.array([r['value'] for r in results])
        xyzs = np.array([r['xyz'] for r in results], dtype=object) # Use object type for variable length arrays

        # Filter out failed runs before saving
        valid_mask = values < 1e8
        points = points[valid_mask]
        values = values[valid_mask]
        xyzs = xyzs[valid_mask]

    def score_func(dihedrals_batch):
        # Wrapper for the sampler, which expects a function taking a batch of points
        with Pool(args.number_of_threads) as p:
            results = p.starmap(score_conformation, [(d, molecules, residue_definitions) for d in dihedrals_batch])

        # Update HDF5 file with new results
        new_points = np.array([r['point'] for r in results])
        new_values = np.array([r['value'] for r in results])
        new_xyzs = np.array([r['xyz'] for r in results], dtype=object)

        valid_mask = new_values < 1e8
        new_points = new_points[valid_mask]
        new_values = new_values[valid_mask]
        new_xyzs = new_xyzs[valid_mask]

        if len(new_points) > 0:
            with h5py.File(output_h5, 'w') as h5f:
                all_points = np.vstack([points, new_points])
                all_values = np.concatenate([values, new_values])

                # Handling ragged xyz arrays for HDF5
                max_len = max(len(x) for x in xyzs) if len(xyzs)>0 else 0
                max_len_new = max(len(x) for x in new_xyzs) if len(new_xyzs)>0 else 0
                final_max_len = max(max_len, max_len_new)

                padded_xyzs = np.array([np.pad(x, ((0, final_max_len - len(x)), (0, 0))) for x in xyzs]) if len(xyzs)>0 else np.empty((0, final_max_len, 3))
                padded_new_xyzs = np.array([np.pad(x, ((0, final_max_len - len(x)), (0, 0))) for x in new_xyzs]) if len(new_xyzs)>0 else np.empty((0, final_max_len, 3))

                all_xyzs_padded = np.vstack([padded_xyzs, padded_new_xyzs])

                h5f.create_dataset('points', data=all_points)
                h5f.create_dataset('values', data=all_values)
                h5f.create_dataset('xyzs', data=all_xyzs_padded)

        return new_values

    # --- Run the Boltzmann Adaptive Sampler ---
    sampler = BoltzmannAdaptiveSampler(score_func, points, values, kt=3.0, clip=12.0, nthreads=args.number_of_threads)

    print(f"Initial points: {len(sampler.points)}")
    while len(sampler.points) < limit:
        print(f"--- Running sampling round, current points: {len(sampler.points)} / {limit} ---")
        sampler.run()

    print(f"\n[DONE] Sampling complete. Final results saved to {output_h5}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--residues', type=str, nargs='+', required=True, help="List of residue names.")
    parser.add_argument('--rotamers', type=int, nargs='+', required=True, help="List of rotamer indices.")
    parser.add_argument('--number_of_threads', type=int, default=1, help="Number of parallel threads.")
    args = parser.parse_args()

    if len(args.residues) != len(args.rotamers):
        raise ValueError("The number of residues and rotamers must be the same.")

    run_sampling(args)
