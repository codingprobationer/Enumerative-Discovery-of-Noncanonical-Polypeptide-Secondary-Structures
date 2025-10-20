import argparse
import os
import sys
import itertools
import tqdm
from timeit import default_timer

from multiprocessing import Pool

from nerf import align

from rdkit.Chem.rdmolfiles import SDMolSupplier
from rdkit.Chem.rdMolTransforms import SetDihedralDeg

from ase import Atoms
from ase.units import kcal, mol
from ase.optimize import BFGS, GPMin, FIRE
from ase.constraints import FixInternals

import torch
from aimnet import load_AIMNetSMD, load_AIMNetSMD_ens, AIMNetCalculator
from dftd4.ase import DFTD4

if torch.cuda.is_available():
    model = load_AIMNetSMD_ens().cuda()
else:
    model = load_AIMNetSMD_ens()

calculator = DFTD4(xc='wB97x', calc=AIMNetCalculator(model))

import numpy as np
import scipy as sp
import h5py

from boltzmann_adaptive_sampler import BoltzmannAdaptiveSampler
from acid_params import acid_params
from base_params import base_params


parser = argparse.ArgumentParser()
parser.add_argument('--residues', type=str, nargs='+')
parser.add_argument('--rotamers', type=int, nargs='+')
parser.add_argument('--number_of_threads', type=int, default=1)

args = parser.parse_args()

RESIDUES = args.residues
ROTAMERS = args.rotamers
NUMBER_OF_THREADS = args.number_of_threads

name = '-'.join(f'{residue}_{rotamer}' for residue, rotamer in zip(RESIDUES, ROTAMERS))
molecules = [SDMolSupplier(f'_rotamers/{residue}.sdf', True, False, False)[rotamer] for residue, rotamer
in zip(RESIDUES, ROTAMERS)]


if RESIDUES[0][-1] == "C":
    residue_params = acid_params
elif RESIDUES[0][-1] == "N":
    residue_params = base_params
print(RESIDUES)
molecule_dofs = [residue_params[residue]['dofs'] for residue in RESIDUES]
dofs = [dof for dofs in molecule_dofs for dof in dofs]


dims = len(dofs)
polymer_length = len(RESIDUES)

limit_dict = {
    1 : 100,
    2 : 1000,
    3 : 10000,
    4 : 100000,
    5 : 100000,
    6 : 100000,
}
limit = limit_dict[dims]

def build(dihedrals):
    
     # --- make dihedrals always a 1D float array of length = num_dofs ---
    dihedrals = np.asarray(dihedrals, dtype=float)
    if dihedrals.ndim == 0:          # e.g., numpy scalar
        dihedrals = dihedrals[None]
    dihedrals = dihedrals.reshape(-1) # flatten to (dims,)

    expected = sum(len(d) for d in molecule_dofs)  # total DOFs
    if dihedrals.size != expected:
        raise ValueError(
            f"[build] dihedrals size mismatch: got {dihedrals.size}, expected {expected}"
        )

    for (molecule, dof), dihedral in zip([[molecule, dof] for molecule, dofs in zip(molecules, molecule_dofs) for dof in dofs], dihedrals):
        SetDihedralDeg(molecule.GetConformer(), *dof, float(dihedral))
    _positions = [molecule.GetConformer().GetPositions() for molecule in molecules]
    _numbers = [np.array(residue_params[residue]['atoms']) for residue in RESIDUES]
    # for (molecule, dof), angle in zip(
    #     [[molecule, dof] for molecule, dofs in zip(molecules, molecule_dofs) for dof in dofs],
    #     dihedrals
    # ):
    #     SetDihedralDeg(molecule.GetConformer(), *dof, float(angle))
    
    # for (molecule, dof), dihedral in zip([[molecule, dof] for molecule, dofs in zip(molecules, molecule_dofs) for dof in dofs], dihedrals):
        # SetDihedralDeg(molecule.GetConformer(), *dof, float(dihedral))

    _positions = [molecule.GetConformer().GetPositions() for molecule in molecules]
    _numbers = [np.array(residue_params[residue]['atoms']) for residue in RESIDUES]

    # upper_connect_indices = [residue_params[residue]['upper_connect_indices'] for residue in RESIDUES]
    # lower_connect_indices = [residue_params[residue]['lower_connect_indices'] for residue in RESIDUES]
    
    for i in range(polymer_length-1):
        _positions[i+1] = align(_positions[i], _positions[i+1], mapping=(upper_connect_indices[i],
lower_connect_indices[i+1]))
    
    selections = [residue_params[residue]['residue_indices'] for residue in RESIDUES]
    
    #selections[0] = residue_params[RESIDUES[0]]['lower_indices'] + selections[0]
    #selections[-1] = selections[-1] + residue_params[RESIDUES[-1]]['upper_indices']
    
    
   
    positions = np.concatenate([position[selection] for position, selection in zip(_positions, selections)])
    numbers = np.concatenate([number[selection] for number, selection in zip(_numbers, selections)])


   
    positions = np.concatenate([positions[np.where(numbers != 1)], positions[np.where(numbers == 1)]])


    numbers = np.concatenate([numbers[np.where(numbers != 1)], numbers[np.where(numbers == 1)]])

    
    atoms = Atoms(numbers=numbers, positions=positions, calculator=calculator)
    
    atom_map = {}
    for i, position in enumerate(_positions):
        for j, point in enumerate(position):
            delta = np.linalg.norm(positions - point, axis=-1)
            atom_map[i,j] = np.argmin(delta) if np.min(delta) < 0.1 and _numbers[i][j] == numbers[np.argmin(delta)] else None

    bonds = {tuple(atom_map[i,j] for j in bond) for i, residue in enumerate(RESIDUES) for bond in
residue_params[residue]['bonds'] if all([atom_map[i,j] is not None for j in bond])}
    dihedrals = [[atom_map[i,j] for j in dof] for i, dofs in enumerate(molecule_dofs) for dof in dofs]

    

    atoms.set_constraint(FixInternals(
        bonds=[[atoms.get_distance(*bond), bond] for bond in bonds],
        #dihedrals_deg=[[np.radians(atoms.get_dihedral(*dihedral)), dihedral] for dihedral in dihedrals],
        dihedrals_deg=[[atoms.get_dihedral(*dihedral), dihedral] for dihedral in dihedrals],
        epsilon=0.03
    ))

    return atoms


def score(dihedrals):
    atoms = build(dihedrals)
    # atoms.write(f'_temp/{name}_premin.pdb', append=True)
    try:
        #if np.max(np.linalg.norm(np.nan_to_num(atoms.get_forces()), axis=-1)) * (1/(kcal/mol)) < 1000.0:
        opt = BFGS(atoms, logfile='/dev/null')
        opt.run(steps=99, fmax=0.005)
    except:
        print(f'FAILED MINIMIZE: {dihedrals}')
    # atoms.write(f'_temp/{name}_postmin.pdb', append=True)
    
    results = {
        'point' : dihedrals,
        'value' : np.nan_to_num(atoms.get_total_energy())[0] * (1/(kcal/mol)),
        'xyz' : atoms.positions
    }

    return results

def scores(dihedrals_array):
    dihedrals_array = dihedrals_array[0]
    
    results = score(dihedrals_array)
    # #Multiprocessing (Pool)
    # with Pool(NUMBER_OF_THREADS) as p:
    #     results = np.array(list(tqdm.tqdm(p.imap(score, dihedrals_array), total=len(dihedrals_array))))

    points = np.array([r['point'] for r in results])
    values = np.array([r['value'] for r in results])
    xyzs = np.array([r['xyz'] for r in results])


    if os.path.exists(f'_ensembles5/{name}.hdf5'):
        with h5py.File(f'_ensembles5/{name}.hdf5', 'r') as hdf5_file:
            points = np.concatenate([hdf5_file['points'][:], points])
            values = np.concatenate([hdf5_file['values'][:], values])
            xyzs = np.concatenate([hdf5_file['xyzs'][:], xyzs])

    with h5py.File(f'_ensembles5/{name}.hdf5', 'w') as hdf5_file:
        hdf5_file.create_dataset('points', data=points, dtype=np.dtype('float32'))
        hdf5_file.create_dataset('values', data=values, dtype=np.dtype('float32'))
        hdf5_file.create_dataset('xyzs', data=xyzs, dtype=np.dtype('float32'))

    return np.array([r['value'] for r in results])

if os.path.exists(f'_ensembles5/{name}.hdf5'):
    with h5py.File(f'_ensembles5/{name}.hdf5', 'r') as hdf5_file:
        points = hdf5_file['points'][:]
        values = hdf5_file['values'][:]
else:
    points = np.array(list(itertools.product(np.linspace(*(-180, 180), 7, endpoint=True), repeat=dims)))
    values = scores(points)

sampler = BoltzmannAdaptiveSampler(scores, points, values, kt=3.0, clip=12.0,
nthreads=NUMBER_OF_THREADS)

print(len(sampler.points))

while len(sampler.points) < limit:
    sampler.run()