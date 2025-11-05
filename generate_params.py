#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# generate_params.py (NH2/COOH caps OK, core-only DOFs, robust anchors 3–4 heavy atoms)

"""
Example:
python generate_params.py \
  --rotamers_dir _rotamers \
  --smiles_csv SMILES_Data.csv \
  --out residue_params.py \
  --lower_def "CC(=O)N" \
  --upper_def "C(=O)NC"
"""

import argparse, os, sys, glob, math
from typing import List, Dict, Set, Tuple

# --- deps ---
try:
    import pandas as pd
except ImportError:
    print("Pandas is required: pip install pandas", file=sys.stderr); sys.exit(1)
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    print("RDKit is required: conda install -c conda-forge rdkit", file=sys.stderr); sys.exit(1)

VDW = {1:1.20, 6:1.70, 7:1.55, 8:1.52, 9:1.47, 15:1.80, 16:1.80, 17:1.75, 35:1.85, 53:1.98}

# ---------- util ----------
def atoms_list(mol): return [a.GetAtomicNum() for a in mol.GetAtoms()]
def bonds_list(mol):
    out=[]
    for b in mol.GetBonds():
        out.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
    return out
def radii_from_atoms(atoms): return [VDW.get(int(z), 1.70) for z in atoms]
def gasteiger(mol):
    try:
        m = Chem.Mol(mol)
        AllChem.ComputeGasteigerCharges(m)
        out=[]
        for a in m.GetAtoms():
            try: out.append(float(a.GetProp('_GasteigerCharge')))
            except: out.append(0.0)
        return out
    except:
        return [0.0]*mol.GetNumAtoms()

def is_heavy(mol, idx): return mol.GetAtomWithIdx(idx).GetAtomicNum() > 1

# ---------- CSV loader ----------
def load_smiles_table(csv_path):
    # Flexible parser: (name, full_smiles) or (name, lower, residue, upper)
    try:
        df = pd.read_csv(csv_path, header=None)
        # Infer header
        if df.shape[1] >= 2 and isinstance(df.iloc[0,0], str) and ('smiles' in str(df.iloc[0,1]).lower() or 'name' in str(df.iloc[0,0]).lower()):
            df = pd.read_csv(csv_path)
    except Exception:
        df = pd.read_csv(csv_path)

    cols_lower = {str(c).strip().lower(): str(c) for c in df.columns}
    name_col = cols_lower.get("name", cols_lower.get("id", cols_lower.get("label")))
    lower_col = cols_lower.get("lower", cols_lower.get("lower_smiles"))
    residue_col = cols_lower.get("residue", cols_lower.get("residue_smiles", cols_lower.get("core")))
    upper_col = cols_lower.get("upper", cols_lower.get("upper_smiles"))

    if name_col and lower_col and residue_col and upper_col:
        df = df.rename(columns={
            cols_lower[name_col]: "name",
            cols_lower[lower_col]: "lower_smiles",
            cols_lower[residue_col]: "residue_smiles",
            cols_lower[upper_col]: "upper_smiles",
        })
        return df[["name","lower_smiles","residue_smiles","upper_smiles"]]

    # (name, full_smiles)
    name_key = df.columns[0]; smi_key = df.columns[1]
    out = pd.DataFrame({"name": df[name_key].astype(str).str.strip(),
                        "full_smiles": df[smi_key].astype(str).str.strip()})
    if df.shape[1] > 2:
        # Join remaining columns as SMILES
        out["full_smiles"] = df.iloc[:,1:].astype(str).apply(
            lambda row: "".join([c for c in row if c and c!='nan']), axis=1
        ).str.strip()
    return out

def split_full_smiles(full, lower_def, upper_def):
    s = str(full).strip()
    if lower_def and upper_def and s.startswith(lower_def) and s.endswith(upper_def) and len(s) > len(lower_def)+len(upper_def):
        core = s[len(lower_def): len(s)-len(upper_def)]
        return lower_def, core, upper_def, True
    return None, None, None, False

# ---------- cap partition ----------
def _mol_from_smarts_or_smiles(pat):
    if not pat: return None
    # SMILES first, then SMARTS
    m = Chem.MolFromSmiles(pat)
    if m is None: m = Chem.MolFromSmarts(pat)
    return m

def cap_indices_with_hydrogens(mol, smi, which='first'):
    if not smi: return []
    pat = _mol_from_smarts_or_smiles(smi)
    if not pat: return []
    matches = mol.GetSubstructMatches(pat, useChirality=False)
    if not matches: return []
    tup = matches[0] if which=='first' else matches[-1]
    idxs=set(tup)
    # Include adjacent hydrogens
    for i in list(idxs):
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            if nb.GetAtomicNum()==1:
                idxs.add(nb.GetIdx())
    return sorted(idxs)

def partition_caps_by_substructure(mol, lower_smiles, upper_smiles):
    lower_idx = cap_indices_with_hydrogens(mol, lower_smiles, which='first') if lower_smiles else []
    upper_idx = cap_indices_with_hydrogens(mol, upper_smiles, which='last')  if upper_smiles else []
    # Prevent overlap
    ls=set(lower_idx); us=set(upper_idx) - ls
    return sorted(ls), sorted(us)

# ---------- anchor selection utils ----------
def _junction_core_atoms(mol, core:Set[int], cap:Set[int]):
    if not core or not cap: return []
    core_hits=set()
    for i in core:
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            if nb.GetIdx() in cap:
                core_hits.add(i); break
    return sorted(core_hits)

def _bfs_heavy_from_sources_within_core(mol, core_set: set[int], sources: list[int]) -> list[int]:
    """BFS from sources (junction atoms) within the core_set.
    Returns a flattened list of heavy atoms by distance (1, 2, 3...)."""
    from collections import deque
    heavy_core = {i for i in core_set if is_heavy(mol, i)}
    seen = set(sources)
    q = deque()
    for s in sources:
        q.append((s, 0))
    layers = {}  # dist -> [indices]

    while q:
        i, d = q.popleft()
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            j = nb.GetIdx()
            if j in seen:
                continue
            if j not in heavy_core:
                continue
            seen.add(j)
            q.append((j, d+1))
            layers.setdefault(d+1, []).append(j)

    # Sort by distance, then by index for stability
    ordered = []
    for dist in sorted(layers.keys()):
        ordered.extend(sorted(layers[dist]))
    return ordered

def _get_connect_indices_from_junction(mol, core_set: set[int], cap_set: set[int]) -> list[int]:
    """Finds 3 heavy-atom anchors for alignment starting from the core atoms bonded to the cap."""
    # Find core atoms directly bonded to the cap
    jcores = _junction_core_atoms(mol, core_set, cap_set)
    if not jcores:
        return []

    # Perform a BFS starting from these junction atoms to find nearby heavy atoms in the core
    bfs_order = _bfs_heavy_from_sources_within_core(mol, core_set, jcores)

    # The anchors are the junction atom itself and the first two heavy atoms found by BFS.
    anchors = jcores + bfs_order

    # Ensure 3 unique heavy atoms
    seen, out = set(), []
    for i in anchors:
        if i not in seen and is_heavy(mol, i):
            out.append(i)
            seen.add(i)
        if len(out) == 3:
            break

    return out

# ---------- core-only torsions (DOFs) ----------
def torsion_quartets_coreonly(mol, core:Set[int]) -> List[List[int]]:
    qs=[]
    ring_atoms = {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}
    for b in mol.GetBonds():
        if b.GetBondType()!=Chem.rdchem.BondType.SINGLE:
            continue
        j,k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if j not in core or k not in core:
            continue
        if b.IsInRing() or (j in ring_atoms) or (k in ring_atoms):
            continue
        j_nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(j).GetNeighbors()
                    if n.GetIdx()!=k and is_heavy(mol, n.GetIdx()) and n.GetIdx() in core and n.GetIdx() not in ring_atoms]
        k_nbrs = [n.GetIdx() for n in mol.GetAtomWithIdx(k).GetNeighbors()
                    if n.GetIdx()!=j and is_heavy(mol, n.GetIdx()) and n.GetIdx() in core and n.GetIdx() not in ring_atoms]
        if not j_nbrs or not k_nbrs:
            continue
        qs.append([j_nbrs[0], j, k, k_nbrs[0]])
    return qs

# ---------- pretty emitter ----------
def _emit_val(v, indent=0):
    if isinstance(v, dict):
        keys=sorted(v.keys())
        s="{\n"
        for k in keys:
            s+=" "*(indent+4)+repr(k)+": "+_emit_val(v[k], indent+4)+",\n"
        s+=" "*(indent)+"}"
        return s
    if isinstance(v,(list,tuple)):
        inner=", ".join(_emit_val(x, indent) for x in v)
        br=("[","]") if isinstance(v,list) else ("(",")")
        return f"{br[0]}{inner}{br[1]}"
    return repr(v)

# ---------- validation ----------
def _validate_entry(key, mol, entry):
    ok = True
    N = mol.GetNumAtoms()
    def _warn(msg):
        nonlocal ok
        ok = False
        print(f"[WARNING] {key}: {msg}", file=sys.stderr)
    if not (len(entry["atoms"])==len(entry["charges"])==len(entry["radii"])==N):
        _warn("Length mismatch for atoms/charges/radii")
    def check_list(name):
        xs = entry[name]
        if any((i<0 or i>=N) for i in xs):
            _warn(f"Index out of bounds in {name}")
        if len(xs)!=len(set(xs)):
            _warn(f"Duplicate index in {name}")
    for name in ["residue_indices","lower_indices","upper_indices","lower_connect_indices","upper_connect_indices"]:
        check_list(name)
    if set(entry["residue_indices"]) & (set(entry["lower_indices"])|set(entry["upper_indices"])) :
        _warn("Residue indices overlap with cap indices")
    core = set(entry["residue_indices"])
    for name in ["lower_connect_indices","upper_connect_indices"]:
        xs = entry[name]
        if entry["lower_smiles"] if "lower" in name else entry["upper_smiles"]:
            if len(xs) < 3:
                _warn(f"{name} requires 3 atoms for alignment, but found {len(xs)}")
        for i in xs:
            if not is_heavy(mol, i):
                _warn(f"Hydrogen index {i} found in {name}")
    return ok

# ---------- main ----------
def main():
    ap=argparse.ArgumentParser(description="SDF + SMILES CSV -> residue_params.py (caps define ends; anchors>=3 heavy; core-only DOFs; ring-excluded)")
    ap.add_argument("--rotamers_dir", default="_rotamers")
    ap.add_argument("--smiles_csv", default="SMILES_Data.csv")
    ap.add_argument("--out", default="residue_params.py")
    ap.add_argument("--lower_def", default="CC(=O)N")
    ap.add_argument("--upper_def", default="C(=O)NC")
    ap.add_argument("--allow_no_caps", action="store_true")
    args=ap.parse_args()

    if not os.path.exists(args.smiles_csv):
        raise FileNotFoundError(args.smiles_csv)
    df = load_smiles_table(args.smiles_csv)

    # Create name-to-parts dictionary
    cols={c.lower() for c in df.columns}
    name2parts={}
    if {"name","lower_smiles","residue_smiles","upper_smiles"} <= cols:
        for _,row in df.iterrows():
            name2parts[str(row["name"]).strip()] = (
                str(row["lower_smiles"]).strip(),
                str(row["residue_smiles"]).strip(),
                str(row["upper_smiles"]).strip(),
            )
    else:
        for _,row in df.iterrows():
            nm=str(row["name"]).strip(); full=str(row["full_smiles"]).strip()
            L,R,U,_ = split_full_smiles(full, args.lower_def, args.upper_def)
            if L is not None:
                name2parts[nm]=(L,R,U)

    paths=sorted(glob.glob(os.path.join(args.rotamers_dir,"*.sdf")))
    if not paths:
        raise FileNotFoundError(f"No SDF files found in: {args.rotamers_dir}")

    generated={}
    cap_ok=0
    for sdf in paths:
        key=os.path.splitext(os.path.basename(sdf))[0]
        try:
            suppl = Chem.SDMolSupplier(sdf, removeHs=False, sanitize=True)
            mol = suppl[0]
            if mol is None:
                print(f"[WARNING] Failed to load SDF: {sdf}", file=sys.stderr); continue
        except Exception as e:
            print(f"[ERROR] {sdf}: {e}", file=sys.stderr); continue

        atoms = atoms_list(mol); bonds = bonds_list(mol)
        charges = gasteiger(mol); radii = radii_from_atoms(atoms)

        lower_smiles, residue_smiles, upper_smiles = name2parts.get(key, ("","",""))
        if not residue_smiles:
            residue_smiles = Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)), canonical=True)
        lower_idx, upper_idx = [], []
        if lower_smiles or upper_smiles:
            lower_idx, upper_idx = partition_caps_by_substructure(mol, lower_smiles, upper_smiles)
        all_cap = set(lower_idx) | set(upper_idx)
        residue_idx = [i for i in range(mol.GetNumAtoms()) if i not in all_cap]
        if lower_idx or upper_idx:
            cap_ok += 1
        else:
            if not args.allow_no_caps:
                print(f"[INFO] {key}: No caps detected, treating entire molecule as residue", file=sys.stderr)

        # --- Select anchor atoms for alignment ---
        core = set(residue_idx); lower = set(lower_idx); upper = set(upper_idx)

        lower_connect = _get_connect_indices_from_junction(mol, core, lower) if lower else []
        upper_connect = _get_connect_indices_from_junction(mol, core, upper) if upper else []

        # core-only torsions
        dofs = torsion_quartets_coreonly(mol, core)

        entry = {
            "dofs": [list(map(int,q)) for q in dofs],
            "atoms": atoms,
            "residue_indices": residue_idx,
            "lower_indices": lower_idx,
            "upper_indices": upper_idx,
            "lower_connect_indices": lower_connect,
            "upper_connect_indices": upper_connect,
            "bonds": bonds,
            "lower_smiles": lower_smiles,
            "residue_smiles": residue_smiles,
            "upper_smiles": upper_smiles,
            "charges": charges,
            "radii": radii,
            "name": key,
            "version": 5,
        }
        _validate_entry(key, mol, entry)
        generated[key] = entry

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("# Auto-generated by generate_params.py\n")
        f.write("residue_params = ")
        f.write(_emit_val(generated))
        f.write("\n")
    print(f"[SUCCESS] {args.out} generated ({len(generated)} total entries, {cap_ok} with caps)")

if __name__=="__main__":
    main()
