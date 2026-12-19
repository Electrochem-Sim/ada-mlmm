import warnings
import gc
import numpy as np
import pymatgen.core as mg
from CifFile import ReadCif
from ase.io import read, write
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifParser
from collections import defaultdict

warnings.filterwarnings('ignore')


def ensure_data(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    if not lines[1].strip().startswith('data_'):
        lines.insert(1, 'data_struc\n')
        with open(file_path, 'w') as file:
            file.writelines(lines)


def ase_format(mof):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mof_temp = mg.Structure.from_file(mof)
            mof_temp.to(filename=mof, fmt="cif")
            struc = read(mof)
            write(mof, struc)
    except Exception:
        try:
            struc = read(mof)
            write(mof, struc)
            print('Reading by ase: ' + mof)
        except Exception:
            ensure_data(mof)


periodic_table_symbols = [
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg',
    'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr',
    'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr',
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'In', 'Sn', 'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
    'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf',
    'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po',
    'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm',
    'Bk', 'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs',
    'Mt', 'Ds', 'Rg', 'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og'
]


def CIF2json(atoms):
    """
    Convert an ASE Atoms object into PACMAN graph data.

    Memory-safe changes:
      - Avoid keeping unnecessary Python lists longer than needed.
      - Return compact numpy arrays with explicit dtypes.
      - Drop large temporary neighbor arrays before returning.
    """
    structure = atoms
    struct = AseAtomsAdaptor.get_structure(atoms)

    _c_index, _n_index, _, n_distance = struct.get_neighbor_list(r=6, numerical_tol=0, exclude_self=True)
    _c_index = np.asarray(_c_index, dtype=np.int64)
    _n_index = np.asarray(_n_index, dtype=np.int64)
    n_distance = np.asarray(n_distance, dtype=np.float32)

    nonmax_chunks = []
    for i in range(len(structure)):
        idx_i = np.nonzero(_c_index == i)[0]
        idx_sorted = np.argsort(n_distance[idx_i])[:200]
        nonmax_chunks.append(idx_i[idx_sorted])

    if nonmax_chunks:
        _nonmax_idx = np.concatenate(nonmax_chunks).astype(np.int64, copy=False)
    else:
        _nonmax_idx = np.empty((0,), dtype=np.int64)

    index1 = _c_index[_nonmax_idx].astype(np.int64, copy=False)
    index2 = _n_index[_nonmax_idx].astype(np.int64, copy=False)
    dij = n_distance[_nonmax_idx].astype(np.float32, copy=False)

    try:
        elements = [str(site.specie) for site in struct.sites]
    except Exception:
        elements = [str(site.species) for site in struct.sites]

    numbers = np.asarray([periodic_table_symbols.index(ele) + 1 for ele in elements], dtype=np.int64)
    nn_num = np.bincount(index1, minlength=len(structure)).astype(np.float32, copy=False)

    data = {
        "rcut": 6.0,
        "numbers": numbers,
        "index1": index1,
        "index2": index2,
        "dij": dij,
        "nn_num": nn_num,
    }

    del _c_index, _n_index, n_distance, nonmax_chunks, _nonmax_idx, elements
    gc.collect()
    return data


def pre4pre(atoms):
    structure = AseAtomsAdaptor.get_structure(atoms)
    coords = structure.frac_coords
    pos = np.asarray(coords, dtype=np.float32)
    return pos.tolist()


def n_atom(mof):
    structure = mg.Structure.from_file(mof)
    name = mof.split('.cif')[0]
    try:
        elements = [str(site.specie) for site in structure.sites]
    except Exception:
        elements = [str(site.species) for site in structure.sites]
    print("number of atoms of " + name + ": ", len(elements))
    return len(elements)


def average_and_replace(numbers, di):
    groups = defaultdict(list)
    for i, number in enumerate(numbers):
        if di == 3:
            key = format(number, '.3f')
        elif di == 2:
            key = format(number, '.2f')
        else:
            key = str(number)
        groups[key].append(i)
    for key, indices in groups.items():
        avg = sum(numbers[i] for i in indices) / len(indices)
        for i in indices:
            numbers[i] = avg
    return numbers


def write4cif(mof, chg, digits, atom_type, neutral, charge_type, keep_connect):
    name = mof.split('.cif')[0]
    chg = chg.numpy() if hasattr(chg, 'numpy') else np.asarray(chg)
    dia = int(digits)

    if atom_type:
        sum_chg = sum(chg)
        if neutral:
            charge = average_and_replace(chg, di=3)
            sum_chg = sum(charge)
            charges_1 = []
            for c in charge:
                cc = c - sum_chg / len(charge)
                charges_1.append(round(cc, dia))

            charge_2 = average_and_replace(charges_1, di=2)
            sum_chg = sum(charge_2)
            charges = []
            for c in charge_2:
                cc = c - sum_chg / len(charge_2)
                charges.append(round(cc, dia))
        else:
            charge = average_and_replace(chg, di=3)
            charges_1 = []
            for c in charge:
                charges_1.append(round(c, dia))
            charge_2 = average_and_replace(charges_1, di=2)
            charges = []
            for c in charge_2:
                charges.append(round(c, dia))
    else:
        sum_chg = sum(chg)
        charges = []
        if neutral:
            for c in chg:
                cc = c - sum_chg / len(chg)
                charges.append(round(cc, dia))
        else:
            for c in chg:
                charges.append(round(c, dia))

    if neutral is False:
        print("net charge: " + str(sum(charges)))
    if keep_connect:
        mof_obj = ReadCif(name + ".cif")
        mof_obj.first_block().AddToLoop("_atom_site_type_symbol", {'_atom_site_charge': [str(q) for q in charges]})
        with open(name + "_pacman.cif", 'w') as f:
            f.write("# " + charge_type + " charges by PACMAN v1.3 (https://github.com/mtap-research/PACMAN-charge/)\n" +
                    f"data_{name.split('/')[-1]}" + str(mof_obj.first_block()))
        print("Compelete and save as " + name + "_pacman.cif")
    else:
        with open(name + ".cif", 'r') as file:
            lines = file.readlines()
        lines[0] = "# " + charge_type + " charges by PACMAN v1.3 (https://github.com/mtap-research/PACMAN-charge/)\n"
        lines[1] = "data_" + name.split("/")[-1] + "_pacman\n"
        for i, line in enumerate(lines):
            if '_atom_site_occupancy' in line:
                lines.insert(i + 1, "  _atom_site_charge\n")
                break
        charge_index = 0
        for j in range(i + 2, len(lines)):
            if charge_index < len(charges):
                lines[j] = lines[j].strip() + " " + str(charges[charge_index]) + "\n"
                charge_index += 1
            else:
                break

        with open(name + "_pacman.cif", 'w') as file:
            file.writelines(lines)

        with open(name + "_pacman.cif", 'r') as file:
            content = file.read()

        new_content = content.replace('_space_group_name_H-M_alt', '_symmetry_space_group_name_H-M')
        new_content = new_content.replace('_space_group_IT_number', '_symmetry_Int_Tables_number')
        new_content = new_content.replace('_space_group_symop_operation_xyz', '_symmetry_equiv_pos_as_xyz')

        with open(name + "_pacman.cif", 'wb') as file:
            file.write(new_content.encode('utf-8'))
        print("Compelete and save as " + name + "_pacman.cif")
