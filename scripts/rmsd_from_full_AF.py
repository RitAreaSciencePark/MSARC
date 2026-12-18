import argparse
import json
import os

import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
import pandas as pd
from Bio import SeqIO

# Atom selection used for the RMSD. mdtraj resolves this against the topology,
# so it does not depend on column positions or line numbers in the PDB file.
BACKBONE_SELECTION = 'name N and protein'


def calculate_rmsd_mda(output, pdb_ref_path, sorted_clu_ids):
    """Backbone-nitrogen RMSD of every cluster prediction from the full-MSA one."""
    clusters = []

    for file_label in sorted_clu_ids:
        num = file_label.partition('_')[2]
        filename = 'clus' + num
        cluster = md.load(os.path.join(output, filename + ".pdb"))
        clusters.append(cluster)

    trajectory = clusters[0]
    for cluster in clusters[1:]:
        trajectory += cluster

    pdb_ref = md.load(pdb_ref_path)

    atom_indices = trajectory.topology.select(BACKBONE_SELECTION)
    ref_atom_indices = pdb_ref.topology.select(BACKBONE_SELECTION)

    if len(atom_indices) == 0:
        raise ValueError(f'no atoms match "{BACKBONE_SELECTION}" in the cluster '
                         f'predictions')
    if len(atom_indices) != len(ref_atom_indices):
        raise ValueError(
            f'{len(atom_indices)} backbone atoms in the cluster predictions but '
            f'{len(ref_atom_indices)} in the reference {pdb_ref_path} - the '
            f'structures do not match')

    rmsd = md.rmsd(trajectory, pdb_ref,
                   atom_indices=atom_indices, ref_atom_indices=ref_atom_indices)

    return rmsd


def main(name):

    base_path = 'output_files/'
    path_full = base_path + name + '/AF_full/'
    path_clusters = base_path + name + '/AF_clusters/'
    output = base_path + name + '/results/'
    ref_pdb = output + 'fullMSA_noH.pdb'

    plddt = []
    size = []
    clu_ids = os.listdir(path_clusters)
    sorted_clu_ids = sorted(clu_ids, key=lambda x: int(x.split('_')[-1]) if '_' in x and x.split('_')[-1].isdigit() else float('inf'))

    for clu_id in sorted_clu_ids:

        path_cluster = path_clusters + clu_id + '/'
        path_msa = base_path + name + '/clusters/' + clu_id + '.fasta'

        plddt_val = calculate_plddt(path_cluster)
        plddt.append(plddt_val)
        size.append(count_sequences_in_fasta(path_msa))

    rmsd = calculate_rmsd_mda(output, ref_pdb, sorted_clu_ids)

    np.save(output + 'rmsd.npy', rmsd)
    np.save(output + 'plddt.npy', plddt)
    np.save(output + 'size.npy', size)

    plot(sorted_clu_ids, rmsd, plddt, size, name)

    return sorted_clu_ids, rmsd, plddt, size


def calculate_plddt(path_cluster):
    """Mean plDDT of the rank-1 prediction of one cluster."""
    plddt_file = path_cluster + [file for file in os.listdir(path_cluster) if '_scores_rank_001' in file][0]
    with open(plddt_file, 'r') as file:
        result_data = json.load(file)

    return np.mean(result_data['plddt'])


def count_sequences_in_fasta(path_msa):
    sequence_count = int(sum(1 for _ in SeqIO.parse(path_msa, "fasta")))
    return sequence_count


def plot(clu_ids, rmsd, plddt, size, name):
    os.makedirs('figures', exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))

    sc = plt.scatter(clu_ids, rmsd, cmap='rainbow_r', s=size, c=plddt)
    cbar = plt.colorbar(sc, ax=ax, pad=0.02, label='plDDT')
    plt.title(name)
    plt.xlabel('cluster_id')
    plt.ylabel('RMSD from full MSA AlphaFold2 prediction')
    plt.xticks(rotation=90)
    plt.grid(True, which='both', axis='both', color='gray', linestyle='--', linewidth=0.4)
    plt.xlim(left=-1, right=len(rmsd) + 0.2)

    plt.tight_layout()
    fig.savefig('figures/' + name + '_from_fullAF.png', dpi=500, format='png')
    plt.close(fig)


def max_size_alternative_cluster(name, ids, rmsd, plddt, size, min_rmsd, min_plddt):
    """Largest cluster whose prediction is both confident and far enough from
    the full-MSA prediction to count as an alternative conformation."""
    maxx = 0
    max_clu, max_rmsd, max_plddt = None, None, None
    for i, id_clu in enumerate(ids):

        if rmsd[i] >= min_rmsd and plddt[i] >= min_plddt:

            if size[i] > maxx:
                maxx = size[i]
                max_clu = id_clu
                max_rmsd = rmsd[i]
                max_plddt = plddt[i]

    if max_clu is None:
        print(f'no cluster passes rmsd >= {min_rmsd} and plddt >= {min_plddt}')

    df = pd.DataFrame([[max_clu, maxx, max_rmsd, max_plddt]], columns=['cluster', 'size', 'rmsd', 'plddt'])
    print(df.to_string(index=False))
    out_file_name = 'output_files/' + name + '/results/max_size_alternative_cluster.csv'
    df.to_csv(out_file_name, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='RMSD, plDDT and size of every cluster prediction, relative '
                    'to the full-MSA AlphaFold2 prediction.')
    parser.add_argument('name', help='protein name (directory under output_files/)')
    parser.add_argument('--min-rmsd', type=float, default=0.0,
                        help='minimum RMSD from the full-MSA prediction for a '
                             'cluster to count as an alternative conformation '
                             '(nm, default 0.0 = no filter)')
    parser.add_argument('--min-plddt', type=float, default=0.0,
                        help='minimum mean plDDT for a cluster to count as an '
                             'alternative conformation (default 0.0 = no filter)')
    args = parser.parse_args()

    ids, rmsd, plddt, size = main(args.name)
    max_size_alternative_cluster(args.name, ids, rmsd, plddt, size,
                                 args.min_rmsd, args.min_plddt)
