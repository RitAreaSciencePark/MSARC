import os
import sys

import numpy as np
from Bio import SeqIO
from scipy.cluster.hierarchy import fcluster, ward
from scipy.spatial.distance import squareform

MIN_CLUSTER_SIZE = 20   # clusters must hold at least this many sequences

name = sys.argv[1]
base_path = 'output_files/'
dista = np.load(base_path + name + '/reps_MSATransformer/dist.npy')
reps = np.load(base_path + name + '/reps_MSATransformer/all_reps.npy')
ids = np.load(base_path + name + '/reps_MSATransformer/all_ids.npy')

if dista.shape[0] != reps.shape[0] or len(ids) != reps.shape[0]:
    raise ValueError(f'size mismatch: distance matrix {dista.shape[0]}, '
                     f'representations {reps.shape[0]}, ids {len(ids)}')

clu_out = base_path + name + "/clusters/"
if not os.path.exists(clu_out):
    os.makedirs(clu_out)

msa_file = base_path + name + '/sequence_files/full_MSA.fasta'


def search_minsize_clustering(dista, min_size=MIN_CLUSTER_SIZE):
    """Largest number of Ward clusters for which every cluster has >= min_size
    members. Returns (n_clusters, labels)."""
    dist = squareform(dista, checks=False)
    Z = ward(dist)

    n_seqs = dista.shape[0]
    many_clusters = max(2, n_seqs // 10)   # start from a very high number of clusters

    for maxx in range(many_clusters, 1, -1):
        nodes = fcluster(Z, maxx, criterion="maxclust")
        # bincount over labels 1..maxx; label 0 is never used by fcluster
        sizes = np.bincount(nodes)[1:]
        sizes = sizes[sizes > 0]
        # stop as soon as every cluster is at or above the minimum
        if sizes.min() >= min_size:
            return maxx, list(nodes)

    raise RuntimeError(
        f'no Ward cut between 2 and {many_clusters} clusters gives every cluster '
        f'at least {min_size} sequences ({n_seqs} sequences in total). Lower '
        f'MIN_CLUSTER_SIZE or use a deeper MSA.')


maxxclust, nodes = search_minsize_clustering(dista)
print(f'{maxxclust} clusters with at least {MIN_CLUSTER_SIZE} sequences each')


def save_clusters_to_fasta(nodes, clu_out, msa_file):
    """Write one FASTA per cluster, each opened by the query sequence.

    The query is written exactly once, at the top: copies of it that ended up
    inside a cluster are skipped, and so are duplicate ids.
    """
    records = list(SeqIO.parse(msa_file, "fasta"))
    if not records:
        raise ValueError(f'no sequences in {msa_file}')
    query_header = records[0].description
    query_seq = str(records[0].seq)
    query_id = records[0].id

    seqs = {}
    for record in records:
        seqs.setdefault(record.id, str(record.seq))
    n_dup = len(records) - len(seqs)
    if n_dup:
        print(f'warning: {n_dup} records share an id with another record; '
              f'only the first is used')

    nodes = np.asarray(nodes)
    for c in np.unique(nodes):
        written = set()
        lines = []
        for i in np.where(nodes == c)[0]:
            sid = str(ids[i])
            if sid not in seqs or sid in written or sid == query_id:
                continue
            written.add(sid)
            lines.append(f">{sid}\n{seqs[sid]}\n")

        if lines:
            with open(clu_out + f"cluster_{c}.fasta", 'w') as out_file:
                out_file.write(f">{query_header}\n{query_seq}\n")
                out_file.writelines(lines)
        print(f'cluster {c}: {len(lines)} sequences (+ query on top)')


save_clusters_to_fasta(nodes, clu_out, msa_file)
