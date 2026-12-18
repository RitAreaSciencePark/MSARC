import os
import re
import sys

import numpy as np
from sklearn.metrics.pairwise import pairwise_distances

name = str(sys.argv[1])
out_dir = 'output_files/' + name + '/reps_MSATransformer/'


def natural_key(filename):
    """Sort msa_2.fasta.npy before msa_10.fasta.npy."""
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', filename)]


def collect_reps_ids(out_dir):
    """Concatenate the per-chunk MSA-Transformer representations.

    Every chunk written by sample_msa.py starts with the query, so the query row
    is kept from the first chunk only and dropped from the others. Chunks are
    read in natural filename order so that the row order of all_reps.npy is
    reproducible and row 0 is always the query.
    """
    msa_list = sorted(os.listdir(out_dir + 'reps/'), key=natural_key)
    if not msa_list:
        raise FileNotFoundError(f'no representations found in {out_dir}reps/')

    alls = []
    idxs = []
    for i, msa_file in enumerate(msa_list):

        msa = np.load(out_dir + 'reps/' + msa_file)[0]
        ids = np.load(out_dir + 'ids/' + msa_file)

        if msa.shape[0] != len(ids):
            raise ValueError(f'{msa_file}: {msa.shape[0]} representations but '
                             f'{len(ids)} ids')

        # column 0 is the BOS token, always dropped; row 0 is the query, kept once
        if i == 0:
            alls.append(msa[:, 1:, :])
            idxs.append(list(ids))
        else:
            alls.append(msa[1:, 1:, :])
            idxs.append(list(ids[1:]))

    all_msa = np.concatenate(alls, axis=0)
    all_ids = np.array([seq_id for chunk in idxs for seq_id in chunk])

    if all_msa.shape[0] != all_ids.shape[0]:
        raise ValueError(f'{all_msa.shape[0]} representations but '
                         f'{all_ids.shape[0]} ids after concatenation')

    np.save(out_dir + 'all_reps.npy', all_msa)
    np.save(out_dir + 'all_ids.npy', all_ids)

    print(f'collected {all_msa.shape[0]} sequences from {len(msa_list)} chunks, '
          f'representation shape {all_msa.shape[1:]}')

    return all_msa, all_ids


# !!! comment the next line and load all_reps.npy instead if you already have REPS
all_msa, _ = collect_reps_ids(out_dir)
all_msa = all_msa.reshape(all_msa.shape[0], -1)

# NOTE: mean() and std() here are scalars, so this is a global affine rescale of
# every feature: it divides all pairwise distances by a constant and leaves the
# Ward clustering (scale invariant under the maxclust criterion) unchanged. It is
# kept only so that distance values stay comparable with earlier runs; it is NOT
# per-feature standardization. Remove it, or standardize per column, if you want
# the scaling to actually affect the geometry.
all_msa_scaled = (all_msa - all_msa.mean()) / all_msa.std()

dist = pairwise_distances(all_msa_scaled, metric='euclidean', n_jobs=-1)
np.save(out_dir + 'dist.npy', dist)
print('dist shape:', dist.shape)
