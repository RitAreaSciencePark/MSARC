"""RMSD, plDDT and size of every cluster prediction, against the full-MSA one.

All measurements use the relaxed rank 1 prediction.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np

from . import seqio
from .config import Config
from .fold import cluster_number, rank1_scores

log = logging.getLogger(__name__)


def mean_plddt(colabfold_dir: Path) -> float:
    with open(rank1_scores(colabfold_dir)) as fh:
        return float(np.mean(json.load(fh)['plddt']))


def cluster_size(fasta: Path) -> int:
    return len(seqio.read_fasta(fasta))


def rmsd_from_full(cfg: Config, numbers: List[int]) -> np.ndarray:
    """Backbone RMSD of each cluster prediction from the full-MSA prediction.

    The atom selection is resolved against the topology, so it does not depend
    on atom ordering or on column positions in the PDB file.
    """
    import mdtraj as md

    reference = md.load(str(cfg.results_dir / 'fullMSA_noH.pdb'))
    ref_indices = reference.topology.select(cfg.analysis.rmsd_selection)
    if len(ref_indices) == 0:
        raise ValueError(f'no atom matches analysis.rmsd_selection '
                         f'{cfg.analysis.rmsd_selection!r} in the reference')

    frames = []
    for number in numbers:
        path = cfg.results_dir / f'clus{number}.pdb'
        frame = md.load(str(path))
        indices = frame.topology.select(cfg.analysis.rmsd_selection)
        if len(indices) != len(ref_indices):
            raise ValueError(
                f'{path.name}: {len(indices)} atoms match '
                f'{cfg.analysis.rmsd_selection!r}, but the reference has '
                f'{len(ref_indices)}; the structures do not correspond')
        frames.append(frame)

    trajectory = frames[0]
    for frame in frames[1:]:
        trajectory += frame

    indices = trajectory.topology.select(cfg.analysis.rmsd_selection)
    return md.rmsd(trajectory, reference,
                   atom_indices=indices, ref_atom_indices=ref_indices)


def run(cfg: Config) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    numbers = sorted(cluster_number(p)
                     for p in cfg.af_clusters_dir.glob('cluster_*') if p.is_dir())
    numbers = [n for n in numbers if (cfg.results_dir / f'clus{n}.pdb').is_file()]
    if not numbers:
        raise FileNotFoundError(f'no cluster structures in {cfg.results_dir}')

    plddt = np.array([mean_plddt(cfg.af_clusters_dir / f'cluster_{n}')
                      for n in numbers])
    size = np.array([cluster_size(cfg.clusters_dir / f'cluster_{n}.fasta')
                     for n in numbers])
    rmsd = rmsd_from_full(cfg, numbers)

    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    np.save(cfg.results_dir / 'rmsd.npy', rmsd)
    np.save(cfg.results_dir / 'plddt.npy', plddt)
    np.save(cfg.results_dir / 'size.npy', size)
    np.save(cfg.results_dir / 'cluster_ids.npy', np.array(numbers))

    plot(cfg, numbers, rmsd, plddt, size)
    select_alternative(cfg, numbers, rmsd, plddt, size)
    return numbers, rmsd, plddt, size


def plot(cfg: Config, numbers, rmsd, plddt, size) -> Path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    scatter = ax.scatter([str(n) for n in numbers], rmsd, c=plddt, s=size,
                         cmap='rainbow_r')
    fig.colorbar(scatter, ax=ax, pad=0.02, label='plDDT')
    ax.set_title(cfg.run.name)
    ax.set_xlabel('cluster id')
    ax.set_ylabel('RMSD from full MSA AlphaFold2 prediction (nm)')
    ax.tick_params(axis='x', rotation=90)
    ax.grid(True, color='gray', linestyle='--', linewidth=0.4)
    ax.set_xlim(left=-1, right=len(rmsd) + 0.2)

    for marker in (20, 90, 200):
        ax.scatter([], [], c='gray', s=marker, label=str(marker))
    ax.legend(title='cluster size', scatterpoints=1, labelspacing=1.2,
              loc='upper left', bbox_to_anchor=(1.25, 1), frameon=False)

    fig.tight_layout()
    path = cfg.results_dir / f'{cfg.run.name}_from_fullAF.png'
    fig.savefig(path, dpi=300)
    plt.close(fig)
    log.info('plot -> %s', path)
    return path


def select_alternative(cfg, numbers, rmsd, plddt, size) -> Path:
    """Largest cluster whose prediction is both confident enough and far enough
    from the full-MSA prediction to count as an alternative conformation."""
    import pandas as pd

    limits = cfg.analysis.selection
    passing = [i for i in range(len(numbers))
               if rmsd[i] >= limits.min_rmsd and plddt[i] >= limits.min_plddt]

    if passing:
        best = max(passing, key=lambda i: size[i])
        row = [numbers[best], int(size[best]), float(rmsd[best]), float(plddt[best])]
    else:
        log.warning('no cluster passes rmsd >= %g and plddt >= %g',
                    limits.min_rmsd, limits.min_plddt)
        row = [None, 0, None, None]

    frame = pd.DataFrame([row], columns=['cluster', 'size', 'rmsd', 'plddt'])
    print(frame.to_string(index=False))
    path = cfg.results_dir / 'max_size_alternative_cluster.csv'
    frame.to_csv(path, index=False)
    return path
