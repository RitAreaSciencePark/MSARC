"""Cluster the MSA and write one sub-alignment per cluster.

Methods are selected by `clustering.method`. Each takes a precomputed distance
matrix and the config, and returns an integer label per sequence; label -1
means noise and is not written out. A new method is a function with that
signature plus an entry in REGISTRY.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, ward
from scipy.spatial.distance import squareform

from . import seqio
from .config import Config

log = logging.getLogger(__name__)

Labels = np.ndarray


# --------------------------------------------------------------------------
# methods
# --------------------------------------------------------------------------

def ward_minsize(dist: np.ndarray, cfg: Config) -> Labels:
    """Ward linkage, cut as finely as possible while keeping every cluster at
    or above `min_cluster_size`.

    Starts from a very large number of clusters and coarsens until the smallest
    cluster reaches the minimum.
    """
    settings = cfg.clustering.ward_minsize
    min_size = settings.min_cluster_size
    n_seqs = dist.shape[0]

    if min_size > n_seqs:
        raise ValueError(
            f'clustering.ward_minsize.min_cluster_size is {min_size} but the MSA '
            f'holds only {n_seqs} sequences')

    linkage = ward(squareform(dist, checks=False))
    start = settings.max_clusters or max(2, n_seqs // 10)

    for k in range(start, 1, -1):
        labels = fcluster(linkage, k, criterion='maxclust')
        sizes = np.bincount(labels)[1:]
        sizes = sizes[sizes > 0]
        if sizes.min() >= min_size:
            log.info('Ward: %d clusters, sizes %d-%d', k, sizes.min(), sizes.max())
            return labels

    raise RuntimeError(
        f'no Ward cut between 2 and {start} clusters leaves every cluster with at '
        f'least {min_size} sequences ({n_seqs} sequences in total). Lower '
        f'clustering.ward_minsize.min_cluster_size, or use a deeper MSA.')


def dbscan(dist: np.ndarray, cfg: Config) -> Labels:
    from sklearn.cluster import DBSCAN

    settings = cfg.clustering.dbscan
    eps = settings.eps

    if eps == 'auto':
        start, stop, step = settings.eps_range
        best_eps, best_n = None, 0
        for candidate in np.arange(start, stop, step):
            labels = DBSCAN(eps=float(candidate), min_samples=settings.min_cluster_size,
                            metric='precomputed').fit_predict(dist)
            # count real clusters only, not the noise label
            n_clusters = len(set(labels) - {-1})
            if n_clusters > best_n:
                best_eps, best_n = float(candidate), n_clusters
        if best_eps is None:
            raise RuntimeError(
                f'DBSCAN found no cluster for any eps in [{start}, {stop}). Widen '
                f'clustering.dbscan.eps_range - its scale depends on the '
                f'representation and on distance.reduce.')
        eps = best_eps
        log.info('DBSCAN: chose eps = %g (%d clusters)', eps, best_n)

    labels = DBSCAN(eps=float(eps), min_samples=settings.min_cluster_size,
                    metric='precomputed').fit_predict(dist)
    n_noise = int((labels == -1).sum())
    log.info('DBSCAN: %d clusters, %d sequences left as noise',
             len(set(labels) - {-1}), n_noise)
    return labels


def hdbscan(dist: np.ndarray, cfg: Config) -> Labels:
    try:
        from sklearn.cluster import HDBSCAN
    except ImportError as exc:                      # scikit-learn < 1.3
        raise ImportError(
            'clustering.method "hdbscan" needs scikit-learn 1.3 or newer'
        ) from exc

    settings = cfg.clustering.hdbscan
    labels = HDBSCAN(min_cluster_size=settings.min_cluster_size,
                     min_samples=settings.min_samples,
                     metric='precomputed').fit_predict(dist)
    log.info('HDBSCAN: %d clusters, %d sequences left as noise',
             len(set(labels) - {-1}), int((labels == -1).sum()))
    return labels


def kmeans(dist: np.ndarray, cfg: Config) -> Labels:
    """k-medoids-like partition: k-means on the rows of the distance matrix."""
    from sklearn.cluster import KMeans

    n_clusters = cfg.clustering.kmeans.n_clusters
    if n_clusters > dist.shape[0]:
        raise ValueError(f'clustering.kmeans.n_clusters is {n_clusters} but the MSA '
                         f'holds only {dist.shape[0]} sequences')
    labels = KMeans(n_clusters=n_clusters, random_state=cfg.run.seed,
                    n_init=10).fit_predict(dist)
    log.info('k-means: %d clusters', n_clusters)
    return labels


REGISTRY: Dict[str, Callable[[np.ndarray, Config], Labels]] = {
    'ward_minsize': ward_minsize,
    'dbscan': dbscan,
    'hdbscan': hdbscan,
    'kmeans': kmeans,
}


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def compute(dist: np.ndarray, ids: np.ndarray, cfg: Config) -> Labels:
    if dist.shape[0] != len(ids):
        raise ValueError(f'distance matrix has {dist.shape[0]} rows but there are '
                         f'{len(ids)} sequence ids')
    labels = REGISTRY[cfg.clustering.method](dist, cfg)
    cfg.reps_dir.mkdir(parents=True, exist_ok=True)
    np.save(cfg.reps_dir / 'labels.npy', labels)
    return labels


def write_cluster_fastas(labels: Labels, ids: np.ndarray, cfg: Config) -> List[Path]:
    """One FASTA per cluster, each opened by the query.

    The query is written exactly once, at the top: copies of it inside a
    cluster are skipped, and so are duplicate ids. Noise (label -1) is skipped.
    """
    records = seqio.read_fasta(cfg.full_msa)
    if not records:
        raise ValueError(f'no sequences in {cfg.full_msa}')

    query = records[0]
    query_residues = seqio.residues(query.seq, cfg.input.chain_separator)

    by_id = {}
    for record in records:
        by_id.setdefault(record.id, record.seq)
    duplicates = len(records) - len(by_id)
    if duplicates:
        log.warning('%d records share an id with another record; only the first '
                    'of each is used', duplicates)

    out_dir = cfg.clusters_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob('cluster_*.*'):
        stale.unlink()

    labels = np.asarray(labels)
    written: List[Path] = []

    for label in sorted(set(labels.tolist())):
        if label < 0:
            continue
        seen = set()
        members = []
        for i in np.where(labels == label)[0]:
            seq_id = str(ids[i])
            seq = by_id.get(seq_id)
            if seq is None or seq_id in seen:
                continue
            if cfg.clustering.dedup_query and seqio.is_query_copy(
                    seq, query_residues, cfg.input.chain_separator):
                continue
            seen.add(seq_id)
            members.append(seqio.Record(seq_id, seq))

        if not members:
            log.warning('cluster %s holds nothing but copies of the query, skipped',
                        label)
            continue

        path = out_dir / f'cluster_{label}.fasta'
        seqio.write_fasta(path, [query] + members)
        written.append(path)
        log.info('cluster %s: %d sequences (+ query)', label, len(members))

    if not written:
        raise RuntimeError('clustering produced no usable cluster')

    log.info('wrote %d cluster alignments to %s', len(written), out_dir)
    return written


def plot_dendrogram(dist: np.ndarray, labels: Labels, cfg: Config,
                    path: Optional[Path] = None) -> Optional[Path]:
    """Dendrogram with a strip underneath showing the cluster each leaf fell in."""
    if cfg.clustering.method != 'ward_minsize':
        log.info('dendrogram skipped: it only applies to Ward linkage')
        return None

    import sys as _sys

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

    labels = np.asarray(labels)
    n_clusters = len(set(labels.tolist()) - {-1})
    if n_clusters < 2:
        return None

    _sys.setrecursionlimit(max(10000, 10 * len(labels)))
    linkage = ward(squareform(dist, checks=False))
    cut = (linkage[-n_clusters, 2] + linkage[-n_clusters + 1, 2]) / 2

    palette = [mcolors.to_hex(c) for c in plt.cm.tab20.colors]
    set_link_color_palette(palette)

    fig, (ax, axb) = plt.subplots(2, 1, figsize=(18, 7), sharex=True,
                                  gridspec_kw={'height_ratios': [14, 1], 'hspace': 0.02})
    drawn = dendrogram(linkage, ax=ax, no_labels=True, color_threshold=cut,
                       above_threshold_color='lightgrey')
    ax.axhline(cut, ls='--', c='k', lw=0.8)
    ax.set_ylabel('Ward distance')
    ax.set_title(f'{cfg.run.name} - Ward clustering '
                 f'(N={len(labels)}, {n_clusters} clusters, '
                 f'min size {cfg.clustering.min_cluster_size})')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

    leaf_order = np.array(drawn['leaves'])
    leaf_clusters = labels[leaf_order]
    x = 5 + 10 * np.arange(len(leaf_order))
    starts = np.r_[0, np.where(np.diff(leaf_clusters) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(leaf_order)]
    for j, (s, e) in enumerate(zip(starts, ends)):
        axb.axvspan(x[s] - 5, x[e - 1] + 5, color=palette[j % len(palette)])
        axb.text((x[s] + x[e - 1]) / 2, 0.5, str(leaf_clusters[s]), ha='center',
                 va='center', fontsize=7, rotation=90 if n_clusters > 25 else 0)

    query_leaf = np.where(leaf_order == 0)[0]
    if len(query_leaf):
        axb.plot(x[query_leaf[0]], -0.4, marker='^', c='k', ms=8, clip_on=False)
        axb.annotate(' query', (x[query_leaf[0]], -0.4), xytext=(8, 0),
                     textcoords='offset points', ha='left', va='center',
                     fontsize=8, annotation_clip=False)
    axb.set_yticks([])
    axb.set_ylim(0, 1)
    axb.set_xlabel('sequences (leaf order) - strip = cluster id', labelpad=22)
    for side in ('top', 'right', 'left'):
        axb.spines[side].set_visible(False)

    path = Path(path or cfg.clusters_dir / 'dendrogram.png')
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    log.info('dendrogram -> %s', path)
    return path
