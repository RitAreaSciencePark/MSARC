"""Pairwise distances between sequence representations.

`distance.reduce` controls the memory this step needs, which is what limits
how deep an MSA the pipeline can handle: a flattened MSA Transformer embedding
is N x (L * 768) floats, so 16k sequences of length 300 is about 15 GB before
any distance is computed.

  none      - flatten the representation, as the original pipeline did.
  mean_pool - average over alignment columns: N x 768, roughly L times smaller.
  pca       - flatten, then project onto `pca_components` components.
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import pairwise_distances

from .config import Config

log = logging.getLogger(__name__)


def flatten(reps: np.ndarray) -> np.ndarray:
    return reps.reshape(reps.shape[0], -1)


def reduce_reps(reps: np.ndarray, cfg: Config) -> np.ndarray:
    how = cfg.distance.reduce

    if how == 'mean_pool':
        if reps.ndim < 3:
            raise ValueError(
                f'distance.reduce "mean_pool" needs a per-column representation '
                f'(N, L, D), got shape {reps.shape}')
        out = reps.mean(axis=1)
        log.info('mean pooled over %d columns: %s -> %s',
                 reps.shape[1], reps.shape, out.shape)
        return out

    flat = flatten(reps)

    if how == 'pca':
        n_components = min(cfg.distance.pca_components, *flat.shape)
        if n_components < cfg.distance.pca_components:
            log.warning('only %d components available, asked for %d',
                        n_components, cfg.distance.pca_components)
        pca = PCA(n_components=n_components, random_state=cfg.run.seed)
        out = pca.fit_transform(flat)
        log.info('PCA to %d components: %s -> %s (%.1f%% of the variance kept)',
                 n_components, flat.shape, out.shape,
                 100 * pca.explained_variance_ratio_.sum())
        return out

    log.info('flattened representation: %s -> %s', reps.shape, flat.shape)
    return flat


def compute(reps: np.ndarray, cfg: Config) -> np.ndarray:
    """Square, symmetric, zero-diagonal distance matrix."""
    features = reduce_reps(reps, cfg)
    features = np.asarray(features, dtype=np.float64)

    if cfg.distance.standardize:
        # per column, unlike the global scalar rescale the old scripts applied,
        # which only divided every distance by a constant
        std = features.std(axis=0)
        std[std == 0] = 1.0
        features = (features - features.mean(axis=0)) / std
        log.info('standardized %d features', features.shape[1])

    n_bytes = features.shape[0] ** 2 * 8
    log.info('computing %d x %d %s distances (%.1f GB)',
             features.shape[0], features.shape[0], cfg.distance.metric,
             n_bytes / 1e9)

    dist = pairwise_distances(features, metric=cfg.distance.metric, n_jobs=-1)
    return symmetrize(dist)


def symmetrize(dist: np.ndarray, atol: float = 1e-8) -> np.ndarray:
    """Make a distance matrix exactly symmetric with a zero diagonal.

    pairwise_distances can leave asymmetries of the order of floating point
    error, which scipy's squareform then rejects.
    """
    dist = np.asarray(dist, dtype=np.float64)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
        raise ValueError(f'distance matrix must be square, got shape {dist.shape}')
    if not np.isfinite(dist).all():
        raise ValueError('distance matrix holds NaN or inf')

    asymmetry = np.abs(dist - dist.T).max()
    if asymmetry > atol:
        log.warning('distance matrix not symmetric (max |D - D.T| = %.3g), '
                    'using (D + D.T) / 2', asymmetry)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    return dist


def save(dist: np.ndarray, cfg: Config) -> None:
    cfg.reps_dir.mkdir(parents=True, exist_ok=True)
    np.save(cfg.reps_dir / 'dist.npy', dist)


def load(cfg: Config) -> np.ndarray:
    return symmetrize(np.load(cfg.reps_dir / 'dist.npy'))
