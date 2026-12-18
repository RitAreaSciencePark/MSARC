"""Turn an MSA into one vector per sequence.

Two representations are available, selected by `representation.type`:

  onehot          - one-hot encoding of the alignment, computed here.
  msa_transformer - ESM MSA Transformer embeddings. The MSA is split into
                    chunks, scripts/data_distributed_inference.py embeds them,
                    and the per-chunk outputs are stitched back together.

Both return (reps, ids): reps is (N, ...) with one row per sequence, in the
order of the full MSA, and ids holds the matching sequence ids. Row 0 is the
query.

New representations are added by writing a function with this signature and
registering it in REGISTRY.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np

from . import msa as msa_mod
from . import seqio
from .config import Config

log = logging.getLogger(__name__)


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


# --------------------------------------------------------------------------
# one-hot
# --------------------------------------------------------------------------

def onehot(cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """One-hot encode the alignment: (N, L, len(alphabet)) float32.

    Chain separators are removed, so a paired alignment is encoded as one
    concatenated sequence.
    """
    settings = cfg.representation.onehot
    alphabet = settings.alphabet
    index = {aa: i for i, aa in enumerate(alphabet)}
    sep = cfg.input.chain_separator

    records = seqio.read_fasta(cfg.full_msa)
    if not records:
        raise ValueError(f'no sequences in {cfg.full_msa}')

    seqs = [r.seq.replace(sep, '').upper() for r in records]
    length = len(seqs[0])
    bad = [i for i, s in enumerate(seqs) if len(s) != length]
    if bad:
        raise ValueError(
            f'{len(bad)} sequences differ in length from the query ({length} '
            f'columns); first offenders: {bad[:5]}. Is the MSA aligned?')

    unknown = index['-'] if settings.unknown_as == 'gap' else -1
    codes = np.array([[index.get(c, unknown) for c in s] for s in seqs], dtype=np.int16)

    reps = np.zeros((len(seqs), length, len(alphabet)), dtype=np.float32)
    rows, cols = np.nonzero(codes >= 0)
    reps[rows, cols, codes[rows, cols]] = 1.0

    ids = np.array([r.id for r in records])
    log.info('one-hot: %d sequences x %d columns x %d symbols',
             *reps.shape)
    return reps, ids


# --------------------------------------------------------------------------
# MSA Transformer
# --------------------------------------------------------------------------

def msa_transformer(cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    settings = cfg.representation.msa_transformer
    split_dir = msa_mod.split_for_transformer(cfg)
    reps_root = cfg.reps_dir

    # embeddings of a previous, possibly differently split, run would otherwise
    # be collected together with the new ones
    for stale in (reps_root / 'reps', reps_root / 'ids'):
        if stale.exists():
            shutil.rmtree(stale)
    reps_root.mkdir(parents=True, exist_ok=True)

    script = Path(__file__).resolve().parent.parent / 'scripts' / 'data_distributed_inference.py'
    if not script.is_file():
        raise FileNotFoundError(f'inference script not found: {script}')

    cmd = [sys.executable, str(script),
           f'-idir={split_dir}', f'-rdir={reps_root}',
           '-n', '1', '-nr', '0',
           '-g', str(settings.gpus),
           '-rs', str(cfg.run.seed)]
    log.info('$ %s', ' '.join(cmd))
    subprocess.run(cmd, check=True)

    return collect_chunks(reps_root)


def collect_chunks(reps_root: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate the per-chunk embeddings.

    Every chunk starts with the query, so the query row is kept from the first
    chunk and dropped from the rest. Chunks are read in natural filename order,
    which makes the row order reproducible and puts the query at row 0.
    """
    rep_dir, id_dir = reps_root / 'reps', reps_root / 'ids'
    names = sorted((p.name for p in rep_dir.glob('*.npy')), key=_natural_key)
    if not names:
        logs = sorted(p.name for p in reps_root.glob('wrong_alignments*')) + \
               sorted(p.name for p in reps_root.glob('problems_inference*')) + \
               sorted(p.name for p in reps_root.glob('too_longMSAS*'))
        hint = (f' Every chunk failed; see {", ".join(logs)} in {reps_root} for '
                f'the reason.') if logs else ''
        raise FileNotFoundError(f'no embeddings in {rep_dir}.{hint}')

    blocks: List[np.ndarray] = []
    ids: List[str] = []
    for i, name in enumerate(names):
        block = np.load(rep_dir / name)[0]
        chunk_ids = np.load(id_dir / name)
        if block.shape[0] != len(chunk_ids):
            raise ValueError(f'{name}: {block.shape[0]} embeddings but '
                             f'{len(chunk_ids)} ids')
        start = 0 if i == 0 else 1          # query row, kept once
        blocks.append(block[start:, 1:, :])  # column 0 is the BOS token
        ids.extend(str(x) for x in chunk_ids[start:])

    reps = np.concatenate(blocks, axis=0)
    if reps.shape[0] != len(ids):
        raise ValueError(f'{reps.shape[0]} embeddings but {len(ids)} ids')
    log.info('collected %d embeddings from %d chunks, shape %s',
             reps.shape[0], len(names), reps.shape[1:])
    return reps, np.array(ids)


# --------------------------------------------------------------------------

REGISTRY: Dict[str, Callable[[Config], Tuple[np.ndarray, np.ndarray]]] = {
    'onehot': onehot,
    'msa_transformer': msa_transformer,
}


def compute(cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the configured representation and save it under reps_dir."""
    fn = REGISTRY[cfg.representation.type]
    reps, ids = fn(cfg)

    cfg.reps_dir.mkdir(parents=True, exist_ok=True)
    np.save(cfg.reps_dir / 'all_reps.npy', reps)
    np.save(cfg.reps_dir / 'all_ids.npy', ids)
    return reps, ids


def load(cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    return (np.load(cfg.reps_dir / 'all_reps.npy'),
            np.load(cfg.reps_dir / 'all_ids.npy'))
