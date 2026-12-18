"""Fold each cluster alignment with ColabFold.

Only the relaxed rank 1 prediction is used anywhere downstream.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional

from . import seqio
from .config import Config
from .msa import colabfold_command, run

log = logging.getLogger(__name__)

RANK1 = '_relaxed_rank_001'


def cluster_number(path: Path) -> int:
    match = re.search(r'cluster_(\d+)', path.name)
    if match is None:
        raise ValueError(f'cannot read a cluster number from {path.name}')
    return int(match.group(1))


def rank1_pdb(directory: Path) -> Path:
    """The relaxed rank 1 PDB in a ColabFold output directory."""
    matches = sorted(p for p in directory.glob(f'*{RANK1}*.pdb'))
    if not matches:
        raise FileNotFoundError(
            f'no relaxed rank 1 prediction in {directory}. Did ColabFold finish, '
            f'and is folding.num_relax at least 1?')
    if len(matches) > 1:
        raise RuntimeError(f'several relaxed rank 1 predictions in {directory}: '
                           f'{[p.name for p in matches]}')
    return matches[0]


def rank1_scores(directory: Path) -> Path:
    matches = sorted(p for p in directory.glob('*_scores_rank_001*.json'))
    if not matches:
        raise FileNotFoundError(f'no rank 1 score file in {directory}')
    return matches[0]


def strip_hydrogens(src: Path, dst: Path) -> int:
    """Copy a PDB without its hydrogens.

    The element is read from columns 77-78, as the PDB format fixes them, and
    the atom name is used as a fallback for files that leave the element blank.
    The shell pipeline used `awk '$12 != "H"'`, which depends on the columns
    being whitespace separated and silently keeps everything when they are not.
    """
    kept = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src) as fh_in, open(dst, 'w') as fh_out:
        for line in fh_in:
            if line.startswith(('ATOM', 'HETATM')):
                element = line[76:78].strip().upper()
                if not element:
                    name = line[12:16].strip()
                    element = name[1] if name[:1].isdigit() else name[:1]
                    element = element.upper()
                if element == 'H':
                    continue
                kept += 1
            fh_out.write(line)
    if kept == 0:
        raise ValueError(f'{src} holds no non-hydrogen atoms')
    return kept


def prepare_a3m(fasta: Path, cfg: Config) -> Path:
    """Convert a cluster FASTA into the a3m ColabFold is given."""
    records = seqio.read_fasta(fasta)
    comments, converted = seqio.fasta_to_a3m(
        records, cfg.input.paired, cfg.input.chain_separator)
    a3m = fasta.with_suffix('.a3m')
    seqio.write_fasta(a3m, converted, comments)
    return a3m


def fold_clusters(cfg: Config, cluster_fastas: Optional[List[Path]] = None) -> List[Path]:
    """Fold every cluster alignment. Returns the output directories."""
    if cluster_fastas is None:
        cluster_fastas = sorted(cfg.clusters_dir.glob('cluster_*.fasta'),
                                key=cluster_number)
    if not cluster_fastas:
        raise FileNotFoundError(f'no cluster alignments in {cfg.clusters_dir}')

    limit = cfg.folding.max_clusters_to_fold
    if limit is not None and len(cluster_fastas) > limit:
        log.warning('folding only the first %d of %d clusters '
                    '(folding.max_clusters_to_fold)', limit, len(cluster_fastas))
        cluster_fastas = cluster_fastas[:limit]

    cfg.af_clusters_dir.mkdir(parents=True, exist_ok=True)
    out_dirs = []
    for fasta in cluster_fastas:
        name = fasta.stem
        out_dir = cfg.af_clusters_dir / name
        if (out_dir / 'done.txt').exists() or _has_rank1(out_dir):
            log.info('%s already folded, skipping', name)
            out_dirs.append(out_dir)
            continue
        a3m = prepare_a3m(fasta, cfg)
        run(colabfold_command(cfg, a3m, out_dir, with_msa=False))
        out_dirs.append(out_dir)

    return out_dirs


def _has_rank1(directory: Path) -> bool:
    return directory.is_dir() and any(directory.glob(f'*{RANK1}*.pdb'))


def collect_results(cfg: Config) -> List[Path]:
    """Write the hydrogen-free rank 1 structures the analysis step reads:
    results/fullMSA_noH.pdb and results/clus<N>.pdb."""
    results = cfg.results_dir
    results.mkdir(parents=True, exist_ok=True)

    strip_hydrogens(rank1_pdb(cfg.af_full_dir), results / 'fullMSA_noH.pdb')

    written = []
    for out_dir in sorted(cfg.af_clusters_dir.glob('cluster_*'), key=cluster_number):
        if not out_dir.is_dir():
            continue
        number = cluster_number(out_dir)
        try:
            src = rank1_pdb(out_dir)
        except FileNotFoundError as exc:
            log.warning('cluster %d skipped: %s', number, exc)
            continue
        dst = results / f'clus{number}.pdb'
        strip_hydrogens(src, dst)
        written.append(dst)

    if not written:
        raise RuntimeError('no cluster prediction could be collected')
    log.info('collected %d cluster structures -> %s', len(written), results)
    return written
