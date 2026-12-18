"""Build the full MSA and prepare it for the representation step."""
from __future__ import annotations

import logging
import random
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

from . import seqio
from .config import Config
from .seqio import Record

log = logging.getLogger(__name__)


def write_query(cfg: Config) -> Record:
    """Write the query FASTA ColabFold is given, and return the query record."""
    if cfg.input.fasta:
        records = seqio.read_fasta(cfg.input.fasta)
        if not records:
            raise ValueError(f'no sequences in {cfg.input.fasta}')
        query = records[0]
    else:
        sequence = ''.join(cfg.input.sequence.split())
        query = Record(cfg.run.name, sequence)

    allowed = set('ABCDEFGHIKLMNPQRSTVWXYZ') | {cfg.input.chain_separator}
    bad = sorted(set(query.seq.upper()) - allowed)
    if bad:
        raise ValueError(f'query sequence holds unexpected characters: {bad}')

    path = cfg.seq_dir / 'query.fasta'
    seqio.write_fasta(path, [query])
    log.info('query: %d residues -> %s', len(query.seq), path)
    return query


def colabfold_command(cfg: Config, msa_input, out_dir, *, with_msa: bool) -> List[str]:
    """Assemble a colabfold_batch call from the folding section of the config."""
    cmd = [cfg.folding.colabfold_binary]
    if cfg.folding.amber:
        cmd.append('--amber')
    cmd += ['--num-recycle', str(cfg.folding.num_recycle),
            '--num-relax', str(cfg.folding.num_relax),
            '--num-models', str(cfg.folding.num_models)]
    if cfg.folding.use_gpu_relax:
        cmd.append('--use-gpu-relax')
    if with_msa:
        cmd += ['--msa-mode', cfg.msa.mode]
    if cfg.input.paired:
        cmd += ['--pair-mode', 'paired']
    cmd += list(cfg.folding.extra_args)
    cmd += [str(msa_input), str(out_dir)]
    return cmd


def run(cmd: Sequence[str]) -> None:
    log.info('$ %s', ' '.join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True)


def build_full_msa(cfg: Config) -> Path:
    """Run ColabFold on the query (or take a precomputed a3m), convert the
    alignment to aligned FASTA and apply the configured filters.

    Returns the path of the filtered full MSA.
    """
    query = write_query(cfg)
    cfg.af_full_dir.mkdir(parents=True, exist_ok=True)

    if cfg.msa.source == 'precomputed':
        a3m_path = Path(cfg.msa.precomputed_a3m)
        if not a3m_path.is_file():
            raise FileNotFoundError(f'msa.precomputed_a3m not found: {a3m_path}')
        log.info('using precomputed alignment %s', a3m_path)
    else:
        run(colabfold_command(cfg, cfg.seq_dir / 'query.fasta', cfg.af_full_dir,
                              with_msa=True))
        a3m_files = sorted(cfg.af_full_dir.glob('*.a3m'))
        if not a3m_files:
            raise FileNotFoundError(f'ColabFold wrote no .a3m in {cfg.af_full_dir}')
        a3m_path = a3m_files[0]

    _, a3m_records = seqio.read_a3m(a3m_path)
    if not a3m_records:
        raise ValueError(f'no sequences in {a3m_path}')

    lens = (seqio.chain_lengths(query.seq, cfg.input.chain_separator)
            if cfg.input.paired else [])
    records = seqio.a3m_to_fasta(a3m_records, lens, cfg.input.chain_separator)
    log.info('alignment: %d sequences', len(records))

    records = filter_msa(records, cfg)
    n = seqio.write_fasta(cfg.full_msa, records)
    log.info('full MSA: %d sequences -> %s', n, cfg.full_msa)
    return cfg.full_msa


def filter_msa(records: Sequence[Record], cfg: Config) -> List[Record]:
    """Apply the msa.filters section. The query is always kept, first."""
    filters = cfg.msa.filters
    sep = cfg.input.chain_separator
    query = records[0]
    kept = [query]

    query_len = seqio.alignment_length(query.seq, sep)
    query_cols = seqio.match_columns(query.seq).replace(sep, '')

    dropped = {'length': 0, 'gaps': 0, 'identity': 0, 'coverage': 0}

    for record in records[1:]:
        if seqio.alignment_length(record.seq, sep) != query_len:
            dropped['length'] += 1
            continue
        if (filters.max_gap_fraction is not None
                and seqio.gap_fraction(record.seq, sep) > filters.max_gap_fraction):
            dropped['gaps'] += 1
            continue
        if (filters.min_identity is not None or filters.max_identity is not None
                or filters.min_coverage is not None):
            cols = seqio.match_columns(record.seq).replace(sep, '')
            identity, coverage = seqio.identity_and_coverage(query_cols, cols)
            if filters.min_identity is not None and identity < filters.min_identity:
                dropped['identity'] += 1
                continue
            if filters.max_identity is not None and identity > filters.max_identity:
                dropped['identity'] += 1
                continue
            if filters.min_coverage is not None and coverage < filters.min_coverage:
                dropped['coverage'] += 1
                continue
        kept.append(record)

    for reason, count in dropped.items():
        if count:
            log.info('dropped %d sequences (%s)', count, reason)

    if filters.max_depth is not None and len(kept) > filters.max_depth:
        rng = random.Random(cfg.run.seed)
        rest = kept[1:]
        rng.shuffle(rest)
        kept = [query] + rest[:filters.max_depth - 1]
        log.info('capped MSA depth at %d sequences', filters.max_depth)

    if len(kept) < 2:
        raise ValueError(
            'the filters removed every sequence but the query; relax '
            'msa.filters (max_gap_fraction, min_identity, min_coverage)')
    return kept


def split_for_transformer(cfg: Config, max_tokens: Optional[int] = None) -> Path:
    """Shuffle the MSA and split it into chunks that fit the MSA Transformer.

    Every chunk starts with the query, so the chunks can be embedded
    independently and stitched back together afterwards.

    In paired mode the chain separator is removed and the chains are
    concatenated, as the one-hot encoder also does: the MSA Transformer
    alphabet has no ':' token, and esm's Alphabet.encode indexes its
    vocabulary directly, so a separator left in place raises a KeyError for
    every sequence.
    """
    max_tokens = max_tokens or cfg.representation.msa_transformer.max_tokens_per_chunk
    records = seqio.read_fasta(cfg.full_msa)
    if not records:
        raise ValueError(f'no sequences in {cfg.full_msa}')

    sep = cfg.input.chain_separator
    if any(sep in r.seq for r in records):
        records = [seqio.Record(r.description, r.seq.replace(sep, '')) for r in records]
        log.info('removed the %r chain separator before embedding', sep)

    out_dir = cfg.seq_dir / 'msa_split'
    if out_dir.exists():
        shutil.rmtree(out_dir)          # stale chunks would be embedded again
    out_dir.mkdir(parents=True)

    query, rest = records[0], list(records[1:])
    random.Random(cfg.run.seed).shuffle(rest)

    query_len = len(query.seq)
    chunk_size = max(1, int(max_tokens / query_len) - 1)

    n_chunks = 0
    for start in range(0, max(len(rest), 1), chunk_size):
        chunk = rest[start:start + chunk_size]
        if not chunk and n_chunks:
            break
        seqio.write_fasta(out_dir / f'msa_{n_chunks}.fasta', [query] + chunk)
        n_chunks += 1

    log.info('split %d sequences into %d chunks of up to %d (+ query) -> %s',
             len(rest), n_chunks, chunk_size, out_dir)
    return out_dir
