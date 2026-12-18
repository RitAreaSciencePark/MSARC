"""Reading and writing of FASTA and a3m alignments.

One implementation for the whole pipeline. Everything here works on plain
`Record` objects and never touches the filesystem layout.

a3m convention: lowercase letters and '.' are insertions relative to the query
and are not alignment columns; uppercase letters and '-' are match states.
In a paired alignment chains are separated by ':' in FASTA, and simply
concatenated in the a3m, with the per-chain lengths given in the '#' header.
"""
from __future__ import annotations

import string
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

_INSERTION_CHARS = string.ascii_lowercase + '.'
STRIP_INSERTIONS = str.maketrans('', '', _INSERTION_CHARS)
STRIP_INSERTIONS_AND_NULL = str.maketrans('', '', _INSERTION_CHARS + '*\x00')


@dataclass
class Record:
    description: str      # the header line without '>'
    seq: str

    @property
    def id(self) -> str:
        """First whitespace- or tab-separated token of the header."""
        return self.description.split()[0].split('\t')[0] if self.description.strip() else ''


# --------------------------------------------------------------------------
# reading / writing
# --------------------------------------------------------------------------

def read_fasta(path) -> List[Record]:
    """Read a FASTA or a3m file. Multi-line sequences are joined."""
    records: List[Record] = []
    comments: List[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip('\n').replace('\x00', '')
            if not line.strip():
                continue
            if line.startswith('#') and not records:
                comments.append(line)
                continue
            if line.startswith('>'):
                records.append(Record(line[1:], ''))
            elif records:
                records[-1].seq += line.strip()
    return [r for r in records if r.seq]


def read_a3m(path) -> Tuple[List[str], List[Record]]:
    """Like read_fasta, but also returns the leading '#' comment lines that
    ColabFold uses to describe a multimer alignment."""
    comments: List[str] = []
    records: List[Record] = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip('\n').replace('\x00', '')
            if not line.strip():
                continue
            if line.startswith('#') and not records:
                comments.append(line)
            elif line.startswith('>'):
                records.append(Record(line[1:], ''))
            elif records:
                records[-1].seq += line.strip()
    return comments, [r for r in records if r.seq]


def write_fasta(path, records: Iterable[Record], comments: Sequence[str] = ()) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, 'w') as fh:
        for comment in comments:
            fh.write(comment + '\n')
        for record in records:
            fh.write(f'>{record.description}\n{record.seq}\n')
            n += 1
    return n


# --------------------------------------------------------------------------
# alignment helpers
# --------------------------------------------------------------------------

def match_columns(seq: str) -> str:
    """Drop a3m insertions, leaving one character per alignment column."""
    return seq.translate(STRIP_INSERTIONS)


def residues(seq: str, chain_separator: str = ':') -> str:
    """Bare residues: no gaps, no insertions, no chain separator."""
    return (seq.translate(STRIP_INSERTIONS)
               .replace('-', '')
               .replace(chain_separator, '')
               .upper())


def gap_fraction(seq: str, chain_separator: str = ':') -> float:
    aligned = match_columns(seq).replace(chain_separator, '')
    return aligned.count('-') / len(aligned) if aligned else 1.0


def alignment_length(seq: str, chain_separator: str = ':') -> int:
    return len(match_columns(seq).replace(chain_separator, ''))


def chain_lengths(seq: str, chain_separator: str = ':') -> List[int]:
    """Number of alignment columns per chain."""
    return [len(match_columns(chunk)) for chunk in seq.split(chain_separator)]


def identity_and_coverage(query_cols: str, target_cols: str,
                          mode: str = 'aligned') -> Tuple[float, float]:
    """Percent identity and coverage of a target against the query.

    mode 'aligned': identity over positions where both have a residue.
    mode 'query':   identity over the query's residues.
    """
    if len(query_cols) != len(target_cols):
        raise ValueError(f'aligned length mismatch: {len(target_cols)} vs query '
                         f'{len(query_cols)}')
    q_len = aligned = identical = 0
    for a, b in zip(query_cols, target_cols):
        if a == '-':
            continue
        q_len += 1
        if b == '-':
            continue
        aligned += 1
        if a.upper() == b.upper():
            identical += 1

    if q_len == 0:
        return 0.0, 0.0
    coverage = 100.0 * aligned / q_len
    if mode == 'query':
        identity = 100.0 * identical / q_len
    else:
        identity = 100.0 * identical / aligned if aligned else 0.0
    return identity, coverage


def is_query_copy(seq: str, query_residues: str, chain_separator: str = ':') -> bool:
    """True for the query itself and for gap-padded copies of it, which
    ColabFold adds at the head of each unpaired block."""
    core = residues(seq, chain_separator)
    return bool(core) and (core == query_residues or core in query_residues)


# --------------------------------------------------------------------------
# format conversion
# --------------------------------------------------------------------------

def a3m_to_fasta(records: Sequence[Record], chain_lens: Sequence[int] = (),
                 chain_separator: str = ':') -> List[Record]:
    """Turn an a3m into an aligned FASTA: insertions dropped, residues upper
    cased, and - for a multimer - a chain separator put back between chains.

    This replaces `reformat.pl -r a3m fas`, which is what the shell pipeline
    used to shell out to.
    """
    out: List[Record] = []
    for record in records:
        seq = record.seq.translate(STRIP_INSERTIONS_AND_NULL).upper()
        if len(chain_lens) > 1:
            if len(seq) != sum(chain_lens):
                continue                      # row does not match the query layout
            chunks, pos = [], 0
            for length in chain_lens:
                chunks.append(seq[pos:pos + length])
                pos += length
            seq = chain_separator.join(chunks)
        out.append(Record(record.description, seq))
    return out


def fasta_to_a3m(records: Sequence[Record], paired: bool,
                 chain_separator: str = ':') -> Tuple[List[str], List[Record]]:
    """Turn an aligned FASTA into an a3m ColabFold will accept.

    Single chain: an aligned FASTA already is a valid a3m, so only the header
    is normalised.

    Paired: the chains are concatenated and the file is laid out the way
    ColabFold expects for a multimer - a '#' line with the chain lengths, then
    the paired block (paired query first, then the paired hits), then one
    unpaired block per chain, each opened by a gap-padded copy of the query.
    """
    if not records:
        raise ValueError('no sequences to convert')

    query = records[0]
    if not paired:
        return [], [Record(r.description, r.seq) for r in records]

    lens = chain_lengths(query.seq, chain_separator)
    if len(lens) < 2:
        raise ValueError(f'paired mode, but the query holds no '
                         f'{chain_separator!r} chain separator')
    n_chains = len(lens)
    query_residues_ = residues(query.seq, chain_separator)

    comments = ['#' + ','.join(map(str, lens)) + '\t' + ','.join('1' for _ in lens)]

    def paired_header(description: str) -> str:
        """ColabFold splits a paired row's header on TAB, one name per chain."""
        fields = description.split('\t')
        if len(fields) < n_chains:
            fields = [fields[0].split()[0]] * n_chains
        return '\t'.join(fields)

    out = [Record('\t'.join(str(101 + i) for i in range(n_chains)),
                  query.seq.replace(chain_separator, ''))]

    for record in records[1:]:
        if chain_lengths(record.seq, chain_separator) != lens:
            continue                                   # does not match the layout
        if is_query_copy(record.seq, query_residues_, chain_separator):
            continue                                   # query is written once, on top
        out.append(Record(paired_header(record.description),
                          record.seq.replace(chain_separator, '')))

    # unpaired block per chain, opened by the gap-padded query
    chains = query.seq.split(chain_separator)
    for i in range(n_chains):
        row = ''.join(match_columns(chains[j]) if j == i else '-' * lens[j]
                      for j in range(n_chains))
        out.append(Record(str(101 + i), row))

    return comments, out
