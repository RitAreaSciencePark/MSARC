"""Tests for the parts of the pipeline that need neither a GPU nor ColabFold.

    python -m pytest tests/ -q
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from msarc import cluster, config as config_mod, distance, represent, seqio
from msarc.config import ConfigError
from msarc.seqio import Record

ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'


def synthetic_msa(n_per_group=40, n_groups=3, length=30, seed=0):
    """An MSA with a clear group structure, so clustering has a right answer."""
    rng = random.Random(seed)
    query = ''.join(rng.choice(ALPHABET) for _ in range(length))
    records = [Record('query', query)]
    truth = []
    for group in range(n_groups):
        base = list(query)
        for pos in range(group * 8, group * 8 + 8):     # group-specific block
            base[pos % length] = ALPHABET[(group * 5) % len(ALPHABET)]
        for member in range(n_per_group):
            seq = list(base)
            seq[rng.randrange(length)] = rng.choice(ALPHABET)   # a little noise
            records.append(Record(f'g{group}_s{member}', ''.join(seq)))
            truth.append(group)
    return records, truth


def make_config(tmp_path, **overrides):
    data = {
        'run': {'name': 'test', 'output_root': str(tmp_path)},
        'input': {'sequence': 'ACDEFGHIKL'},
    }
    for dotted, value in overrides.items():
        node = data
        parts = dotted.split('.')
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return config_mod.from_dict(data)


# ----------------------------------------------------------------- config

def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match='min_clustre_size'):
        config_mod.from_dict({
            'run': {'name': 'x'}, 'input': {'sequence': 'ACD'},
            'clustering': {'ward_minsize': {'min_clustre_size': 20}}})


def test_unknown_clustering_method_is_rejected():
    with pytest.raises(ConfigError, match='clustering.method'):
        config_mod.from_dict({'run': {'name': 'x'}, 'input': {'sequence': 'ACD'},
                              'clustering': {'method': 'kmedoids'}})


def test_sequence_and_fasta_are_exclusive():
    with pytest.raises(ConfigError):
        config_mod.from_dict({'run': {'name': 'x'},
                              'input': {'sequence': 'ACD', 'fasta': 'a.fa'}})


def test_paired_without_separator_is_rejected():
    with pytest.raises(ConfigError, match='paired'):
        config_mod.from_dict({'run': {'name': 'x'},
                              'input': {'sequence': 'ACD', 'paired': True}})


def test_num_relax_zero_is_rejected():
    # the whole pipeline reads the relaxed rank 1 model
    with pytest.raises(ConfigError, match='num_relax'):
        config_mod.from_dict({'run': {'name': 'x'}, 'input': {'sequence': 'ACD'},
                              'folding': {'num_relax': 0}})


def test_mean_pool_rejected_for_onehot():
    with pytest.raises(ConfigError, match='mean_pool'):
        config_mod.from_dict({'run': {'name': 'x'}, 'input': {'sequence': 'ACD'},
                              'representation': {'type': 'onehot'},
                              'distance': {'reduce': 'mean_pool'}})


def test_overrides_and_roundtrip(tmp_path):
    path = tmp_path / 'c.yaml'
    path.write_text('run:\n  name: x\ninput:\n  sequence: ACD\n')
    cfg = config_mod.load(path, {'clustering.ward_minsize.min_cluster_size': 7})
    assert cfg.clustering.min_cluster_size == 7

    dumped = tmp_path / 'resolved.yaml'
    cfg.dump(dumped)
    assert config_mod.load(dumped).clustering.min_cluster_size == 7


def test_shipped_configs_are_valid():
    for path in sorted((Path(__file__).parent.parent / 'configs').glob('*.yaml')):
        config_mod.load(path)


# ------------------------------------------------------------------ seqio

def test_fasta_roundtrip_with_wrapped_sequences(tmp_path):
    path = tmp_path / 'a.fasta'
    path.write_text('>q description here\nACDE\nFGHI\n>s2\nACDEFGHI\n')
    records = seqio.read_fasta(path)
    assert [r.id for r in records] == ['q', 's2']
    assert records[0].seq == 'ACDEFGHI'          # the wrap is joined


def test_a3m_insertions_are_dropped():
    assert seqio.match_columns('AC-dDE.F') == 'AC-DEF'
    assert seqio.alignment_length('AC-dDE.F') == 6
    assert seqio.gap_fraction('AC--') == 0.5


def test_chain_lengths_and_residues():
    assert seqio.chain_lengths('AC-D:EFG') == [4, 3]
    assert seqio.residues('AC-D:EFG') == 'ACDEFG'


def test_query_copy_detection():
    query_residues = seqio.residues('ACDE:FGHI')
    assert seqio.is_query_copy('ACDE:FGHI', query_residues)
    assert seqio.is_query_copy('ACDE:----', query_residues)   # gap-padded copy
    assert not seqio.is_query_copy('WWWW:WWWW', query_residues)


def test_a3m_to_fasta_restores_chain_separator():
    records = [Record('q', 'ACDEfgFGHI')]
    out = seqio.a3m_to_fasta(records, [4, 4])
    assert out[0].seq == 'ACDE:FGHI'


def test_paired_a3m_layout():
    records = [Record('query', 'ACDE:FGHI'),
               Record('hit1', 'ACDW:FGHW'),
               Record('dup', 'ACDE:FGHI'),          # a copy of the query
               Record('wrong', 'AC:FGHI')]          # wrong chain layout
    comments, out = seqio.fasta_to_a3m(records, paired=True)

    assert comments == ['#4,4\t1,1']
    assert out[0].seq == 'ACDEFGHI'                 # paired query, no separator
    assert out[0].description == '101\t102'
    ids = [r.description for r in out]
    assert 'dup' not in ids and 'wrong' not in ids  # both skipped
    # one unpaired block per chain, opened by the gap-padded query
    assert out[-2].seq == 'ACDE----'
    assert out[-1].seq == '----FGHI'


def test_single_chain_a3m_is_passthrough():
    comments, out = seqio.fasta_to_a3m([Record('q', 'AC-DE'), Record('s', 'ACCDE')],
                                       paired=False)
    assert comments == []
    assert [r.seq for r in out] == ['AC-DE', 'ACCDE']


# ------------------------------------------------------- represent / distance

def test_onehot_shape_and_content(tmp_path):
    cfg = make_config(tmp_path, **{'representation.type': 'onehot'})
    records, _ = synthetic_msa(n_per_group=2, n_groups=1, length=10)
    seqio.write_fasta(cfg.full_msa, records)

    reps, ids = represent.onehot(cfg)
    assert reps.shape == (len(records), 10, 21)
    assert (reps.sum(axis=2) == 1).all()         # exactly one symbol per column
    assert list(ids) == [r.id for r in records]


def test_onehot_handles_chain_separator_and_unknowns(tmp_path):
    cfg = make_config(tmp_path, **{'representation.type': 'onehot',
                                   'input.sequence': 'ACDE:FGHI',
                                   'input.paired': True})
    seqio.write_fasta(cfg.full_msa, [Record('q', 'ACDE:FGHI'),
                                     Record('s', 'ACDX:FGHI')])
    reps, _ = represent.onehot(cfg)
    assert reps.shape == (2, 8, 21)              # separator removed
    assert reps[1, 3, -1] == 1.0                 # X encoded as a gap


def test_onehot_rejects_unaligned_msa(tmp_path):
    cfg = make_config(tmp_path, **{'representation.type': 'onehot'})
    seqio.write_fasta(cfg.full_msa, [Record('q', 'ACDE'), Record('s', 'ACD')])
    with pytest.raises(ValueError, match='aligned'):
        represent.onehot(cfg)


def test_reduce_modes_change_dimension(tmp_path):
    cfg = make_config(tmp_path, **{'distance.reduce': 'mean_pool'})
    reps = np.random.default_rng(0).normal(size=(20, 12, 8))
    assert distance.reduce_reps(reps, cfg).shape == (20, 8)

    cfg = make_config(tmp_path, **{'distance.reduce': 'pca', 'distance.pca_components': 4})
    assert distance.reduce_reps(reps, cfg).shape == (20, 4)

    cfg = make_config(tmp_path)
    assert distance.reduce_reps(reps, cfg).shape == (20, 96)


def test_distance_matrix_is_symmetric(tmp_path):
    cfg = make_config(tmp_path)
    reps = np.random.default_rng(1).normal(size=(15, 4, 3))
    dist = distance.compute(reps, cfg)
    assert dist.shape == (15, 15)
    assert np.allclose(dist, dist.T)
    assert np.allclose(np.diag(dist), 0)


# ---------------------------------------------------------------- clustering

def _clustered(tmp_path, method, **overrides):
    cfg = make_config(tmp_path, **{'representation.type': 'onehot',
                                   'clustering.method': method, **overrides})
    records, truth = synthetic_msa()
    seqio.write_fasta(cfg.full_msa, records)
    reps, ids = represent.onehot(cfg)
    dist = distance.compute(reps, cfg)
    return cfg, cluster.compute(dist, ids, cfg), ids, truth, dist


def test_ward_recovers_the_groups(tmp_path):
    cfg, labels, ids, truth, _ = _clustered(
        tmp_path, 'ward_minsize', **{'clustering.ward_minsize.min_cluster_size': 10})
    # the query is row 0 and has no group; check the rest
    assert len(set(labels[1:].tolist())) == 3
    for group in range(3):
        members = {labels[1:][i] for i, g in enumerate(truth) if g == group}
        assert len(members) == 1, 'a planted group was split'


def test_ward_respects_min_cluster_size(tmp_path):
    for min_size in (5, 10, 25):
        cfg, labels, *_ = _clustered(
            tmp_path / str(min_size), 'ward_minsize',
            **{'clustering.ward_minsize.min_cluster_size': min_size})
        sizes = np.bincount(labels)[1:]
        assert sizes[sizes > 0].min() >= min_size


def test_ward_raises_when_min_size_cannot_be_met(tmp_path):
    with pytest.raises((RuntimeError, ValueError), match='min_cluster_size|at least'):
        _clustered(tmp_path, 'ward_minsize',
                   **{'clustering.ward_minsize.min_cluster_size': 10_000})


def test_hdbscan_and_kmeans_run(tmp_path):
    _, labels, *_ = _clustered(tmp_path / 'h', 'hdbscan',
                               **{'clustering.hdbscan.min_cluster_size': 10})
    assert len(set(labels.tolist()) - {-1}) >= 2

    _, labels, *_ = _clustered(tmp_path / 'k', 'kmeans',
                               **{'clustering.kmeans.n_clusters': 3})
    assert len(set(labels.tolist())) == 3


def test_cluster_fastas_carry_the_query_exactly_once(tmp_path):
    cfg, labels, ids, _, _ = _clustered(
        tmp_path, 'ward_minsize', **{'clustering.ward_minsize.min_cluster_size': 10})
    paths = cluster.write_cluster_fastas(labels, ids, cfg)
    assert paths

    query = seqio.read_fasta(cfg.full_msa)[0]
    for path in paths:
        records = seqio.read_fasta(path)
        assert records[0].seq == query.seq, 'query is not first'
        assert sum(r.seq == query.seq for r in records) == 1, 'query appears twice'
        assert len({r.id for r in records}) == len(records), 'duplicate ids'


def test_noise_is_not_written(tmp_path):
    cfg = make_config(tmp_path, **{'representation.type': 'onehot'})
    records, _ = synthetic_msa(n_per_group=12, n_groups=2, length=20)
    seqio.write_fasta(cfg.full_msa, records)
    _, ids = represent.onehot(cfg)

    labels = np.zeros(len(records), dtype=int)
    labels[:5] = -1                                     # pretend these are noise
    paths = cluster.write_cluster_fastas(labels, ids, cfg)
    written = {r.id for p in paths for r in seqio.read_fasta(p)}
    assert not (written & {str(i) for i in ids[:5]} - {records[0].id})


# --------------------------------------------------------------------- fold

def test_strip_hydrogens_uses_the_element_column(tmp_path):
    from msarc import fold
    src = tmp_path / 'in.pdb'
    src.write_text(
        'ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00  0.00           N\n'
        'ATOM      2  HA  ALA A   1      11.104   6.134  -6.504  1.00  0.00           H\n'
        'ATOM      3  CA  ALA A   1      12.104   6.134  -6.504  1.00  0.00           C\n'
        'END\n')
    dst = tmp_path / 'out.pdb'
    assert fold.strip_hydrogens(src, dst) == 2
    assert ' H\n' not in dst.read_text()


def test_rank1_requires_exactly_one_match(tmp_path):
    from msarc import fold
    directory = tmp_path / 'cluster_1'
    directory.mkdir()
    with pytest.raises(FileNotFoundError):
        fold.rank1_pdb(directory)
    (directory / 'cluster_1_relaxed_rank_001_model_3.pdb').write_text('ATOM\n')
    assert fold.rank1_pdb(directory).name.endswith('model_3.pdb')
    (directory / 'cluster_1_relaxed_rank_001_model_4.pdb').write_text('ATOM\n')
    with pytest.raises(RuntimeError, match='several'):
        fold.rank1_pdb(directory)


# ------------------------------------------------------- transformer chunking

def test_split_removes_the_chain_separator(tmp_path):
    """The ESM alphabet has no ':' token and Alphabet.encode indexes its
    vocabulary directly, so a separator left in a chunk raises KeyError for
    every sequence and nothing gets embedded."""
    from msarc import msa as msa_mod

    cfg = make_config(tmp_path, **{'input.sequence': 'ACDE:FGHI',
                                   'input.paired': True})
    records = [Record('query', 'ACDE:FGHI')]
    records += [Record(f's{i}', 'ACDW:FGHW') for i in range(5)]
    seqio.write_fasta(cfg.full_msa, records)

    out_dir = msa_mod.split_for_transformer(cfg)
    chunks = sorted(out_dir.glob('msa_*.fasta'))
    assert chunks

    for chunk in chunks:
        written = seqio.read_fasta(chunk)
        assert all(':' not in r.seq for r in written), 'separator reached the model'
        assert len({len(r.seq) for r in written}) == 1, 'chunk is not aligned'
        assert written[0].id == 'query', 'chunk does not start with the query'
        assert written[0].seq == 'ACDEFGHI'


def test_split_chunks_keep_single_chain_sequences_intact(tmp_path):
    from msarc import msa as msa_mod

    cfg = make_config(tmp_path)
    records, _ = synthetic_msa(n_per_group=5, n_groups=2, length=12)
    seqio.write_fasta(cfg.full_msa, records)

    out_dir = msa_mod.split_for_transformer(cfg)
    written = {r.id: r.seq for c in out_dir.glob('msa_*.fasta')
               for r in seqio.read_fasta(c)}
    for record in records:
        assert written[record.id] == record.seq


def test_every_sequence_appears_in_exactly_one_chunk(tmp_path):
    """The query is repeated in each chunk on purpose; collect_chunks drops the
    repeats. Everything else must appear exactly once, or the stitched matrix
    will not line up with the full MSA."""
    from collections import Counter

    from msarc import msa as msa_mod

    cfg = make_config(tmp_path, **{'representation.msa_transformer.max_tokens_per_chunk': 400})
    records, _ = synthetic_msa(n_per_group=30, n_groups=3, length=20)
    seqio.write_fasta(cfg.full_msa, records)

    out_dir = msa_mod.split_for_transformer(cfg)
    chunks = sorted(out_dir.glob('msa_*.fasta'))
    assert len(chunks) > 1, 'this test needs more than one chunk'

    counts = Counter(r.id for c in chunks for r in seqio.read_fasta(c))
    query_id = records[0].id
    assert counts[query_id] == len(chunks)
    del counts[query_id]
    assert set(counts.values()) == {1}
    assert len(counts) == len(records) - 1
