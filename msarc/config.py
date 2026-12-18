"""Configuration for an MSARC run.

A run is described entirely by a YAML file. Every parameter that used to be a
constant inside a script, or a positional command line argument, lives here.
Unknown keys are rejected rather than ignored, so a typo in a config fails
immediately instead of silently leaving a default in place.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

CLUSTERING_METHODS = ('ward_minsize', 'dbscan', 'hdbscan', 'kmeans')
REPRESENTATIONS = ('msa_transformer', 'onehot')
REDUCTIONS = ('none', 'mean_pool', 'pca')
METRICS = ('euclidean', 'cosine', 'hamming')
MSA_SOURCES = ('colabfold', 'precomputed')


class ConfigError(ValueError):
    """Raised when a configuration file is invalid."""


# --------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------

@dataclass
class RunSection:
    name: str = ''
    output_root: str = 'output_files'
    seed: int = 42
    overwrite: bool = False

    def validate(self):
        if not self.name:
            raise ConfigError("run.name is required (it names the output directory)")
        if '/' in self.name:
            raise ConfigError(f"run.name must not contain '/': {self.name!r}")


@dataclass
class InputSection:
    sequence: Optional[str] = None
    fasta: Optional[str] = None
    paired: bool = False
    chain_separator: str = ':'

    def validate(self):
        if bool(self.sequence) == bool(self.fasta):
            raise ConfigError("give exactly one of input.sequence or input.fasta")
        if self.sequence and self.paired and self.chain_separator not in self.sequence:
            raise ConfigError(
                f"input.paired is true but input.sequence holds no "
                f"{self.chain_separator!r} to separate the chains")
        if self.sequence and not self.paired and self.chain_separator in self.sequence:
            raise ConfigError(
                f"input.sequence holds a {self.chain_separator!r} chain separator "
                f"but input.paired is false")


@dataclass
class FilterSection:
    max_gap_fraction: Optional[float] = 0.20
    min_identity: Optional[float] = None
    max_identity: Optional[float] = None
    min_coverage: Optional[float] = None
    max_depth: Optional[int] = None

    def validate(self):
        if self.max_gap_fraction is not None and not 0.0 <= self.max_gap_fraction <= 1.0:
            raise ConfigError("msa.filters.max_gap_fraction must be a fraction in [0, 1]")
        for key in ('min_identity', 'max_identity', 'min_coverage'):
            value = getattr(self, key)
            if value is not None and not 0.0 <= value <= 100.0:
                raise ConfigError(f"msa.filters.{key} is a percentage in [0, 100]")
        if (self.min_identity is not None and self.max_identity is not None
                and self.min_identity > self.max_identity):
            raise ConfigError("msa.filters.min_identity must not exceed max_identity")
        if self.max_depth is not None and self.max_depth < 2:
            raise ConfigError("msa.filters.max_depth must be at least 2")


@dataclass
class MsaSection:
    source: str = 'colabfold'
    mode: str = 'mmseqs2_uniref_env'
    precomputed_a3m: Optional[str] = None
    filters: FilterSection = field(default_factory=FilterSection)

    def validate(self):
        if self.source not in MSA_SOURCES:
            raise ConfigError(f"msa.source must be one of {MSA_SOURCES}, got {self.source!r}")
        if self.source == 'precomputed' and not self.precomputed_a3m:
            raise ConfigError("msa.source is 'precomputed' but msa.precomputed_a3m is not set")
        self.filters.validate()


@dataclass
class MsaTransformerSection:
    model: str = 'esm_msa1b_t12_100M_UR50S'
    layer: int = 12
    max_tokens_per_chunk: int = 16000
    max_length: int = 1023
    gpus: int = 1


@dataclass
class OnehotSection:
    alphabet: str = 'ACDEFGHIKLMNPQRSTVWY-'
    unknown_as: str = 'gap'

    def validate(self):
        if self.unknown_as not in ('gap', 'zeros'):
            raise ConfigError("representation.onehot.unknown_as must be 'gap' or 'zeros'")
        if len(set(self.alphabet)) != len(self.alphabet):
            raise ConfigError("representation.onehot.alphabet has repeated characters")


@dataclass
class RepresentationSection:
    type: str = 'msa_transformer'
    msa_transformer: MsaTransformerSection = field(default_factory=MsaTransformerSection)
    onehot: OnehotSection = field(default_factory=OnehotSection)

    def validate(self):
        if self.type not in REPRESENTATIONS:
            raise ConfigError(
                f"representation.type must be one of {REPRESENTATIONS}, got {self.type!r}")
        self.onehot.validate()


@dataclass
class DistanceSection:
    metric: str = 'euclidean'
    reduce: str = 'none'
    pca_components: int = 50
    standardize: bool = False

    def validate(self):
        if self.metric not in METRICS:
            raise ConfigError(f"distance.metric must be one of {METRICS}, got {self.metric!r}")
        if self.reduce not in REDUCTIONS:
            raise ConfigError(f"distance.reduce must be one of {REDUCTIONS}, got {self.reduce!r}")
        if self.reduce == 'pca' and self.pca_components < 1:
            raise ConfigError("distance.pca_components must be at least 1")


@dataclass
class WardMinsizeSection:
    min_cluster_size: int = 20
    max_clusters: Optional[int] = None


@dataclass
class DbscanSection:
    min_cluster_size: int = 20
    eps: Any = 'auto'
    eps_range: List[float] = field(default_factory=lambda: [100.0, 300.0, 5.0])


@dataclass
class HdbscanSection:
    min_cluster_size: int = 20
    min_samples: Optional[int] = None


@dataclass
class KmeansSection:
    n_clusters: int = 10


@dataclass
class ClusteringSection:
    method: str = 'ward_minsize'
    ward_minsize: WardMinsizeSection = field(default_factory=WardMinsizeSection)
    dbscan: DbscanSection = field(default_factory=DbscanSection)
    hdbscan: HdbscanSection = field(default_factory=HdbscanSection)
    kmeans: KmeansSection = field(default_factory=KmeansSection)
    dedup_query: bool = True
    plot_dendrogram: bool = True

    def validate(self):
        if self.method not in CLUSTERING_METHODS:
            raise ConfigError(
                f"clustering.method must be one of {CLUSTERING_METHODS}, got {self.method!r}")
        if self.method == 'dbscan':
            if self.dbscan.eps != 'auto' and not isinstance(self.dbscan.eps, (int, float)):
                raise ConfigError("clustering.dbscan.eps must be a number or 'auto'")
            if self.dbscan.eps == 'auto' and len(self.dbscan.eps_range) != 3:
                raise ConfigError(
                    "clustering.dbscan.eps_range must be [start, stop, step]")
        if self.method == 'kmeans' and self.kmeans.n_clusters < 2:
            raise ConfigError("clustering.kmeans.n_clusters must be at least 2")
        for name in ('ward_minsize', 'dbscan', 'hdbscan'):
            section = getattr(self, name)
            if section.min_cluster_size < 1:
                raise ConfigError(f"clustering.{name}.min_cluster_size must be at least 1")

    @property
    def min_cluster_size(self) -> Optional[int]:
        """The active method's minimum cluster size, if it has one."""
        section = getattr(self, self.method, None)
        return getattr(section, 'min_cluster_size', None)


@dataclass
class FoldingSection:
    enabled: bool = True
    num_models: int = 5
    num_recycle: int = 3
    num_relax: int = 1
    amber: bool = True
    use_gpu_relax: bool = True
    max_clusters_to_fold: Optional[int] = None
    colabfold_binary: str = 'colabfold_batch'
    extra_args: List[str] = field(default_factory=list)

    def validate(self):
        if self.num_relax > self.num_models:
            raise ConfigError("folding.num_relax must not exceed folding.num_models")
        if self.num_relax < 1:
            raise ConfigError(
                "folding.num_relax must be at least 1: the pipeline analyses the "
                "relaxed rank 1 prediction")


@dataclass
class SelectionSection:
    min_rmsd: float = 0.0
    min_plddt: float = 0.0


@dataclass
class AnalysisSection:
    enabled: bool = True
    rmsd_selection: str = 'name N and protein'
    selection: SelectionSection = field(default_factory=SelectionSection)

    def validate(self):
        if not 0.0 <= self.selection.min_plddt <= 100.0:
            raise ConfigError("analysis.selection.min_plddt is a plDDT in [0, 100]")
        if self.selection.min_rmsd < 0.0:
            raise ConfigError("analysis.selection.min_rmsd must not be negative")


@dataclass
class Config:
    run: RunSection = field(default_factory=RunSection)
    input: InputSection = field(default_factory=InputSection)
    msa: MsaSection = field(default_factory=MsaSection)
    representation: RepresentationSection = field(default_factory=RepresentationSection)
    distance: DistanceSection = field(default_factory=DistanceSection)
    clustering: ClusteringSection = field(default_factory=ClusteringSection)
    folding: FoldingSection = field(default_factory=FoldingSection)
    analysis: AnalysisSection = field(default_factory=AnalysisSection)

    # ---------------------------------------------------------------- paths
    @property
    def out_dir(self) -> Path:
        return Path(self.run.output_root) / self.run.name

    @property
    def seq_dir(self) -> Path:
        return self.out_dir / 'sequence_files'

    @property
    def reps_dir(self) -> Path:
        suffix = {'msa_transformer': 'reps_MSATransformer', 'onehot': 'reps_onehot'}
        return self.out_dir / suffix[self.representation.type]

    @property
    def clusters_dir(self) -> Path:
        return self.out_dir / 'clusters'

    @property
    def af_full_dir(self) -> Path:
        return self.out_dir / 'AF_full'

    @property
    def af_clusters_dir(self) -> Path:
        return self.out_dir / 'AF_clusters'

    @property
    def results_dir(self) -> Path:
        return self.out_dir / 'results'

    @property
    def full_msa(self) -> Path:
        return self.seq_dir / 'full_MSA.fasta'

    # ------------------------------------------------------------ lifecycle
    def validate(self) -> 'Config':
        for f in fields(self):
            section = getattr(self, f.name)
            if hasattr(section, 'validate'):
                section.validate()
        if self.representation.type == 'onehot' and self.distance.reduce == 'mean_pool':
            raise ConfigError(
                "distance.reduce 'mean_pool' averages over alignment columns, which "
                "destroys a one-hot encoding; use 'none' or 'pca'")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def dump(self, path) -> None:
        """Write the fully resolved configuration, so an output directory always
        records the settings that produced it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, default_flow_style=False)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

# dataclass field types are strings under `from __future__ import annotations`,
# so resolve the nested sections explicitly instead of relying on f.type
_NESTED = {
    Config: {'run': RunSection, 'input': InputSection, 'msa': MsaSection,
             'representation': RepresentationSection, 'distance': DistanceSection,
             'clustering': ClusteringSection, 'folding': FoldingSection,
             'analysis': AnalysisSection},
    MsaSection: {'filters': FilterSection},
    RepresentationSection: {'msa_transformer': MsaTransformerSection,
                            'onehot': OnehotSection},
    ClusteringSection: {'ward_minsize': WardMinsizeSection, 'dbscan': DbscanSection,
                        'hdbscan': HdbscanSection, 'kmeans': KmeansSection},
    AnalysisSection: {'selection': SelectionSection},
}


def _from_dict(cls, data: Any, path: str = ''):
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'} must be a mapping, got {type(data).__name__}")

    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        where = f"{path}." if path else ""
        raise ConfigError(
            f"unknown option{'s' if len(unknown) > 1 else ''}: "
            f"{', '.join(where + u for u in unknown)}. "
            f"Valid keys here: {', '.join(sorted(known))}")

    nested = _NESTED.get(cls, {})
    kwargs = {}
    for key, value in data.items():
        child_path = f"{path}.{key}" if path else key
        if key in nested:
            kwargs[key] = _from_dict(nested[key], value, child_path)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def from_dict(data: Dict[str, Any]) -> Config:
    return _from_dict(Config, copy.deepcopy(data)).validate()


def load(path, overrides: Optional[Dict[str, Any]] = None) -> Config:
    """Load a YAML config. `overrides` maps dotted keys to values, e.g.
    {'clustering.ward_minsize.min_cluster_size': 30}."""
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")

    for dotted, value in (overrides or {}).items():
        node = data
        parts = dotted.split('.')
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ConfigError(f"cannot set {dotted}: {part} is not a section")
        node[parts[-1]] = value

    try:
        return from_dict(data)
    except TypeError as exc:                     # unexpected keyword, wrong arity
        raise ConfigError(f"invalid configuration in {path}: {exc}") from exc
