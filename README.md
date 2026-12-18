# Evolutionary Constraints Guide AlphaFold2 Prediction of Alternative Conformations and Inform Rational Mutation Design
Code for clustering MSA representations to drive AF2 predictions toward alternative states.

### Requirements: 
localcolabfold (please follow the installation guidelines: [localcolabfold-github](https://github.com/YoshitakaMo/localcolabfold))
 
As far as CUDA is concerned, we tested the code with the following configuration

```
$> nvidia-smi | grep CUDA 
| NVIDIA-SMI 530.30.02              Driver Version: 530.30.02    CUDA Version: 12.1     | 
```

Finally, we tested the code with the following python version
```
$> python3 --version
Python 3.10.2 
```

The packages needed to run the code are listed in `packages.txt`.

### Installation:
    - git clone https://github.com/RitAreaSciencePark/MSARC.git
    - cd MSARC
    - python -m venv conformer
    - source conformer/bin/activate
    - pip install -r packages.txt 

## Running from a configuration file

A run is described by a single YAML file: the query, how the MSA is built and
filtered, how sequences are represented, how they are clustered, and how the
predictions are analysed. Examples are in `configs/`.

```
python -m msarc validate -c configs/default.yaml     # check the settings
python -m msarc run      -c configs/default.yaml     # run the pipeline
sbatch run.sh configs/default.yaml                   # ... on a SLURM queue
```

The pipeline has six steps, which run in this order and each read what the
previous one wrote:

| step        | what it does                                              |
|-------------|-----------------------------------------------------------|
| `msa`       | ColabFold MSA for the query, converted and filtered        |
| `represent` | one vector per sequence (MSA Transformer, or one-hot)      |
| `distance`  | pairwise distance matrix, with optional dimension reduction|
| `cluster`   | cluster the MSA, write one sub-alignment per cluster       |
| `fold`      | AlphaFold2 prediction for every cluster                    |
| `analyze`   | RMSD, plDDT and size per cluster, plot, selection          |

`--from`, `--until` and `--only` select steps, so the expensive parts are not
repeated. Re-clustering with a different minimum cluster size costs seconds:

```
python -m msarc run -c configs/default.yaml --only cluster \
    --set clustering.ward_minsize.min_cluster_size=30
```

`--set KEY=VALUE` overrides any config value from the command line. The
settings actually used are written to
`<output_root>/<run name>/config.resolved.yaml` at the start of every run.

### What to cluster

`representation.type` chooses what the clustering sees:

- `msa_transformer` — ESM MSA Transformer embeddings (the published method).
- `onehot` — the alignment one-hot encoded, clustering the sequences directly.
  No GPU is needed for this step.

`distance.reduce` controls memory, which is what limits MSA depth: `none`
flattens the representation as before, `mean_pool` averages over alignment
columns, and `pca` projects onto `distance.pca_components` components.

### Clustering methods

`clustering.method` is one of `ward_minsize` (Ward linkage cut as finely as
possible while keeping every cluster at or above `min_cluster_size`), `dbscan`,
`hdbscan`, or `kmeans`. Each has its own section in the config; the minimum
cluster size lives there, for example:

```yaml
clustering:
  method: ward_minsize
  ward_minsize:
    min_cluster_size: 20
```

### Complexes

Set `input.paired: true` and separate the chains with `:` in the query. The
chains are folded with `--pair-mode paired`, the separator is dropped before
encoding, and each cluster is written as a paired multimer a3m.

### Tests

```
python -m pytest tests/ -q
```

## Legacy shell pipeline

The original scripts still work and are unchanged in behaviour:

    Place a txt file of "id sequence" lines in input_files/, then:
    - sbatch launch.sh input_file_name

