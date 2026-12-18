#!/bin/bash
#
# Run MSARC from a configuration file on a SLURM queue:
#
#     sbatch run.sh configs/default.yaml
#     sbatch run.sh configs/default.yaml --from cluster
#     sbatch run.sh configs/a.yaml configs/b.yaml      # several runs, in order
#
# Any option after the config files is passed through to `python -m msarc run`.

#SBATCH --partition=DGX
#SBATCH --job-name=msarc
#SBATCH --nodes=1
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=50
#SBATCH --mem-per-cpu=2g
#SBATCH --time=50:00:00

set -uo pipefail

date

#export PATH="/path/to/your/localcolabfold/colabfold-conda/bin:$PATH"
source conformer/bin/activate

if [ $# -lt 1 ]; then
	echo "usage: sbatch run.sh <config.yaml> [more configs...] [msarc options]" >&2
	exit 1
fi

configs=()
options=()
for arg in "$@"; do
	if [ ${#options[@]} -eq 0 ] && [ -f "$arg" ]; then
		configs+=("$arg")
	else
		options+=("$arg")
	fi
done

if [ ${#configs[@]} -eq 0 ]; then
	echo "no readable config file among: $*" >&2
	exit 1
fi

failed=()
for config in "${configs[@]}"; do
	echo "=== $config ==="
	if ! python -m msarc run -c "$config" ${options[@]+"${options[@]}"}; then
		echo "run failed: $config" >&2
		failed+=("$config")
	fi
done

if [ ${#failed[@]} -gt 0 ]; then
	echo "failed: ${failed[*]}" >&2
fi

date

[ ${#failed[@]} -eq 0 ]
