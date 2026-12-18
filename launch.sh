#!/bin/bash

#SBATCH --partition=DGX
#SBATCH --job-name=conformations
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
	echo "usage: sbatch launch.sh <input_file_name>" >&2
	exit 1
fi

input_file="input_files/$1"

if [ ! -f "$input_file" ]; then
	echo "input file not found: $input_file" >&2
	exit 1
fi

# skip blank lines and comments
mapfile -t proteins < <(awk 'NF && $1 !~ /^#/ {print $1}' "$input_file")

if [ ${#proteins[@]} -eq 0 ]; then
	echo "no entries in $input_file" >&2
	exit 1
fi

failed=()

for name in "${proteins[@]}"
do
	# exact match on the first field: a plain grep also matches ids that merely
	# contain this one, which silently concatenates two sequences
	seq=$(awk -v n="$name" '$1 == n {print $2}' "$input_file")

	if [ -z "$seq" ]; then
		echo "no sequence for '$name' in $input_file, skipping" >&2
		failed+=("$name")
		continue
	fi

	if [ "$(printf '%s\n' "$seq" | wc -l)" -gt 1 ]; then
		echo "'$name' appears more than once in $input_file, skipping" >&2
		failed+=("$name")
		continue
	fi

	echo "=== $name ==="

	{
		bash pipeline/1_full_af.sh "$name" "$seq" &&
		srun bash pipeline/2_MSA-Transformer_reps_dist.sh "$name" &&
		bash pipeline/3_cluster_AF.sh "$name" &&
		python scripts/rmsd_from_full_AF.py "$name"
	} || {
		echo "pipeline failed for '$name', continuing with the next protein" >&2
		failed+=("$name")
	}

done

if [ ${#failed[@]} -gt 0 ]; then
	echo "failed: ${failed[*]}" >&2
fi

date

[ ${#failed[@]} -eq 0 ]
