#!/bin/bash

set -euo pipefail
shopt -s nullglob

name_in=$1
name="${name_in%/}"

input="output_files/$name/clusters/"
path_full="output_files/$name/AF_full/"
path="output_files/$name/AF_clusters/"
output="output_files/$name/results/"

mkdir -p "$path"
mkdir -p "$output"

python scripts/clustering.py "$name"

for msa in "$input"*.fasta
do
    # NOTE: a separate variable, not $name: the previous version reassigned
    # $name here and clobbered the protein name for the rest of the script
    cluster=$(basename "$msa" .fasta)

    perl "scripts/reformat.pl" -v 0 -r fas a3m "$msa" "$input$cluster.a3m"
    colabfold_batch --amber --num-recycle 3 --num-relax 1 --num-models 5 \
        --use-gpu-relax "$input$cluster.a3m" "$path$cluster"
done

full_pdb=("$path_full"*_relaxed_rank_001*.pdb)
if [ ${#full_pdb[@]} -eq 0 ]; then
    echo "no relaxed rank 1 prediction in $path_full" >&2
    exit 1
fi
awk '{ if ($12 != "H") print $0 }' "${full_pdb[0]}" > "$output/fullMSA_noH.pdb"

for cluster_dir in "$path"cluster_*/
do
    i=$(basename "$cluster_dir" | grep -oP 'cluster_\K\d+')
    ranked=("$cluster_dir/cluster_${i}_relaxed_rank_001"*.pdb)
    if [ ${#ranked[@]} -eq 0 ]; then
        echo "no relaxed rank 1 prediction for cluster $i, skipping" >&2
        continue
    fi
    awk '{ if ($12 != "H") print $0 }' "${ranked[0]}" > "$output/clus$i.pdb"
done
