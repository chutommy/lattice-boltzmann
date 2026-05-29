#!/bin/bash
# strong scaling: fixed grid, 108 to 576 ranks on 8 nodes (2 sockets x 36 cores)

#SBATCH --job-name=lbm-mpi-strong-multinode
#SBATCH --nodes=8
#SBATCH --ntasks=576
#SBATCH --ntasks-per-node=72
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=out/strong_scaling_multinode_%j.out

set -euo pipefail

# One rank per physical core, packed in order, memory bound to the local
# NUMA domain.
SRUN=(srun --mpi=pmix --cpu-bind=cores --distribution=block:block
           --hint=nomultithread --mem-bind=local)

cores_per_node=72
procs="108 144 216 288 432 576"
repeats=5

# nx ny steps
grids=(
    "200      100     100000"
    "400      200     100000"
    "800      400     50000"
    "1000     500     10000"
    "2000     1000    10000"
    "4000     2000    5000"
    "8000     4000    2000"
    "16000    8000    400"
)

echo "# strong scaling (multinode) -- $(date)"

for ((i = 0; i < repeats; i++)); do
    for entry in "${grids[@]}"; do
        read -r nx ny steps <<< "$entry"

        for p in $procs; do
            nodes=$(( (p + cores_per_node - 1) / cores_per_node ))

            out=$("${SRUN[@]}" -n "$p" --nodes="$nodes" --ntasks-per-node="$cores_per_node" \
                      build/lbm nx="$nx" ny="$ny" steps="$steps" every=0 probe_x=-1 2>&1) \
                || { echo "nx=$nx ny=$ny steps=$steps p=$p nodes=$nodes FAILED"; continue; }

            wt=$(awk '/^Wall time/ {print $(NF-1)}' <<< "$out")
            ml=$(awk '/^MLUPS/     {print $NF}'     <<< "$out")
            echo "nx=$nx ny=$ny steps=$steps p=$p nodes=$nodes wall_s=$wt MLUPS=$ml"
        done
        echo "#"
    done
done

echo "# done -- $(date)"
