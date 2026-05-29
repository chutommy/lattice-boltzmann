#!/bin/bash
# strong scaling: fixed grid, 1 to 72 ranks on 1 node (2 sockets x 36 cores)

#SBATCH --job-name=lbm-mpi-strong-1node
#SBATCH --nodes=1
#SBATCH --ntasks=72
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=out/strong_scaling_1node_%j.out

set -euo pipefail

# One rank per physical core, packed in order, memory bound to the local
# NUMA domain.
SRUN=(srun --mpi=pmix --cpu-bind=cores --distribution=block:block
           --hint=nomultithread --mem-bind=local)

procs="1 2 4 8 16 32 64 72"
repeats=5

# nx ny steps
grids=(
    "200      100     10000"
    "400      200     10000"
    "800      400     5000"
    "1000     500     1000"
    "2000     1000    1000"
    "4000     2000    500"
    "8000     4000    200"
    "16000    8000    100"
)

echo "# strong scaling (1 node) -- $(date)"

for ((i = 0; i < repeats; i++)); do
    for entry in "${grids[@]}"; do
        read -r nx ny steps <<< "$entry"

        for p in $procs; do
            out=$("${SRUN[@]}" -n "$p" --nodes=1 \
                      build/lbm nx="$nx" ny="$ny" steps="$steps" every=0 probe_x=-1 2>&1) \
                || { echo "nx=$nx ny=$ny steps=$steps p=$p FAILED"; continue; }

            wt=$(awk '/^Wall time/ {print $(NF-1)}' <<< "$out")
            ml=$(awk '/^MLUPS/     {print $NF}'     <<< "$out")
            echo "nx=$nx ny=$ny steps=$steps p=$p wall_s=$wt MLUPS=$ml"
        done
        echo "#"
    done
done

echo "# done -- $(date)"
