#!/bin/bash
# weak scaling: fixed tile per rank, 1 to 72 ranks on 1 node (2 sockets x 36 cores)

#SBATCH --job-name=lbm-mpi-weak-1node
#SBATCH --nodes=1
#SBATCH --ntasks=72
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=out/weak_scaling_1node_%j.out

set -euo pipefail

# One rank per physical core, packed in order, memory bound to the local
# NUMA domain.
SRUN=(srun --mpi=pmix --cpu-bind=cores --distribution=block:block
           --hint=nomultithread --mem-bind=local)

procs="1 2 4 8 16 32 64 72"
repeats=5

# Process grid dx x dy chosen by MPI_Dims_create(p, 2, dims): the most
# square factorisation, with dx >= dy.
factor_2d() {
    local p=$1 i best_y=1
    for (( i = 1; i * i <= p; i++ )); do
        (( p % i == 0 )) && best_y=$i
    done
    echo $(( p / best_y )) "$best_y"
}

# local_nx local_ny steps
tiles=(
    "200     100     8000"
    "400     200     4000"
    "800     400     1000"
    "1000    500      500"
    "2000    1000     200"
    "4000    2000     100"
)

echo "# weak scaling (1 node) -- $(date)"

for ((i = 0; i < repeats; i++)); do
    for entry in "${tiles[@]}"; do
        read -r local_nx local_ny steps <<< "$entry"

        for p in $procs; do
            read -r dx dy <<< "$(factor_2d "$p")"
            global_nx=$(( dx * local_nx ))
            global_ny=$(( dy * local_ny ))

            out=$("${SRUN[@]}" -n "$p" --nodes=1 \
                      build/lbm nx="$global_nx" ny="$global_ny" steps="$steps" every=0 probe_x=-1 2>&1) \
                || { echo "local_nx=$local_nx local_ny=$local_ny steps=$steps p=$p FAILED"; continue; }

            wt=$(awk '/^Wall time/ {print $(NF-1)}' <<< "$out")
            ml=$(awk '/^MLUPS/     {print $NF}'     <<< "$out")
            ml_rank=$(awk -v ml="$ml" -v p="$p" 'BEGIN {printf "%.3f", ml / p}')
            echo "local_nx=$local_nx local_ny=$local_ny steps=$steps p=$p dx=$dx dy=$dy global_nx=$global_nx global_ny=$global_ny wall_s=$wt MLUPS_total=$ml MLUPS_rank=$ml_rank"
        done
        echo "#"
    done
done

echo "# done -- $(date)"
