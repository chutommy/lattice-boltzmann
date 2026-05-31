#!/bin/bash
# size sweep: MLUPS vs. grid size

#SBATCH --job-name=lbm-cuda-size-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=out/size_sweep_%j.out

set -euo pipefail

bx=64
by=16
repeats=3

# nx ny steps
sizes=(
    "64     32     8000"
    "96     48     8000"
    "128    64     8000"
    "160    80     8000"
    "192    96     8000"
    "256    128    8000"
    "384    192    8000"
    "512    256    8000"
    "768    384    8000"
    "1024   512    4000"
    "1536   768    4000"
    "2048   1024   4000"
    "3072   1536   2000"
    "4096   2048   2000"
    "6144   3072   1000"
    "8192   4096   1000"
)

echo "# CUDA GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "# problem-size sweep -- $(date)"
echo "# block=${bx}x${by}"

for entry in "${sizes[@]}"; do
    read -r nx ny steps <<< "$entry"
    for ((i = 0; i < repeats; i++)); do
        out=$(build/lbm nx="$nx" ny="$ny" steps="$steps" \
                        block_x="$bx" block_y="$by" \
                        every=0 probe_x=-1 2>&1) \
            || { echo "nx=$nx ny=$ny steps=$steps wall_s=FAIL MLUPS=FAIL"; continue; }

        wt=$(awk '/^Wall time/ {print $(NF-1)}' <<< "$out")
        ml=$(awk '/^MLUPS/     {print $NF}'     <<< "$out")
        echo "nx=$nx ny=$ny steps=$steps wall_s=$wt MLUPS=$ml"
    done
done

echo "# done -- $(date)"
