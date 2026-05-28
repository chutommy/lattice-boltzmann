#!/bin/bash
# block sweep: MLUPS vs. block shape

#SBATCH --job-name=lbm-cuda-block-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=out/block_sweep_%j.out

set -euo pipefail

nx=8000
ny=4000
steps=600
repeats=3

bx_values=(    4 8 16 32 64 128 256 512)
by_values=(1 2 4 8 16 32 64 128 256    )

echo "# CUDA GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "# block size sweep -- $(date)"
echo "# grid=${nx}x${ny} steps=$steps"

for bx in "${bx_values[@]}"; do
    for by in "${by_values[@]}"; do
        for ((i = 0; i < repeats; i++)); do
            threads=$(( bx * by ))

            if (( threads > 1024 )); then
                echo "block_x=$bx block_y=$by threads=$threads wall_s=SKIP MLUPS=SKIP"
                continue
            fi

            out=$(build/lbm nx="$nx" ny="$ny" steps="$steps" \
                            block_x="$bx" block_y="$by" \
                            every=0 probe_x=-1 2>&1) \
                || { echo "block_x=$bx block_y=$by threads=$threads wall_s=FAIL MLUPS=FAIL"; continue; }

            wt=$(awk '/^Wall time/ {print $(NF-1)}' <<< "$out")
            ml=$(awk '/^MLUPS/     {print $NF}'     <<< "$out")
            echo "block_x=$bx block_y=$by threads=$threads wall_s=$wt MLUPS=$ml"
        done
    done
    echo "#"
done

echo "# done -- $(date)"
