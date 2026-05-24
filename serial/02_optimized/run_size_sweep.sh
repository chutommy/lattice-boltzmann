#!/bin/bash
# size sweep: MLUPS vs. grid size

#SBATCH --job-name=lbm-serial-size-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --output=out/size_sweep_%j.out

set -euo pipefail

steps=60000

# nx ny
sizes=(
    "100    50"
    "200    100"
    "400    200"
    "800    400"
    "1600   800"
    "2000   1000"
)

echo "# serial problem-size sweep -- $(date)"

for entry in "${sizes[@]}"; do
    read -r nx ny <<< "$entry"

    # probe=/dev/null: the reference solver cannot disable the probe
    out=$(build/lbm nx="$nx" ny="$ny" steps="$steps" every=0 probe=/dev/null 2>&1) \
        || { echo "nx=$nx ny=$ny steps=$steps wall_s=FAIL MLUPS=FAIL"; continue; }

    wt=$(awk '/^Wall time/ {print $(NF-1)}' <<< "$out")
    ml=$(awk '/^MLUPS/     {print $NF}'     <<< "$out")
    echo "nx=$nx ny=$ny steps=$steps wall_s=$wt MLUPS=$ml"
done

echo "# done -- $(date)"
