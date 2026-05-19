#!/bin/bash
# profile: MLUPS, perf stat counters, perf call graph

#SBATCH --job-name=lbm-serial-profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=out/profile_%j.out

set -euo pipefail
mkdir -p out

id=${SLURM_JOB_ID:-local}

nx=2000
ny=2000
steps=5000
# probe=/dev/null: the reference solver cannot disable the probe
args=(nx=$nx ny=$ny steps=$steps every=0 probe=/dev/null)

echo "=== MLUPS ==="
build/lbm "${args[@]}"

# LLC misses as a proxy for DRAM traffic (uncore counters need
# perf_event_paranoid=-1)
echo "=== PERF STAT -> out/profile_$id.perf_stat.txt ==="
perf stat -e cycles,instructions,LLC-load-misses,LLC-store-misses,L1-dcache-loads,L1-dcache-load-misses \
          -o "out/profile_$id.perf_stat.txt" \
          build/lbm-perf "${args[@]}"

echo "=== PERF RECORD -> out/profile_$id.perf_report.txt ==="
perf record -g -o out/perf.data build/lbm-perf "${args[@]}"
perf report -i out/perf.data --inline -g --stdio > "out/profile_$id.perf_report.txt"
