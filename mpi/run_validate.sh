#!/bin/bash
# validation: Re = 100, expected St ~ 0.16

#SBATCH --job-name=lbm-mpi-validate
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --output=out/validate_%j.out

set -euo pipefail
mkdir -p out

PYTHON=${PYTHON:-python3}

# One rank per physical core, packed in order, memory bound to the local
# NUMA domain.
SRUN=(srun --mpi=pmix --cpu-bind=cores --distribution=block:block
           --hint=nomultithread --mem-bind=local)

nx=800
ny=400
steps=60000
u_in=0.05
diameter=$(( ny / 20 ))   # default cyl_r = ny / 40

"${SRUN[@]}" -n "$SLURM_NTASKS" --nodes=1 \
    build/lbm nx=$nx ny=$ny u_in=$u_in steps=$steps every=0 probe=out/probe.csv
"$PYTHON" ../viz/strouhal.py out/probe.csv --u-in $u_in --diameter $diameter
