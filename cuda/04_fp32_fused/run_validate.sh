#!/bin/bash
# validation: Re = 100, expected St ~ 0.16

#SBATCH --job-name=lbm-cuda-validate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:02:00
#SBATCH --output=out/validate_%j.out

set -euo pipefail
mkdir -p out

PYTHON=${PYTHON:-python3}

nx=800
ny=400
steps=60000
u_in=0.05
diameter=$(( ny / 20 ))   # default cyl_r = ny / 40

build/lbm nx=$nx ny=$ny u_in=$u_in steps=$steps every=0 probe=out/probe.csv
"$PYTHON" ../../viz/strouhal.py out/probe.csv --u-in $u_in --diameter $diameter
