#!/bin/sh
#BSUB -q "gpua100 gpul40s gpua40 gpua10 gpuv100"
#BSUB -J sweep
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 2:00
#BSUB -R "rusage[mem=8GB]"
#BSUB -o hpc/logs/sweep.out
#BSUB -e hpc/logs/sweep.err

source hpc/env.sh

uv run python sweep_transformer.py --epochs 20 --wandb
