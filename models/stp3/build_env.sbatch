#!/bin/bash
#SBATCH --job-name=stp3_build
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
bash 00_clone_stp3.sh
bash 01_env_stp3.sh
bash 02_get_stp3_ckpt.sh
