#!/bin/bash
#SBATCH --job-name=uniad_sub
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=%x-%j.log

set -e
S="${UNIAD_WORKSPACE:?Set UNIAD_WORKSPACE to the directory containing UniAD and envs}"
module load python3.9-anaconda/2021.11 cuda/11.8.0
eval "$(conda shell.bash hook)"
conda activate $S/envs/uniad2.0
mkdir -p $S/results
cd $S/UniAD

export MASTER_PORT=28597
./tools/uniad_dist_eval.sh ./projects/configs/stage2_e2e/base_e2e.py ./ckpts/uniad_base_e2e.pth 1 --out $S/results/e2e_results_v2.pkl
