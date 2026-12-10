#!/bin/bash
#SBATCH --job-name=stp3_dump
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
source "$SLURM_SUBMIT_DIR/common.sh"
module load python3.10-anaconda/2023.03
source activate "$ENV"
export PATH="$ENV/bin:$PATH"
export PYTHONUNBUFFERED=1
which python; python --version
cd "$PROJ/ST-P3"
python "$SLURM_SUBMIT_DIR/patch_stp3_eval.py" "$PROJ/ST-P3"
VERSION=${VERSION:-trainval}
mkdir -p "$PROJ/dumps"
python evaluate_dump.py --checkpoint "$CKPT" --dataroot "$DATA" --version "$VERSION" --dump "$PROJ/dumps/stp3_${VERSION}_raw.npz"
nvidia-smi --query-gpu=name --format=csv
