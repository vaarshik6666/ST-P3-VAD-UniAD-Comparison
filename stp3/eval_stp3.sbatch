#!/bin/bash
#SBATCH --job-name=stp3_eval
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
if [ "$SMOKE" = "1" ]; then
  sed "s/    cfg.LIFT.GT_DEPTH = False/    cfg.LIFT.GT_DEPTH = False\n    cfg.DATASET.VERSION = 'mini'/" evaluate.py > evaluate_mini.py
  python evaluate_mini.py --checkpoint "$CKPT" --dataroot "$DATA"
else
  bash scripts/eval_plan.sh "$CKPT" "$DATA"
fi
nvidia-smi --query-gpu=name --format=csv
