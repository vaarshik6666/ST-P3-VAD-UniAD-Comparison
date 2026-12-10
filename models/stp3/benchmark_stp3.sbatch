#!/bin/bash
#SBATCH --job-name=stp3_bench
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=%x_%j.out
source "$SLURM_SUBMIT_DIR/common.sh"
module load python3.10-anaconda/2023.03
source activate "$ENV"
export PATH="$ENV/bin:$PATH"
export PYTHONUNBUFFERED=1
which python; python --version
cd "$PROJ/ST-P3"
VERSION=${VERSION:-trainval}
mkdir -p "$PROJ/dumps"
python "$SLURM_SUBMIT_DIR/benchmark_stp3.py" --checkpoint "$CKPT" --dataroot "$DATA" --version "$VERSION" --n-samples ${N_SAMPLES:-60} --warmup 20 --iters ${ITERS:-300} --out "$PROJ/dumps/stp3_latency_${VERSION}.json"
nvidia-smi --query-gpu=name --format=csv
