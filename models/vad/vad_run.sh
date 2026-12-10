#!/bin/bash
#SBATCH --job-name=vad_tiny_eval
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=vad_run_%j.log

set -e
BASE="${VAD_WORKSPACE:?Set VAD_WORKSPACE to the directory containing VAD, mmdetection3d and envs}"
module load python3.9-anaconda/2021.11
module load cuda/11.3.0
source activate $BASE/envs/vad
which python
export PATH=$BASE/envs/vad/bin:$PATH
which python
cd $BASE/VAD
export PYTHONPATH=$BASE/mmdetection3d:$BASE/VAD:$PYTHONPATH
date
nvidia-smi --query-gpu=name --format=csv
python -c "import mmdet3d, projects.mmdet3d_plugin; print('env ok')" || exit 1
ls -la ckpts/VAD_tiny.pth data/nuscenes/vad_nuscenes_infos_temporal_val.pkl || exit 1
python - << 'PY'
import re
src = 'projects/configs/VAD/VAD_tiny_stage_2.py'
s = open(src).read()
new = "img_norm_cfg = dict(\n    mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)"
s2, n = re.subn(r"img_norm_cfg\s*=\s*dict\([^)]*\)", new, s, count=1)
print("img_norm_cfg replaced:", n)
open('projects/configs/VAD/VAD_tiny_stage_2_bgr.py', 'w').write(s2)
PY
grep -n -A2 "img_norm_cfg = " projects/configs/VAD/VAD_tiny_stage_2_bgr.py
grep -n "ego_his_encoder\|ego_lcf_feat_idx" projects/configs/VAD/VAD_tiny_stage_2_bgr.py
python "${VAD_SCRIPT_DIR:-$SLURM_SUBMIT_DIR}/patch_pts.py"
python "${VAD_SCRIPT_DIR:-$SLURM_SUBMIT_DIR}/patch_keys.py"
grep -n "points" projects/configs/VAD/VAD_tiny_stage_2_bgr.py || echo no_points_left
mkdir -p $BASE/vad_out
CUDA_VISIBLE_DEVICES=0 python tools/test.py projects/configs/VAD/VAD_tiny_stage_2_bgr.py ckpts/VAD_tiny.pth --launcher none --eval bbox --tmpdir tmp --out $BASE/vad_out/vad_tiny_results.pkl
date
echo RUN_DONE
