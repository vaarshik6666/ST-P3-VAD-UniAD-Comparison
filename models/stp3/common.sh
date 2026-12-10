export COURSE=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class
export PROJ=$COURSE/$USER/VAD_project
export DATA=$PROJ/data/nuscenes
export CKPT=$PROJ/ckpts/stp3_nuscenes.ckpt
export ENV=$PROJ/envs/stp3
export SLURM_ACCOUNT=rob535_navarch565_f26_class
mkdir -p "$PROJ" "$DATA" "$PROJ/ckpts" "$PROJ/envs" "$PROJ/logs"
