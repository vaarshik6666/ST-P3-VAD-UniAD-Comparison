VAD-Tiny results, Team 24, nuScenes v1.0 val, official VAD_tiny.pth (no retraining), 1x NVIDIA A40, batch size 1.
Config: VAD_tiny_stage_2 with img_norm_cfg set to the original BGR/std-1 values (per the VAD docs); LiDAR loading steps removed (camera-only model; the shared nuScenes has no LiDAR). Ego status OFF (ego_his_encoder=None, ego_lcf_feat_idx=None).
vad_tiny_traj.npz: tokens, pred, gt (4819 common frames, 6 steps x (x,y) in m, cumulative positions), box_col3 and pt_col3 (per-frame collision from VAD's own evaluator at 1/2/3 s, fractions).
VAD built-in result on its own 5119 frames (averaged definition): L2 0.463/0.763/1.122 m; box collision 0.21/0.35/0.58 %. Matches the VAD paper.
score_all.py prints the three-model table (both L2 definitions) on the common 4819 frames.
VAD-Tiny model-only latency (patched method: forward_test)
GPU: NVIDIA A40 | torch 1.9.1+cu111 | CUDA 11.1 | batch size 1
config fp16 setting: None (None means plain fp32)
warm-up samples skipped: 50 | timed samples: 1000
timing: torch.cuda.synchronize() before and after the model forward; excludes data loading, host-to-GPU copy and evaluation
mean 123.41 ms | median 121.46 ms | p95 144.65 ms | std 17.84 ms | min 97.88 ms | max 553.52 ms
FPS (1000/mean) 8.10 | FPS (1000/median) 8.23
VAD-Tiny latency split (forward_test patched)
GPU: NVIDIA A40 | torch 1.9.1+cu111 | CUDA 11.1 | batch size 1 | fp32
warm-up skipped: 50 | timed samples: 1000 | cuda-synchronized timers
forward_test total:            mean 125.20 ms | median 124.31 ms | p95 145.89 ms | std 11.57 | min 97.79 | max 167.76
planning-metric computation:   mean 46.92 ms | median 45.97 ms | p95 65.94 ms | std 10.81 | min 18.54 | max 90.45 (called in 1000 of 1000 samples)
model-only = total - metric:   mean 78.28 ms | median 77.68 ms | p95 82.66 ms | std 2.53 | min 74.76 | max 101.18
FPS model-only (1000/mean) 12.77 | (1000/median) 12.87
