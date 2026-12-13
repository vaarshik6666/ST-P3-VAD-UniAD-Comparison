UniAD 2.0 (official v2.0 release, R101 base) results, Team 24, nuScenes v1.0 val, 1x A40, no retraining.

UPSTREAM AND CONFIGURATION
Official UniAD v2.0 (https://github.com/OpenDriveLab/UniAD/tree/v2.0), commit 609ee08 ("Update README for UniAD 2.0 Release"), R101 base checkpoint uniad_base_e2e.pth (SHA-256 in inference/uniad_base_e2e.pth.sha256).
Config used (inference/base_e2e.py): use_col_optim = True (test-time collision optimisation of the planned trajectory), use_can_bus=True (CAN-bus ego motion enters through the BEV encoder; the planner has no explicit ego-status input). The config has no fp16 setting, so inference and latency timing are FP32.

METRIC DEFINITIONS
Native UniAD values are single-time (definition A). The paper's Table I and Fig. 3 also use the running mean from 0.5 s (definition B, the ST-P3/VAD convention). evaluation/uniad_definition_b_metrics.py computes both from planning_common4819.json and uniad_traj_4819.csv and writes results/uniad/uniad_definition_b_metrics.csv:
  L2 (m), definition B: 0.3241 / 0.5040 / 0.7798 at 1 / 2 / 3 s
  Box collision (%), definition B: 0.0208 / 0.0208 / 0.1210; single-time: 0.0208 / 0.0415 / 0.4358
Collision is box collision, and steps where the ground-truth footprint itself collides are ignored.
Small L2 differences (under 0.001 m) between planning_common4819.json (e.g. 1.5310 m at 3 s) and the headline table (1.5313 m) come from recomputing with VAD's ground truth; see the main README, "Metric interpretation".

STOPPED / SLOW FRAMES (paper Section IV-F)
worst3s.py reads e2e_results.pkl and writes results/uniad/uniad_3s_cases.csv. "Stopped or crawling" means ground-truth travel at 3 s under 3 m. This covers 18.0% of the 4,819 frames and 5.4% (13 of 241) of UniAD's worst-5% frames by 3 s error.

FOLDERS
inference/: config (base_e2e.py), test entry script, latency benchmark (bench_latency.py + bench_lib.py) and Slurm launch scripts, to be copied into an upstream UniAD v2.0 checkout.
patches/: modifications to upstream code: test_common4819.py (common 4,819-frame filter in the eval loop), nuscenes_tracking_mot.py (devkit fix for motmetrics 1.1.3) and the common-subset Slurm script eval_e2e_sub.sh.

FILES
e2e_results.pkl (not included in the repo, too large): per-sample predictions (load on a GPU node; contains CUDA tensors).planning_uniad_def.txt / planning_stp3_def.txt: planning tables, N=6019 (UniAD built-in averaging).
planning_common4819.json: common frame set N=4819 (first 2 and last 6 frames per scene dropped). The key subset_first2_dropped is the 4819-frame metric; arrays are per-step (0.5s..3.0s) at-t values: L2 in m, obj_col and obj_box_col as fractions (x100 for percent). ST-P3 definition = running mean of these per-step values.
patches/: test_common4819.py (frame filter inside the eval loop, exits after planning), nuscenes_tracking_mot.py (devkit fix for motmetrics 1.1.3), eval scripts.
Note: planning_traj in the pkl has the x sign flipped for both prediction and ground truth (in-place flip inside the metric); distances and L2 are unaffected.

uniad_traj_4819.csv: per-frame planned (pred_*) and human (gt_*) trajectories for the common 4819 frames, with sample tokens. Metres, current-frame nuScenes lidar coordinates (x right, y forward; origin = lidar position at the current frame), steps 0.5 s .. 3.0 s. Converted from the raw pickle, whose x sign is flipped (verified against ego poses from the dataset, mean abs diff 0.006 m). export_traj.py produces it from e2e_results.pkl.

uniad_latency.csv/.json: model-only latency, UniAD 2.0 R101 base e2e, 1x A40, batch 1, fp32, 20 warm-up + 400 timed consecutive frames (first ~10 val scenes), CUDA-synchronised, dataloader 0 workers, data loading, host-to-GPU copy and metric evaluation excluded. mean 748.6 ms, median 710.9 ms, p95 944.5 ms, 1.34 FPS (mean). Procedure: inference/bench_lib.py + bench_latency.py (patched copy of tools/test.py).

uniad_vehicle_counts_4819.csv: per-frame counts for the common 4819 frames, with tokens. gt_* = valid GT boxes (valid_flag) inside the BEV range [-51.2, 51.2] m; pred_* = UniAD tracked boxes with score >= 0.3. vehicles = car, truck, construction_vehicle, bus, trailer; *_incl_2w also adds motorcycle and bicycle; per-class columns for all 10 classes.
uniad_detections_4819.csv.gz: per-box rows (score >= 0.1) for the same frames. src=track: tracked boxes with track_id; src=det: raw detector queries (300 per frame before the score cut). Columns: token, src, box_idx, label, class, score, x, y, z_bottom, dx, dy, dz, yaw, vx, vy, track_id. Coordinates in the current frame lidar system; box size order and bottom-centre z follow the mmdet3d LiDAR box format (raw values, no reordering); scores are raw model scores, not calibrated. export_dets.py produces both from e2e_results.pkl.
uniad_3s_cases.csv: per-frame 3 s planned and ground-truth travel distance and 3 s error for the common 4,819 frames; produced by worst3s.py (see "Stopped / slow frames" above).
uniad_definition_b_metrics.csv: UniAD L2 and box collision under definitions A and B at 1, 2 and 3 s; produced by evaluation/uniad_definition_b_metrics.py.