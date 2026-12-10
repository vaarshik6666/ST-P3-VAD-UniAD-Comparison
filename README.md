# ST-P3 / VAD / UniAD comparison

NAVARCH 565 / ROB 535, Team 24. Controlled comparison of VAD, UniAD and ST-P3 on the nuScenes validation split.

Each model gets its own folder with its setup scripts and results. `stp3/` is done; the other folders will be added by their owners.

## ST-P3 result (full nuScenes val, official checkpoint, no retraining)

| | 1 s | 2 s | 3 s | Avg |
|---|---|---|---|---|
| L2 (m), this run | 1.32 | 2.09 | 2.88 | 2.10 |
| L2 (m), VAD paper | 1.33 | 2.11 | 2.90 | 2.11 |
| Collision (%), this run | 0.25 | 0.60 | 1.24 | 0.70 |
| Collision (%), VAD paper | 0.23 | 0.62 | 1.27 | 0.71 |

Collision is ST-P3's box collision metric (plan_obj_box_col). Raw output: results/stp3_full_val_metrics.txt.

Run details: ST-P3 commit 69aabefd2610951d9e34238142776ed2228673be, NVIDIA A40, 4,819 samples (the 6,019 val keyframes minus the 2 past and 6 future frames ST-P3 needs per scene), 1 h 6 min, run on Nov 20, 2026. These are ST-P3's own metrics, not the shared evaluation script.

## Reproduce on Great Lakes

Run the sbatch commands from inside stp3/ (the job scripts look for common.sh in the folder you submit from).

1. Edit common.sh (paths and Slurm account), then run: sbatch build_env.sbatch. It clones ST-P3, builds the environment and downloads the checkpoint.
2. Put nuScenes in data/nuscenes: v1.0-trainval metadata, CAN bus, and the map expansion (link the JSON files from maps/expansion into maps/). Then run: sbatch fetch_val_data.sbatch. It extracts the camera keyframes of the val scenes (about 36,000 files) from the 10 trainval archives and needs urls.txt with 11 links (metadata first, then parts 1 to 10).
3. SMOKE=1 sbatch eval_stp3.sbatch tests on nuScenes mini. sbatch eval_stp3.sbatch runs the full val split.

## Notes

- ST-P3 needs the CAN bus data, and Shapely below 2.0 (the pinned nuScenes devkit 1.1.0 breaks on Shapely 2).
- nuScenes download hosts: the S3 host was slow for us (0.2 MB/s) and CloudFront ran at about 25 MB/s. Base URL: https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/ with v1.0-trainval_meta.tgz and v1.0-trainval01_blobs.tgz to v1.0-trainval10_blobs.tgz.
- The scripts contain the course Slurm account name and scratch path.

## Update: trajectories, latency, summary
- results/stp3_trainval_raw.npz: ST-P3 predicted and ground-truth trajectories (tokens, pred, stp3_gt) for the 4,819 samples, from a second full run (L2 1.33 / 2.10 / 2.90 m, box collision 0.27 / 0.64 / 1.26 %).
- results/stp3_latency_trainval.json and stp3/benchmark_stp3.py: model-only latency on an A40, batch size 1.
- results/ST-P3_work_summary.pdf: summary of the ST-P3 work.

## Team results
- team24_shared/ is a copy of the team's shared results folder: stp3_results/, vad_results/, uniad_results/ and analysis_neeraja/. The large UniAD file e2e_results.pkl (over 20 MB) is not included and stays on the cluster.
- results/ST-P3_work_summary.pdf summarises the ST-P3 work.
