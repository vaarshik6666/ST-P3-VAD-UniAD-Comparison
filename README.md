# End-to-End Autonomous Driving: ST-P3, VAD and UniAD

University of Michigan | ROB 535 / NAVARCH 565 | Fall 2026 | Team 24

Comparison of three pretrained models on 4,819 common nuScenes validation samples, without retraining.

## Common-set trajectory accuracy

Mean single-horizon L2 error (m).

| Model | 0.5 s | 1 s | 1.5 s | 2 s | 2.5 s | 3 s | Six-horizon mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| VAD-Tiny | 0.290 | 0.545 | 0.810 | 1.108 | 1.462 | 1.889 | 1.017 |
| UniAD | 0.263 | 0.387 | 0.561 | 0.808 | 1.132 | 1.531 | 0.780 |
| ST-P3 | 0.935 | 1.719 | 2.485 | 3.271 | 4.085 | 4.875 | 2.895 |

![L2 comparison](results/comparison/final/three_model_L2_vs_horizon.png)

## Latency (NVIDIA A40, batch size 1)

| Measurement | Mean (ms) | FPS |
|---|---:|---:|
| VAD-Tiny initial forward_test | 123.41 | 8.10 |
| UniAD model call | 748.59 | 1.34 |
| ST-P3 forward | 664.50 | 1.50 |
| ST-P3 forward + planning | 690.80 | 1.45 |

A separate VAD timing split reports 78.28 ms model-only latency. Timing boundaries differ; FPS is reciprocal mean latency.

## Reported collision metrics

| Model | 1 s (%) | 2 s (%) | 3 s (%) |
|---|---:|---:|---:|
| ST-P3 | 0.2500 | 0.6000 | 1.2400 |
| VAD-Tiny | 0.1038 | 0.1556 | 0.3735 |
| UniAD | 0.0208 | 0.0415 | 0.4358 |

Native collision definitions are not harmonized. Open-loop results do not establish closed-loop safety. ST-P3 native versus common-set L2 discrepancies require further verification.

## Repository structure

- [ST-P3 setup and evaluation](models/stp3/)
- [ST-P3 results](results/stp3/)
- VAD: [configuration and scripts](models/vad/) · [results](results/vad/)
- UniAD: [scripts](models/uniad/) · [results](results/uniad/)
- [Evaluation scripts](evaluation/) · [comparison results and figures](results/comparison/)
- [Full results and methodology](results/comparison/final/TEAM24_FINAL_RESULTS_CHECK.txt)

Dataset archives, checkpoints and environments are excluded. Obtain them from [nuScenes](https://www.nuscenes.org/) and the upstream [ST-P3](https://github.com/OpenDriveLab/ST-P3), [VAD](https://github.com/hustvl/VAD) and [UniAD](https://github.com/OpenDriveLab/UniAD) projects under their applicable terms. Follow the model-specific instructions; fresh-environment reproduction has not been independently verified.

## ST-P3 result (full nuScenes val, official checkpoint, no retraining)

| | 1 s | 2 s | 3 s | Avg |
|---|---|---|---|---|
| L2 (m), this run | 1.32 | 2.09 | 2.88 | 2.10 |
| L2 (m), VAD paper | 1.33 | 2.11 | 2.90 | 2.11 |
| Collision (%), this run | 0.25 | 0.60 | 1.24 | 0.70 |
| Collision (%), VAD paper | 0.23 | 0.62 | 1.27 | 0.71 |

Collision is ST-P3's box collision metric (plan_obj_box_col). Raw output: results/stp3/stp3_full_val_metrics.txt.

Run details: ST-P3 commit 69aabefd2610951d9e34238142776ed2228673be, NVIDIA A40, 4,819 samples (the 6,019 val keyframes minus the 2 past and 6 future frames ST-P3 needs per scene), 1 h 6 min, run on Nov 20, 2026. These are ST-P3's own metrics, not the shared evaluation script.

## Reproduce on Great Lakes

Run the sbatch commands from inside models/stp3/ (the job scripts look for common.sh in the folder you submit from).

1. Edit common.sh (paths and Slurm account), then run: sbatch build_env.sbatch. It clones ST-P3, builds the environment and downloads the checkpoint.
2. Put nuScenes in data/nuscenes: v1.0-trainval metadata, CAN bus, and the map expansion (link the JSON files from maps/expansion into maps/). Then run: sbatch fetch_val_data.sbatch. It extracts the camera keyframes of the val scenes (about 36,000 files) from the 10 trainval archives and needs urls.txt with 11 links (metadata first, then parts 1 to 10).
3. SMOKE=1 sbatch eval_stp3.sbatch tests on nuScenes mini. sbatch eval_stp3.sbatch runs the full val split.

## Notes

- ST-P3 needs the CAN bus data, and Shapely below 2.0 (the pinned nuScenes devkit 1.1.0 breaks on Shapely 2).
- nuScenes download hosts: the S3 host was slow for us (0.2 MB/s) and CloudFront ran at about 25 MB/s. Base URL: https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/ with v1.0-trainval_meta.tgz and v1.0-trainval01_blobs.tgz to v1.0-trainval10_blobs.tgz.
- The scripts contain the course Slurm account name and scratch path.

## ST-P3 trajectories and latency
- results/stp3/stp3_trainval_raw.npz: ST-P3 predicted and ground-truth trajectories (tokens, pred, stp3_gt) for the 4,819 samples, from a second full run (L2 1.33 / 2.10 / 2.90 m, box collision 0.27 / 0.64 / 1.26 %).
- results/stp3/stp3_latency_trainval.json and models/stp3/benchmark_stp3.py: model-only latency on an A40, batch size 1.

## Results archive

Model outputs are under results/stp3/, results/vad/, results/uniad/ and results/comparison/. Original shared-folder provenance is preserved in evaluation/shared_folder_provenance.txt. Historical scripts and logs may reference original Great Lakes paths; adapt these before rerunning. The large UniAD raw pickle is excluded.

## Offline evaluation

From the repository root, install NumPy, pandas and Matplotlib in a separate Python environment. Run the following scripts in order:

```bash
python evaluation/team24_analysis.py
python evaluation/team24_qualitative_analysis.py
python evaluation/select_scenario_cases.py
python evaluation/plot_scenario_comparisons.py
python evaluation/final_failure_analysis.py
python evaluation/create_latency_comparison.py
```

New outputs default to generated_results/ so the original results remain unchanged. Set COMPARISON_RESULTS_DIR to override the input results directory and COMPARISON_OUTPUT_DIR to override the generated output directory. The pickle inspection utility additionally accepts UNIAD_PICKLE. The historical packaging script and model-specific cluster scripts still require their original paths or manual adaptation. All six offline scripts were successfully executed after the path changes.

## Environment and cluster configuration

Offline analysis: use Python 3.10 or 3.11 in a separate environment and install `python -m pip install -r evaluation/requirements.txt`. These dependency ranges are not a captured environment lock. The offline run was also successful on an Apple Silicon Mac with Python 3.14, NumPy 1.26.4 (locally built), pandas 2.3.3 and Matplotlib 3.11.2; Python 3.11 is recommended for CI.

ST-P3 setup pins the recorded upstream commit. Existing Conda environments are reused rather than deleted. Override COURSE, PROJ, DATA, CKPT and ENV before submitting jobs. For Slurm, override the historical account and partition using `sbatch --account=YOUR_ACCOUNT --partition=YOUR_PARTITION SCRIPT`; the original course defaults remain in the job headers.

VAD: follow the upstream installation instructions for the historical Torch 1.9.1+cu111 environment, including compatible MMDetection3D. Set VAD_WORKSPACE to the parent of VAD, mmdetection3d and envs/vad. Submit vad_run.sh from models/vad/ or set VAD_SCRIPT_DIR to its absolute directory. Obtain the official VAD_tiny.pth and temporal validation metadata separately. See models/vad/README.txt for configuration details.

UniAD: use the upstream v2.0 release instructions and R101 base checkpoint. Set UNIAD_WORKSPACE to the parent of UniAD and envs/uniad2.0. The archived inference and patch files must be integrated into the upstream checkout as appropriate; see models/uniad/README.txt. UniAD uses upstream v2.0, commit 609ee08, with use_col_optim = True and use_can_bus=True (see models/uniad/README.txt). Exact VAD and UniAD dependency locks and the VAD upstream commit are not recorded here, so full reproduction is not yet verified.

## Offline reproducibility verification

On December 10, 2026, the team ran all six offline evaluation scripts on macOS at commit `f8bdadf`. Python and shell syntax checks and library imports passed. All 4,819 common sample tokens were aligned in the trajectory analysis. The following regenerated CSVs matched the archived final files byte-for-byte:

- `three_model_L2_summary.csv`
- `failure_analysis_model_summary.csv`
- `latency_comparison.csv`
- `box_collision_comparison.csv`

These checks reproduce analysis of saved predictions and recorded measurements, not fresh GPU inference. The CI workflow repeats the offline checks on Linux with Python 3.11.

### Metric interpretation

The headline L2 table uses `team24_qualitative_analysis.py`, which aligns all three models by token and computes Euclidean errors against VAD's ground-truth trajectories at six horizons. The mean absolute coordinate difference between VAD and UniAD ground truth is 0.00579172 m. In contrast, `team24_analysis.py` reads UniAD's native L2 values from `planning_common4819.json` (subset_first2_dropped). For example, the native value at 3 s is approximately 1.5310 m versus 1.5313 m using the common reference. UniAD's "stopped or crawling" share in the paper's failure analysis (ground-truth travel under 3 m at 3 s: 18.0% of frames, 5.4% of its worst-5% frames) comes from models/uniad/worst3s.py and results/uniad/uniad_3s_cases.csv. The two sources are intentionally retained; the exact contribution of each native evaluator convention to the difference has not been isolated. The six-horizon mean is distinct from the mean of the 1, 2 and 3 s values and from cumulative running-mean L2.

Collision values are carried over from model-specific evaluators (ST-P3 reported values, VAD saved collision arrays, UniAD native JSON). Reproducing the CSV does not independently recompute collisions or establish identical geometry, masks or aggregation. Do not infer a definitive safety ranking.

Latency is historical, not measured by offline scripts. All runs used an A40 and batch size 1, but timed sample counts differ (VAD 1000, UniAD 400, ST-P3 300). The initial VAD forward_test result (123.41 ms) and separate timing split (125.20 ms total, 46.92 ms metric computation, 78.28 ms model-only) are distinct measurements; the original timing scope is not fully reconciled. UniAD times its model call after input distribution, and ST-P3 reports forward and forward-plus-planning separately. FPS is reciprocal mean latency, not end-to-end throughput. See [timing notes](results/comparison/final/LATENCY_METHODS_AND_RESULTS.txt) and [VAD benchmark details](models/vad/README.txt).

## Research references and upstream attribution

- Hu et al., **ST-P3: End-to-end Vision-based Autonomous Driving via Spatial-Temporal Feature Learning**, ECCV 2022. [Official code and citation](https://github.com/OpenDriveLab/ST-P3).
- Jiang et al., **VAD: Vectorized Scene Representation for Efficient Autonomous Driving**, ICCV 2023. [Official code](https://github.com/hustvl/VAD) · [Paper](https://arxiv.org/abs/2303.12077).
- Hu et al., **Planning-oriented Autonomous Driving**, CVPR 2023. [Official code and citation](https://github.com/OpenDriveLab/UniAD/tree/v2.0).
- Caesar et al., **nuScenes: A Multimodal Dataset for Autonomous Driving**, CVPR 2020. [Dataset](https://www.nuscenes.org/).

### Licensing

The upstream ST-P3, VAD and UniAD repositories identify their code as Apache-2.0 licensed, subject to component-specific notices and exceptions. See their original license terms: [ST-P3](https://github.com/OpenDriveLab/ST-P3/blob/main/LICENSE), [VAD](https://github.com/hustvl/VAD/blob/main/LICENSE), [UniAD v2.0](https://github.com/OpenDriveLab/UniAD/blob/v2.0/LICENSE). Model configurations, evaluation adaptations and patches in this repository may incorporate upstream code; upstream copyright and license obligations continue to apply. This attribution is not a file-by-file license audit. Dataset-derived outputs, checkpoints and data are subject to their respective terms; consult the nuScenes dataset agreement before redistribution. No blanket license is granted for Team 24 original contributions pending agreement among rights holders.
