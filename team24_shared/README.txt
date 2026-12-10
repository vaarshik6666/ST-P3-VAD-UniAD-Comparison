Team 24 (NAVARCH 565) shared data. Owner: vaarshik.

nuscenes/   nuScenes v1.0 for evaluation only:
  - v1.0-trainval metadata, v1.0-mini (full), CAN bus, map expansion (maps/expansion/*.json also linked into maps/)
  - samples/: the six camera images of every keyframe of the 150 val scenes (36,114 files)
  - NO sweeps, LiDAR or radar for the val scenes, and no train scenes, so it cannot be used for training
stp3_results/   ST-P3 full-val output and trajectory dump (stp3_trainval_raw.npz: tokens, pred, stp3_gt)
