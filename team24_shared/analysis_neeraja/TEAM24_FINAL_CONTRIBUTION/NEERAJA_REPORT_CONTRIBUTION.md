# Team 24: Comparative Analysis Contribution

## Evaluation scope

The analysis compares VAD-Tiny, UniAD and ST-P3 on the common nuScenes validation subset of 4,819 samples. Trajectory predictions are evaluated at six future horizons: 0.5, 1.0, 1.5, 2.0, 2.5 and 3.0 seconds.

## 1. Trajectory prediction accuracy

| model    |   L2_0.5s_m |   L2_1.0s_m |   L2_1.5s_m |   L2_2.0s_m |   L2_2.5s_m |   L2_3.0s_m |   six_horizon_mean_L2_m |
|:---------|------------:|------------:|------------:|------------:|------------:|------------:|------------------------:|
| VAD-Tiny |    0.290456 |    0.544654 |    0.810199 |    1.10843  |     1.46169 |     1.88866 |                1.01735  |
| UniAD    |    0.262878 |    0.38668  |    0.560725 |    0.807954 |     1.13205 |     1.53127 |                0.780259 |
| ST-P3    |    0.934516 |    1.71871  |    2.48497  |    3.27123  |     4.08515 |     4.87542 |                2.895    |

On the common subset, UniAD has the lowest six-horizon mean L2 error (0.780 m), followed by VAD-Tiny (1.017 m) and ST-P3 (2.895 m). These are results on the project's common evaluation subset and should not be presented as exact reproductions of published benchmark protocols.

## 2. Latency and FPS

| model    | measurement                |   mean_ms |   median_ms |   p95_ms |   fps_mean |   timed_samples |   warmup_samples | gpu        | precision                            | scope                                                                              |
|:---------|:---------------------------|----------:|------------:|---------:|-----------:|----------------:|-----------------:|:-----------|:-------------------------------------|:-----------------------------------------------------------------------------------|
| VAD-Tiny | Model forward              |   123.41  |     121.46  |  144.65  |    8.10307 |            1000 |               50 | NVIDIA A40 | FP32                                 | forward_test; excludes data loading and host-to-GPU copy                           |
| UniAD    | Model call                 |   748.585 |     710.918 |  944.452 |    1.33585 |             400 |               20 | NVIDIA A40 | As reported in benchmark environment | mod(return_loss=False, rescale=True, **kw); excludes dataloader and scatter_kwargs |
| ST-P3    | Forward pass               |   664.5   |     665     |  667.1   |    1.50489 |             300 |               20 | NVIDIA A40 | FP32                                 | forward pass on preloaded GPU samples; excludes data loading and GPU transfer      |
| ST-P3    | Total (forward + planning) |   690.8   |     688.8   |  696.6   |    1.4476  |             300 |               20 | NVIDIA A40 | FP32                                 | forward pass plus planning; excludes data loading and GPU transfer                 |
| ST-P3    | Planning only              |    26.3   |      23.8   |   34.4   |   38.0228  |             300 |               20 | NVIDIA A40 | FP32                                 | planning component only; not a full-model FPS                                      |

All reported measurements were obtained on an NVIDIA A40 at batch size 1 and FP32. FPS is calculated as the reciprocal of mean latency. The reported timing boundaries and benchmark implementations are not fully identical across models. These values should therefore be described as reported model-call measurements, not a perfectly standardized end-to-end throughput comparison. ST-P3 planning-only FPS is a component measurement, not full-model FPS.

## 3. Collision comparison

| Model    |   Collision_1s_percent |   Collision_2s_percent |   Collision_3s_percent |   Mean_1_2_3s_percent |
|:---------|-----------------------:|-----------------------:|-----------------------:|----------------------:|
| ST-P3    |                 0.25   |                 0.6    |                 1.24   |                0.6967 |
| VAD-Tiny |                 0.1038 |                 0.1556 |                 0.3735 |                0.211  |
| UniAD    |                 0.0208 |                 0.0415 |                 0.4358 |                0.166  |

Collision values are retained from the existing model evaluators. Their evaluation definitions and temporal aggregation conventions have not been fully established as identical across all three implementations. Treat this comparison as provisional and do not claim a definitive cross-model collision ranking until the definitions are harmonized.

## 4. Qualitative scenario analysis

Trajectory comparisons were generated for straight-driving, turning and lateral-shift candidate samples. The selections are based on trajectory geometry. Turning candidates have not all been verified as intersection turns, and lateral-shift candidates have not all been verified as actual lane changes. They should be described as geometry-based scenario candidates.

## 5. Failure-case analysis

|    | model    |   sample_count |   mean_error_m |   median_error_m |   maximum_error_m |   mean_3s_error_m |   maximum_3s_error_m |
|---:|:---------|---------------:|---------------:|-----------------:|------------------:|------------------:|---------------------:|
|  0 | ST-P3    |           4819 |       2.895    |         2.08055  |          16.514   |           4.87542 |             28.319   |
|  1 | VAD-Tiny |           4819 |       1.01735  |         0.895721 |           5.01396 |           1.88866 |             10.4259  |
|  2 | UniAD    |           4819 |       0.780259 |         0.676836 |           4.65034 |           1.53127 |              9.17221 |

Failure analysis covers all 4,819 common samples per model. Common difficult samples are ranked using the average of within-model error percentiles, reducing domination by the larger raw error scale of one model. Model-specific cases are identified by comparing each model's error percentile with the average percentile of the other two models. These are trajectory-error outliers; their scene-level causes have not been established.

## 6. Dense-traffic analysis and limitations

A verified dense-traffic classification could not be completed because per-frame vehicle-count or detection data for the common 4,819 samples have not yet been received. This analysis is therefore left as a limitation rather than inferred from ego-vehicle trajectories alone.

## 7. Overall findings

- UniAD achieved the lowest mean six-horizon L2 error on the common subset.
- VAD-Tiny had lower mean trajectory error than ST-P3.
- VAD-Tiny had the lowest reported model-call latency among the three models.
- ST-P3's forward-plus-planning measurement was 690.8 ms per sample, while its forward-pass measurement was 664.5 ms.
- Several samples were difficult for all three models, while other severe errors were model-specific.
- Collision and scenario interpretations require the qualifications described above.
