import os
import shutil
import zipfile
import pandas as pd

BASE = "analysis_neeraja/TEAM24_analysis_outputs"
OUT = "analysis_neeraja/TEAM24_FINAL_CONTRIBUTION"
os.makedirs(OUT, exist_ok=True)

# Files selected for the final contribution
files = [
    "three_model_L2_summary.csv",
    "three_model_L2_vs_horizon.png",
    "l2_cumulative_mean.csv",
    "l2_cumulative_comparison.png",
    "l2_single_time.csv",
    "l2_single_time_comparison.png",
    "latency_comparison.csv",
    "latency_comparison.png",
    "LATENCY_METHODS_AND_RESULTS.txt",
    "box_collision_comparison.csv",
    "box_collision_comparison.png",
    "uniad_point_collision.csv",
    "scenario_candidate_samples.csv",
    "scenario_straight_comparisons.png",
    "scenario_turning_comparisons.png",
    "scenario_lateral_shift_comparisons.png",
    "representative_trajectory_samples_all_models.csv",
    "trajectory_overlay_median_STP3_error.png",
    "trajectory_overlay_90th_percentile_STP3_error.png",
    "trajectory_overlay_worst_STP3_error.png",
    "failure_analysis_model_summary.csv",
    "common_failure_ranking.csv",
    "model_specific_failure_cases.csv",
    "final_top_50_failures_per_model.csv",
    "final_failure_error_distributions.png",
    "common_failure_percentile_comparison.png",
    "FINAL_FAILURE_ANALYSIS_SUMMARY.txt",
    "QUALITATIVE_ANALYSIS_SUMMARY.txt",
    "TEAM24_FINAL_RESULTS_CHECK.txt",
]

print("Collecting final contribution files...")
missing = []

for name in files:
    src = os.path.join(BASE, name)
    if os.path.isfile(src):
        shutil.copy2(src, OUT)
    else:
        missing.append(name)

if missing:
    print("\nWARNING: These expected files were not found:")
    for name in missing:
        print(" -", name)

# Read numerical results directly from existing CSVs
l2 = pd.read_csv(os.path.join(BASE, "three_model_L2_summary.csv"))
lat = pd.read_csv(os.path.join(BASE, "latency_comparison.csv"))
fail = pd.read_csv(os.path.join(BASE, "failure_analysis_model_summary.csv"))
collision = pd.read_csv(os.path.join(BASE, "box_collision_comparison.csv"))

report = os.path.join(OUT, "NEERAJA_REPORT_CONTRIBUTION.md")

with open(report, "w") as f:
    f.write("# Team 24: Comparative Analysis Contribution\n\n")
    f.write("## Evaluation scope\n\n")
    f.write(
        "The analysis compares VAD-Tiny, UniAD and ST-P3 on the "
        "common nuScenes validation subset of 4,819 samples. "
        "Trajectory predictions are evaluated at six future horizons: "
        "0.5, 1.0, 1.5, 2.0, 2.5 and 3.0 seconds.\n\n"
    )

    f.write("## 1. Trajectory prediction accuracy\n\n")
    f.write(l2.to_markdown(index=False))
    f.write("\n\n")
    f.write(
        "On the common subset, UniAD has the lowest six-horizon "
        "mean L2 error (0.780 m), followed by VAD-Tiny (1.017 m) "
        "and ST-P3 (2.895 m). These are results on the project's "
        "common evaluation subset and should not be presented as "
        "exact reproductions of published benchmark protocols.\n\n"
    )

    f.write("## 2. Latency and FPS\n\n")
    f.write(lat.to_markdown(index=False))
    f.write("\n\n")
    f.write(
        "All reported measurements were obtained on an NVIDIA A40 "
        "at batch size 1 and FP32. FPS is calculated as the reciprocal "
        "of mean latency. The reported timing boundaries and benchmark "
        "implementations are not fully identical across models. "
        "These values should therefore be described as reported "
        "model-call measurements, not a perfectly standardized "
        "end-to-end throughput comparison. ST-P3 planning-only FPS "
        "is a component measurement, not full-model FPS.\n\n"
    )

    f.write("## 3. Collision comparison\n\n")
    f.write(collision.to_markdown(index=False))
    f.write("\n\n")
    f.write(
        "Collision values are retained from the existing model "
        "evaluators. Their evaluation definitions and temporal "
        "aggregation conventions have not been fully established "
        "as identical across all three implementations. Treat this "
        "comparison as provisional and do not claim a definitive "
        "cross-model collision ranking until the definitions are "
        "harmonized.\n\n"
    )

    f.write("## 4. Qualitative scenario analysis\n\n")
    f.write(
        "Trajectory comparisons were generated for straight-driving, "
        "turning and lateral-shift candidate samples. The selections "
        "are based on trajectory geometry. Turning candidates have "
        "not all been verified as intersection turns, and lateral-shift "
        "candidates have not all been verified as actual lane changes. "
        "They should be described as geometry-based scenario candidates.\n\n"
    )

    f.write("## 5. Failure-case analysis\n\n")
    f.write(fail.to_markdown())
    f.write("\n\n")
    f.write(
        "Failure analysis covers all 4,819 common samples per model. "
        "Common difficult samples are ranked using the average of "
        "within-model error percentiles, reducing domination by the "
        "larger raw error scale of one model. Model-specific cases "
        "are identified by comparing each model's error percentile "
        "with the average percentile of the other two models. "
        "These are trajectory-error outliers; their scene-level "
        "causes have not been established.\n\n"
    )

    f.write("## 6. Dense-traffic analysis and limitations\n\n")
    f.write(
        "A verified dense-traffic classification could not be completed "
        "because per-frame vehicle-count or detection data for the "
        "common 4,819 samples have not yet been received. This analysis "
        "is therefore left as a limitation rather than inferred from "
        "ego-vehicle trajectories alone.\n\n"
    )

    f.write("## 7. Overall findings\n\n")
    f.write(
        "- UniAD achieved the lowest mean six-horizon L2 error on "
        "the common subset.\n"
        "- VAD-Tiny had lower mean trajectory error than ST-P3.\n"
        "- VAD-Tiny had the lowest reported model-call latency among "
        "the three models.\n"
        "- ST-P3's forward-plus-planning measurement was 690.8 ms "
        "per sample, while its forward-pass measurement was 664.5 ms.\n"
        "- Several samples were difficult for all three models, "
        "while other severe errors were model-specific.\n"
        "- Collision and scenario interpretations require the "
        "qualifications described above.\n"
    )

# Build README
with open(os.path.join(OUT, "README.txt"), "w") as f:
    f.write(
        "TEAM 24 - FINAL CONTRIBUTION PACKAGE\n"
        "====================================\n\n"
        "This folder contains the quantitative and qualitative "
        "analysis contribution, including L2, latency/FPS, collision, "
        "scenario and failure-case outputs, plus a report-ready "
        "Markdown summary.\n\n"
        "Important limitations:\n"
        "1. Dense traffic could not be verified without detection data.\n"
        "2. Scenario labels are geometry-based candidates.\n"
        "3. Collision definitions are not yet confirmed identical.\n"
        "4. Latency timing boundaries differ between implementations.\n"
    )

# Create ZIP archive
archive = "analysis_neeraja/TEAM24_Neeraja_Final_Contribution.zip"

with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, names in os.walk(OUT):
        for name in names:
            path = os.path.join(root, name)
            z.write(path, os.path.relpath(path, OUT))

print("\nFINAL PACKAGE CREATED")
print("Folder:", OUT)
print("ZIP:", archive)
print("Files included:", len(os.listdir(OUT)))
print("Missing expected files:", len(missing))
print("\nReport-ready summary:", os.path.join(OUT, "NEERAJA_REPORT_CONTRIBUTION.md"))
