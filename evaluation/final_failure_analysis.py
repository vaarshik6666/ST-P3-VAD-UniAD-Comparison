import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("COMPARISON_RESULTS_DIR", str(REPO_ROOT / "results"))).expanduser().resolve()
RUN_OUTPUT = Path(os.environ.get("COMPARISON_OUTPUT_DIR", str(REPO_ROOT / "generated_results"))).expanduser().resolve()
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = RUN_OUTPUT
INPUT = os.path.join(BASE, "failure_cases_all_models.csv")
os.makedirs(BASE, exist_ok=True)

print("\nLoading existing trajectory-error results...")
df = pd.read_csv(INPUT)

models = ["ST-P3", "VAD-Tiny", "UniAD"]
required = ["token", "model", "mean_6_horizon_error_m", "error_3.0s_m"]

if not all(c in df.columns for c in required):
    raise ValueError("Input CSV is missing required columns.")

if df.duplicated(["token", "model"]).any():
    raise ValueError("Duplicate token/model entries found.")

wide = df.pivot(
    index="token",
    columns="model",
    values="mean_6_horizon_error_m"
)

if not all(m in wide.columns for m in models):
    raise ValueError("One or more model results are missing.")

wide = wide[models].dropna()

if len(wide) != 4819:
    raise ValueError(
        f"Expected 4819 common samples, found {len(wide)}. "
        "Check token alignment before proceeding."
    )

print("Verified common samples:", len(wide))

# 1. Rank samples by relative difficulty across all three models.
# Percentile ranks avoid allowing ST-P3's larger error scale
# to dominate the common-failure ranking.
percentile = wide.rank(pct=True)

common = wide.copy()
common.columns = [m + "_mean_error_m" for m in models]
common["average_raw_error_m"] = wide.mean(axis=1)
common["average_error_percentile"] = percentile.mean(axis=1)
common["models_above_90th_percentile"] = (
    percentile > 0.90
).sum(axis=1)

common = common.sort_values(
    "average_error_percentile", ascending=False
)

common.to_csv(
    os.path.join(BASE, "common_failure_ranking.csv")
)

# 2. Model-specific failure ranking.
specific_frames = []

for model in models:
    other_models = [m for m in models if m != model]

    result = wide[[model] + other_models].copy()
    result["model"] = model
    result["own_error_percentile"] = percentile[model]
    result["other_models_average_percentile"] = (
        percentile[other_models].mean(axis=1)
    )
    result["relative_failure_gap"] = (
        result["own_error_percentile"]
        - result["other_models_average_percentile"]
    )

    result = result.sort_values(
        "relative_failure_gap", ascending=False
    ).head(50)

    specific_frames.append(result.reset_index())

specific = pd.concat(specific_frames, ignore_index=True)

specific.to_csv(
    os.path.join(BASE, "model_specific_failure_cases.csv"),
    index=False
)

# 3. Raw worst cases for each model.
worst = []

for model in models:
    part = df[df["model"] == model].copy()
    part = part.sort_values(
        "mean_6_horizon_error_m", ascending=False
    ).head(50)
    worst.append(part)

pd.concat(worst).to_csv(
    os.path.join(BASE, "final_top_50_failures_per_model.csv"),
    index=False
)

# 4. Summary statistics.
summary = df.groupby("model").agg(
    sample_count=("token", "count"),
    mean_error_m=("mean_6_horizon_error_m", "mean"),
    median_error_m=("mean_6_horizon_error_m", "median"),
    maximum_error_m=("mean_6_horizon_error_m", "max"),
    mean_3s_error_m=("error_3.0s_m", "mean"),
    maximum_3s_error_m=("error_3.0s_m", "max")
).reindex(models)

summary.to_csv(
    os.path.join(BASE, "failure_analysis_model_summary.csv")
)

# 5. Count samples in each model's top 10% error range.
high_counts = {}

for model in models:
    threshold = wide[model].quantile(0.90)
    high_counts[model] = int((wide[model] >= threshold).sum())

# 6. Plot error distributions.
plt.figure(figsize=(9, 6))

for model in models:
    plt.hist(
        wide[model],
        bins=60,
        alpha=0.45,
        label=model
    )

plt.xlabel("Mean six-horizon trajectory error (m)")
plt.ylabel("Number of samples")
plt.title("Trajectory Error Distributions Across Models")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(BASE, "final_failure_error_distributions.png"),
    dpi=200
)
plt.close()

# 7. Plot the 15 most difficult samples by average percentile rank.
top = common.head(15).iloc[::-1]

plt.figure(figsize=(10, 7))
y = np.arange(len(top))
height = 0.24

for i, model in enumerate(models):
    plt.barh(
        y + (i - 1) * height,
        percentile.loc[top.index, model],
        height=height,
        label=model
    )

plt.yticks(y, [t[:12] for t in top.index])
plt.xlabel("Within-model error percentile")
plt.title("Relative Difficulty of the 15 Most Challenging Samples")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(BASE, "common_failure_percentile_comparison.png"),
    dpi=200
)
plt.close()

# 8. Write a report-ready summary.
summary_file = os.path.join(BASE, "FINAL_FAILURE_ANALYSIS_SUMMARY.txt")

with open(summary_file, "w") as f:
    f.write("TEAM 24 - FINAL FAILURE CASE ANALYSIS\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"Common samples analyzed: {len(wide)}\n")
    f.write("Models: ST-P3, VAD-Tiny, UniAD\n")
    f.write("Error metric: Mean Euclidean trajectory error over six horizons\n\n")

    f.write("MODEL ERROR SUMMARY\n")
    f.write(summary.to_string())
    f.write("\n\n")

    f.write("TOP 10 COMMONLY DIFFICULT SAMPLES\n")
    f.write(
        common.head(10).to_string()
    )
    f.write("\n\n")

    f.write("SAMPLES ABOVE EACH MODEL'S 90TH PERCENTILE\n")
    for model, count in high_counts.items():
        f.write(f"{model}: {count} samples\n")

    f.write("\nINTERPRETATION NOTES\n")
    f.write(
        "- Common failures are ranked using the average within-model "
        "percentile, not raw error, so one model's larger error scale "
        "does not dominate the ranking.\n"
    )
    f.write(
        "- Model-specific cases are ranked by the gap between a model's "
        "error percentile and the average percentile of the other two.\n"
    )
    f.write(
        "- These are trajectory-error outliers. They do not establish "
        "the scene cause or traffic density.\n"
    )
    f.write(
        "- Scene-level interpretation requires matching sample tokens "
        "to verified scene metadata or visual evidence.\n"
    )

print("\nFAILURE ANALYSIS COMPLETED")
print("\nModel summary:")
print(summary.round(4).to_string())

print("\nTop 10 common difficult samples:")
print(common.head(10).round(3).to_string())

print("\nFiles generated:")
for name in [
    "common_failure_ranking.csv",
    "model_specific_failure_cases.csv",
    "final_top_50_failures_per_model.csv",
    "failure_analysis_model_summary.csv",
    "final_failure_error_distributions.png",
    "common_failure_percentile_comparison.png",
    "FINAL_FAILURE_ANALYSIS_SUMMARY.txt"
]:
    print(" -", os.path.join(BASE, name))

print("\nNo model inference or GPU computation was performed.")
