import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("COMPARISON_RESULTS_DIR", str(REPO_ROOT / "results"))).expanduser().resolve()
RUN_OUTPUT = Path(os.environ.get("COMPARISON_OUTPUT_DIR", str(REPO_ROOT / "generated_results"))).expanduser().resolve()
import json
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================
# TEAM 24: CONSOLIDATED COMPARATIVE ANALYSIS
# Models: ST-P3, VAD-Tiny, UniAD
# Dataset: nuScenes validation, common 4819 samples
# ============================================================

BASE = RESULTS
OUT = RUN_OUTPUT

os.makedirs(OUT, exist_ok=True)

STP3_FILE = os.path.join(BASE, "stp3/shared/stp3_trainval_raw.npz")
VAD_FILE = os.path.join(BASE, "vad/vad_tiny_traj.npz")
UNIAD_JSON = os.path.join(BASE, "uniad/planning_common4819.json")
UNIAD_CASES = os.path.join(BASE, "uniad/uniad_3s_cases.csv")

def save_csv(filename, header, rows):
    with open(os.path.join(OUT, filename), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def selected_horizons(values):
    values = np.asarray(values, dtype=float)
    return [values[1], values[3], values[5],
            np.mean([values[1], values[3], values[5]])]

def cumulative_horizons(values):
    values = np.asarray(values, dtype=float)
    running = np.cumsum(values) / np.arange(1, len(values) + 1)
    return selected_horizons(running)

def fmt(x):
    return "%.4f" % float(x)

print("\n" + "=" * 65)
print("TEAM 24: THREE-MODEL COMPARATIVE ANALYSIS")
print("=" * 65)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

for f in [STP3_FILE, VAD_FILE, UNIAD_JSON, UNIAD_CASES]:
    if not os.path.exists(f):
        raise FileNotFoundError("Required input missing: " + f)

s = np.load(STP3_FILE, allow_pickle=False)
v = np.load(VAD_FILE, allow_pickle=False)

with open(UNIAD_JSON) as f:
    uj = json.load(f)

st_tokens = [str(t) for t in s["tokens"]]
vad_tokens = [str(t) for t in v["tokens"]]

print("\n[1] INPUT DATA")
print("ST-P3 samples:", len(st_tokens))
print("VAD samples:", len(vad_tokens))
print("ST-P3 prediction shape:", s["pred"].shape)
print("VAD prediction shape:", v["pred"].shape)

if len(st_tokens) != 4819 or len(vad_tokens) != 4819:
    raise ValueError("Expected 4819 samples in both trajectory files.")

if set(st_tokens) != set(vad_tokens):
    raise ValueError("ST-P3 and VAD sample tokens do not match.")

# Reorder VAD to exactly match ST-P3 token ordering.
vad_index = {token: i for i, token in enumerate(vad_tokens)}
order = np.array([vad_index[t] for t in st_tokens])

st_pred = np.asarray(s["pred"], dtype=float)
st_gt = np.asarray(s["stp3_gt"], dtype=float)

vad_pred = np.asarray(v["pred"], dtype=float)[order]
vad_gt = np.asarray(v["gt"], dtype=float)[order]

print("Token sets match: YES")
print("VAD reordered to ST-P3 sample order.")

gt_difference = np.max(np.abs(st_gt - vad_gt))
print("Maximum ST-P3/VAD ground-truth difference: %.8f m" % gt_difference)

if gt_difference > 0.01:
    raise ValueError("Ground-truth mismatch exceeds tolerance.")

# ------------------------------------------------------------
# 2. CALCULATE L2 ERRORS
# ------------------------------------------------------------

st_error = np.linalg.norm(st_pred - st_gt, axis=-1).mean(axis=0)
vad_error = np.linalg.norm(vad_pred - vad_gt, axis=-1).mean(axis=0)

uniad = uj["subset_first2_dropped"]
uniad_error = np.asarray(uniad["L2"], dtype=float)

if len(uniad_error) != 6:
    raise ValueError("UniAD JSON must contain six L2 horizons.")

models = {
    "ST-P3": st_error,
    "VAD-Tiny": vad_error,
    "UniAD": uniad_error
}

print("\n[2] L2 ERROR AT EACH HORIZON")
print("Horizons: 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 seconds")
for name, values in models.items():
    print(name, np.round(values, 4))

# Single-time L2: error at the exact horizon.
single_rows = []
for name, values in models.items():
    selected = selected_horizons(values)
    single_rows.append([name] + [fmt(x) for x in selected])

save_csv(
    "l2_single_time.csv",
    ["Model", "L2_1s_m", "L2_2s_m", "L2_3s_m", "Mean_1_2_3s_m"],
    single_rows
)

# Cumulative/running-mean L2.
cumulative_rows = []
for name, values in models.items():
    selected = cumulative_horizons(values)
    cumulative_rows.append([name] + [fmt(x) for x in selected])

save_csv(
    "l2_cumulative_mean.csv",
    ["Model", "L2_1s_m", "L2_2s_m", "L2_3s_m", "Mean_1_2_3s_m"],
    cumulative_rows
)

# ------------------------------------------------------------
# 3. COLLISION COMPARISON
# ------------------------------------------------------------

# ST-P3 values are the evaluator-reported percentages already
# used in the team's existing score_all.py.
st_box = np.array([0.25, 0.60, 1.24])

# VAD collision arrays are per-sample fractions at 1, 2, 3 sec.
vad_box_array = np.asarray(v["box_col3"], dtype=float)[order]
vad_box = np.mean(vad_box_array, axis=0) * 100.0

# UniAD JSON stores six per-step collision fractions.
uniad_box_all = np.asarray(uniad["obj_box_col"], dtype=float)
uniad_box = np.asarray(selected_horizons(uniad_box_all)[:3]) * 100.0

collision_rows = []
collision_values = {
    "ST-P3": st_box,
    "VAD-Tiny": vad_box,
    "UniAD": uniad_box
}

for name, values in collision_values.items():
    avg = np.mean(values)
    collision_rows.append(
        [name, fmt(values[0]), fmt(values[1]), fmt(values[2]), fmt(avg)]
    )

save_csv(
    "box_collision_comparison.csv",
    ["Model", "Collision_1s_percent", "Collision_2s_percent",
     "Collision_3s_percent", "Mean_1_2_3s_percent"],
    collision_rows
)

# Also export UniAD point collision, separately.
uniad_point = np.asarray(uniad["obj_col"], dtype=float)
point_rows = [[
    "UniAD",
    fmt(uniad_point[1] * 100),
    fmt(uniad_point[3] * 100),
    fmt(uniad_point[5] * 100)
]]
save_csv(
    "uniad_point_collision.csv",
    ["Model", "Point_Collision_1s_percent",
     "Point_Collision_2s_percent", "Point_Collision_3s_percent"],
    point_rows
)

print("\n[3] BOX COLLISION (%)")
for name, values in collision_values.items():
    print("%-12s" % name, np.round(values, 4),
          "mean =", round(float(np.mean(values)), 4))

# ------------------------------------------------------------
# 4. THREE-MODEL L2 FIGURES
# ------------------------------------------------------------

horizons = np.array([1, 2, 3])

fig, ax = plt.subplots(figsize=(9, 5.5))

for name, values in models.items():
    ax.plot(
        horizons,
        selected_horizons(values)[:3],
        marker="o",
        linewidth=2,
        markersize=7,
        label=name
    )

ax.set_xlabel("Prediction horizon (s)")
ax.set_ylabel("L2 displacement error (m)")
ax.set_title("Three-model planning comparison: single-time L2")
ax.set_xticks(horizons)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "l2_single_time_comparison.png"), dpi=300)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5.5))

for name, values in models.items():
    ax.plot(
        horizons,
        cumulative_horizons(values)[:3],
        marker="o",
        linewidth=2,
        markersize=7,
        label=name
    )

ax.set_xlabel("Prediction horizon (s)")
ax.set_ylabel("Cumulative mean L2 error (m)")
ax.set_title("Three-model planning comparison: cumulative mean L2")
ax.set_xticks(horizons)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "l2_cumulative_comparison.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------------------
# 5. COLLISION FIGURE
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))
width = 0.24
positions = np.arange(3)

for i, (name, values) in enumerate(collision_values.items()):
    ax.bar(
        positions + (i - 1) * width,
        values,
        width=width,
        label=name
    )

ax.set_xticks(positions)
ax.set_xticklabels(["1 s", "2 s", "3 s"])
ax.set_ylabel("Box collision (%)")
ax.set_title("Box collision comparison")
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "box_collision_comparison.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------------------
# 6. REPRESENTATIVE ST-P3 AND VAD TRAJECTORIES
# ------------------------------------------------------------

st_sample_error = np.linalg.norm(st_pred[:, -1] - st_gt[:, -1], axis=1)
vad_sample_error = np.linalg.norm(vad_pred[:, -1] - vad_gt[:, -1], axis=1)

# Select median, 90th-percentile, and worst ST-P3 cases.
sorted_idx = np.argsort(st_sample_error)
representatives = [
    ("median_STP3_error", sorted_idx[len(sorted_idx) // 2]),
    ("90th_percentile_STP3_error", sorted_idx[int(0.90 * (len(sorted_idx) - 1))]),
    ("worst_STP3_error", sorted_idx[-1])
]

trajectory_rows = []

for label, idx in representatives:
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.plot(
        st_gt[idx, :, 0], st_gt[idx, :, 1],
        marker="o", linewidth=2, label="Ground truth"
    )
    ax.plot(
        st_pred[idx, :, 0], st_pred[idx, :, 1],
        marker="s", linestyle="--", label="ST-P3"
    )
    ax.plot(
        vad_pred[idx, :, 0], vad_pred[idx, :, 1],
        marker="^", linestyle="-.", label="VAD-Tiny"
    )

    ax.scatter([0], [0], marker="*", s=130, label="Ego position")
    ax.set_xlabel("Longitudinal position x (m)")
    ax.set_ylabel("Lateral position y (m)")
    ax.set_title(label.replace("_", " "))
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    filename = label + ".png"
    fig.savefig(os.path.join(OUT, filename), dpi=300)
    plt.close(fig)

    trajectory_rows.append([
        label,
        st_tokens[idx],
        fmt(st_sample_error[idx]),
        fmt(vad_sample_error[idx])
    ])

save_csv(
    "representative_trajectory_samples.csv",
    ["Selection", "NuScenes_token", "STP3_3s_error_m", "VAD_3s_error_m"],
    trajectory_rows
)

# ------------------------------------------------------------
# 7. SAMPLE-LEVEL ST-P3 AND VAD ERROR DATA
# ------------------------------------------------------------

sample_rows = []
for i, token in enumerate(st_tokens):
    sample_rows.append([
        token,
        fmt(st_sample_error[i]),
        fmt(vad_sample_error[i])
    ])

save_csv(
    "sample_level_stp3_vad_errors.csv",
    ["NuScenes_token", "STP3_3s_L2_m", "VAD_Tiny_3s_L2_m"],
    sample_rows
)

# ------------------------------------------------------------
# 8. UNIAD FAILURE CASE ANALYSIS
# ------------------------------------------------------------

with open(UNIAD_CASES, newline="") as f:
    reader = csv.DictReader(f)
    cases = list(reader)

cases.sort(key=lambda x: float(x["err_3s"]), reverse=True)

top_rows = []
for case in cases[:50]:
    top_rows.append([
        case["token"],
        case["scene"],
        case["frame_idx"],
        case["command"],
        case["pred_dist_3s"],
        case["gt_dist_3s"],
        case["err_3s"]
    ])

save_csv(
    "uniad_top_50_failure_cases.csv",
    ["token", "scene", "frame_idx", "command",
     "pred_dist_3s", "gt_dist_3s", "err_3s"],
    top_rows
)

uniad_errors = np.array([float(c["err_3s"]) for c in cases])

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.hist(uniad_errors, bins=40)
ax.set_xlabel("UniAD 3-second distance error (m)")
ax.set_ylabel("Number of samples")
ax.set_title("UniAD 3-second error distribution")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "uniad_failure_error_distribution.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------------------
# 9. LATENCY TEMPLATE
# ------------------------------------------------------------

latency_path = os.path.join(OUT, "latency_template.csv")

if not os.path.exists(latency_path):
    save_csv(
        "latency_template.csv",
        ["Model", "GPU", "Batch_size", "Warmup_runs",
         "Timed_runs", "Mean_ms", "Median_ms", "P95_ms",
         "FPS", "Peak_GPU_memory_GB", "Notes"],
        [
            ["ST-P3", "NVIDIA A40", 1, 50, 500, "", "", "", "", "", ""],
            ["VAD-Tiny", "NVIDIA A40", 1, 50, 500, "", "", "", "", "", ""],
            ["UniAD", "NVIDIA A40", 1, 50, 500, "", "", "", "", "", ""]
        ]
    )

# ------------------------------------------------------------
# 10. SUMMARY REPORT
# ------------------------------------------------------------

with open(os.path.join(OUT, "ANALYSIS_SUMMARY.txt"), "w") as f:
    f.write("TEAM 24 COMPARATIVE ANALYSIS\n")
    f.write("============================\n\n")
    f.write("Dataset: nuScenes validation, common 4819 samples\n")
    f.write("Models: ST-P3, VAD-Tiny, UniAD\n\n")

    f.write("SINGLE-TIME L2 (m)\n")
    for row in single_rows:
        f.write("%-12s %s\n" % (row[0], ", ".join(row[1:])))

    f.write("\nCUMULATIVE-MEAN L2 (m)\n")
    for row in cumulative_rows:
        f.write("%-12s %s\n" % (row[0], ", ".join(row[1:])))

    f.write("\nBOX COLLISION (%)\n")
    for row in collision_rows:
        f.write("%-12s %s\n" % (row[0], ", ".join(row[1:])))

    f.write("\nLIMITATIONS / REMAINING WORK\n")
    f.write("1. UniAD L2 here uses native JSON; the final common-reference analysis uses exported trajectories.\n")
    f.write("2. Run team24_qualitative_analysis.py for the common-reference L2 summary and overlays.\n")
    f.write("3. Recorded latency is summarized by create_latency_comparison.py; no new benchmark is required.\n")
    f.write("4. Collision values come from model-specific evaluators; verify exact definitions before claiming strict equivalence.\n")
    f.write("5. ST-P3 collision values are evaluator-reported values carried over from the existing team analysis script.\n")

# ------------------------------------------------------------
# 11. FINAL OUTPUT
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)
print("Output directory:", OUT)
print("\nGenerated files:")

for name in sorted(os.listdir(OUT)):
    path = os.path.join(OUT, name)
    if os.path.isfile(path):
        print("  %-48s %8.1f KB" %
              (name, os.path.getsize(path) / 1024))

print("\nThree-model L2 comparison:")
for row in single_rows:
    print("%-12s" % row[0], row[1:])

print("\nNext: run team24_qualitative_analysis.py for the common-reference comparison.")
print("See ANALYSIS_SUMMARY.txt for limitations.")
