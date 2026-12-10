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

ROOT = REPO_ROOT
OUT = RUN_OUTPUT
os.makedirs(OUT, exist_ok=True)

print("\nLoading saved predictions...")

# =========================================================
# 1. LOAD DATA
# =========================================================

vad = np.load(RESULTS / "vad/vad_tiny_traj.npz")
stp = np.load(RESULTS / "stp3/shared/stp3_trainval_raw.npz")

vad_tokens = vad["tokens"].astype(str)
stp_tokens = stp["tokens"].astype(str)

vad_pred = vad["pred"].astype(float)
vad_gt = vad["gt"].astype(float)

stp_pred_raw = stp["pred"].astype(float)
stp_gt_raw = stp["stp3_gt"].astype(float)

uniad = pd.read_csv(RESULTS / "uniad/uniad_traj_4819.csv")
uniad_tokens = uniad["token"].astype(str).to_numpy()

def load_csv_trajectories(df):
    horizons = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    pred = np.stack([
        np.column_stack([
            df[f"pred_x_{t:.1f}s"].to_numpy(),
            df[f"pred_y_{t:.1f}s"].to_numpy()
        ])
        for t in horizons
    ], axis=1)

    gt = np.stack([
        np.column_stack([
            df[f"gt_x_{t:.1f}s"].to_numpy(),
            df[f"gt_y_{t:.1f}s"].to_numpy()
        ])
        for t in horizons
    ], axis=1)

    return pred.astype(float), gt.astype(float)

uniad_pred, uniad_gt = load_csv_trajectories(uniad)

# =========================================================
# 2. VALIDATE AND ALIGN TOKENS
# =========================================================

for name, token_array in [
    ("VAD", vad_tokens),
    ("ST-P3", stp_tokens),
    ("UniAD", uniad_tokens)
]:
    if len(set(token_array)) != len(token_array):
        raise ValueError(f"Duplicate tokens found in {name}.")

if not (
    set(vad_tokens) == set(stp_tokens) == set(uniad_tokens)
):
    raise ValueError("The three models do not contain identical token sets.")

stp_index = {token: i for i, token in enumerate(stp_tokens)}
uniad_index = {token: i for i, token in enumerate(uniad_tokens)}

stp_order = np.array([stp_index[t] for t in vad_tokens])
uniad_order = np.array([uniad_index[t] for t in vad_tokens])

stp_pred = stp_pred_raw[stp_order]
stp_gt = stp_gt_raw[stp_order]

uniad_pred = uniad_pred[uniad_order]
uniad_gt = uniad_gt[uniad_order]

tokens = vad_tokens

if vad_pred.shape != (len(tokens), 6, 2):
    raise ValueError(f"Unexpected VAD prediction shape: {vad_pred.shape}")

if stp_pred.shape != (len(tokens), 6, 2):
    raise ValueError(f"Unexpected ST-P3 prediction shape: {stp_pred.shape}")

if uniad_pred.shape != (len(tokens), 6, 2):
    raise ValueError(f"Unexpected UniAD prediction shape: {uniad_pred.shape}")

print("Aligned samples:", len(tokens))

gt_difference = np.mean(np.abs(vad_gt - uniad_gt))
print(
    "Mean absolute GT difference, VAD vs UniAD:",
    f"{gt_difference:.8f} m"
)

# Use the common VAD ground truth as reference.
# No coordinate-axis flips are applied.
common_gt = vad_gt

# =========================================================
# 3. CALCULATE PER-SAMPLE L2 ERRORS
# =========================================================

models = {
    "VAD-Tiny": vad_pred,
    "UniAD": uniad_pred,
    "ST-P3": stp_pred
}

horizons = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

errors = {}

for name, pred in models.items():
    errors[name] = np.linalg.norm(
        pred - common_gt,
        axis=2
    )

error_rows = []

for i, token in enumerate(tokens):
    for name in models:
        row = {
            "token": token,
            "model": name,
            "mean_6_horizon_error_m": float(errors[name][i].mean()),
            "error_1s_m": float(errors[name][i, 1]),
            "error_2s_m": float(errors[name][i, 3]),
            "error_3s_m": float(errors[name][i, 5])
        }

        for j, horizon in enumerate(horizons):
            row[f"error_{horizon:.1f}s_m"] = float(
                errors[name][i, j]
            )

        error_rows.append(row)

all_errors = pd.DataFrame(error_rows)

all_errors.to_csv(
    os.path.join(OUT, "failure_cases_all_models.csv"),
    index=False
)

print("Saved per-sample errors.")

# =========================================================
# 4. TOP 50 FAILURE CASES FOR EACH MODEL
# =========================================================

top_failures = (
    all_errors
    .sort_values("mean_6_horizon_error_m", ascending=False)
    .groupby("model", group_keys=False)
    .head(50)
)

top_failures.to_csv(
    os.path.join(OUT, "top_50_failures_all_models.csv"),
    index=False
)

# =========================================================
# 5. OVERALL L2 SUMMARY
# =========================================================

summary_rows = []

for name in models:
    e = errors[name]

    summary_rows.append({
        "model": name,
        "L2_0.5s_m": e[:, 0].mean(),
        "L2_1.0s_m": e[:, 1].mean(),
        "L2_1.5s_m": e[:, 2].mean(),
        "L2_2.0s_m": e[:, 3].mean(),
        "L2_2.5s_m": e[:, 4].mean(),
        "L2_3.0s_m": e[:, 5].mean(),
        "six_horizon_mean_L2_m": e.mean()
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    os.path.join(OUT, "three_model_L2_summary.csv"),
    index=False
)

print("\nTHREE-MODEL L2 SUMMARY")
print(summary.round(4).to_string(index=False))

# =========================================================
# 6. SELECT REPRESENTATIVE CASES
# =========================================================

stp3_error_3s = errors["ST-P3"][:, 5]

quantile_targets = {
    "median_STP3_error": 0.50,
    "90th_percentile_STP3_error": 0.90,
    "worst_STP3_error": 1.00
}

selected = []
used_indices = set()

for label, quantile in quantile_targets.items():
    target = np.quantile(stp3_error_3s, quantile)

    candidates = np.argsort(
        np.abs(stp3_error_3s - target)
    )

    chosen = next(
        (int(i) for i in candidates if int(i) not in used_indices),
        int(candidates[0])
    )

    used_indices.add(chosen)
    selected.append((label, chosen))

# =========================================================
# 7. THREE-MODEL TRAJECTORY OVERLAY PLOTS
# =========================================================

colors = {
    "Ground truth": "black",
    "VAD-Tiny": "tab:blue",
    "UniAD": "tab:orange",
    "ST-P3": "tab:red"
}

representative_rows = []

for label, i in selected:

    fig, ax = plt.subplots(figsize=(8, 8))

    gt = common_gt[i]

    ax.plot(
        np.r_[0, gt[:, 0]],
        np.r_[0, gt[:, 1]],
        marker="o",
        linewidth=2.8,
        color=colors["Ground truth"],
        label="Ground truth"
    )

    for name, pred in models.items():
        ax.plot(
            np.r_[0, pred[i, :, 0]],
            np.r_[0, pred[i, :, 1]],
            marker="o",
            linewidth=2,
            color=colors[name],
            label=name
        )

    ax.set_title(
        f"{label.replace('_', ' ')}\n"
        f"ST-P3 3s error = {errors['ST-P3'][i, 5]:.2f} m"
    )

    ax.set_xlabel("Lateral position x (m)")
    ax.set_ylabel("Forward position y (m)")
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    ax.legend()

    fig.tight_layout()

    filename = f"trajectory_overlay_{label}.png"

    fig.savefig(
        os.path.join(OUT, filename),
        dpi=200
    )

    plt.close(fig)

    representative_rows.append({
        "selection": label,
        "token": tokens[i],
        "STP3_3s_error_m": errors["ST-P3"][i, 5],
        "VAD_3s_error_m": errors["VAD-Tiny"][i, 5],
        "UniAD_3s_error_m": errors["UniAD"][i, 5],
        "STP3_mean_error_m": errors["ST-P3"][i].mean(),
        "VAD_mean_error_m": errors["VAD-Tiny"][i].mean(),
        "UniAD_mean_error_m": errors["UniAD"][i].mean()
    })

representative = pd.DataFrame(representative_rows)

representative.to_csv(
    os.path.join(
        OUT,
        "representative_trajectory_samples_all_models.csv"
    ),
    index=False
)

# =========================================================
# 8. PLOT ERROR VS PREDICTION HORIZON
# =========================================================

fig, ax = plt.subplots(figsize=(8, 5))

for name in models:
    ax.plot(
        horizons,
        errors[name].mean(axis=0),
        marker="o",
        linewidth=2,
        label=name
    )

ax.set_xlabel("Prediction horizon (seconds)")
ax.set_ylabel("Mean L2 displacement error (m)")
ax.set_title("Three-model trajectory prediction error")
ax.set_xticks(horizons)
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    os.path.join(OUT, "three_model_L2_vs_horizon.png"),
    dpi=200
)

plt.close(fig)

# =========================================================
# 9. WRITE SUMMARY FILE
# =========================================================

summary_path = os.path.join(
    OUT,
    "QUALITATIVE_ANALYSIS_SUMMARY.txt"
)

with open(summary_path, "w") as f:

    f.write("TEAM 24 - THREE MODEL QUALITATIVE ANALYSIS\n")
    f.write("==========================================\n\n")

    f.write(f"Common samples: {len(tokens)}\n")
    f.write("Models: VAD-Tiny, UniAD, ST-P3\n")
    f.write("Prediction horizons: 0.5 to 3.0 seconds\n")
    f.write("All predictions aligned by nuScenes token.\n")
    f.write("No coordinate-axis sign flips were applied.\n")

    f.write(
        f"Mean absolute GT difference, VAD vs UniAD: "
        f"{gt_difference:.8f} m\n\n"
    )

    f.write("MEAN L2 ERROR BY HORIZON (m)\n")
    f.write(summary.round(4).to_string(index=False))
    f.write("\n\n")

    f.write("REPRESENTATIVE CASES\n")
    f.write(representative.round(4).to_string(index=False))
    f.write("\n\n")

    f.write("OUTPUT FILES\n")
    f.write("- failure_cases_all_models.csv\n")
    f.write("- top_50_failures_all_models.csv\n")
    f.write("- three_model_L2_summary.csv\n")
    f.write("- representative_trajectory_samples_all_models.csv\n")
    f.write("- trajectory_overlay_median_STP3_error.png\n")
    f.write("- trajectory_overlay_90th_percentile_STP3_error.png\n")
    f.write("- trajectory_overlay_worst_STP3_error.png\n")
    f.write("- three_model_L2_vs_horizon.png\n\n")

    f.write(
        "NOTE: Representative cases are selected by ST-P3 "
        "3-second error. They are not classified as straight "
        "driving, turns, lane changes, or dense traffic. Such "
        "labels require verified scene context or maneuver metadata.\n"
    )

# =========================================================
# 10. PRINT RESULTS
# =========================================================

print("\nREPRESENTATIVE CASES")
print(representative.round(4).to_string(index=False))

print("\nOUTPUT DIRECTORY:")
print(OUT)

print("\nCREATED FILES:")

for filename in sorted(os.listdir(OUT)):
    if (
        filename.startswith("trajectory_overlay_")
        or filename in [
            "failure_cases_all_models.csv",
            "top_50_failures_all_models.csv",
            "three_model_L2_summary.csv",
            "representative_trajectory_samples_all_models.csv",
            "three_model_L2_vs_horizon.png",
            "QUALITATIVE_ANALYSIS_SUMMARY.txt"
        ]
    ):
        print(" -", filename)

print("\nANALYSIS COMPLETED SUCCESSFULLY.")
