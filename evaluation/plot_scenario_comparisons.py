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
from matplotlib.lines import Line2D

OUT = RUN_OUTPUT
os.makedirs(OUT, exist_ok=True)

print("Loading data...")

# Load trajectories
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

horizons = [0.5, 1, 1.5, 2, 2.5, 3]

def get_trajectories(df, prefix):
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

uniad_pred, uniad_gt = get_trajectories(uniad, "uniad")

# Align ST-P3 and UniAD to VAD token order
if not (
    set(vad_tokens) == set(stp_tokens) == set(uniad_tokens)
):
    raise ValueError("Token sets do not match.")

stp_lookup = {t: i for i, t in enumerate(stp_tokens)}
uniad_lookup = {t: i for i, t in enumerate(uniad_tokens)}

stp_order = [stp_lookup[t] for t in vad_tokens]
uniad_order = [uniad_lookup[t] for t in vad_tokens]

stp_pred = stp_pred_raw[stp_order]
stp_gt = stp_gt_raw[stp_order]
uniad_pred = uniad_pred[uniad_order]

# Use VAD GT as common reference
common_gt = vad_gt

model_predictions = {
    "VAD-Tiny": vad_pred,
    "UniAD": uniad_pred,
    "ST-P3": stp_pred
}

token_to_index = {t: i for i, t in enumerate(vad_tokens)}

# Load selected scenario candidates
scenarios = pd.read_csv(
    os.path.join(OUT, "scenario_candidate_samples.csv")
)

colors = {
    "Ground truth": "black",
    "VAD-Tiny": "tab:blue",
    "UniAD": "tab:orange",
    "ST-P3": "tab:red"
}

legend_handles = [
    Line2D([0], [0], color=colors["Ground truth"], marker="o",
           linewidth=2, label="Ground truth"),
    Line2D([0], [0], color=colors["VAD-Tiny"], marker="o",
           linewidth=1.7, label="VAD-Tiny"),
    Line2D([0], [0], color=colors["UniAD"], marker="o",
           linewidth=1.7, label="UniAD"),
    Line2D([0], [0], color=colors["ST-P3"], marker="o",
           linewidth=1.7, label="ST-P3")
]

scenario_files = {
    "Straight-driving candidate":
        "scenario_straight_comparisons.png",
    "Turning candidate":
        "scenario_turning_comparisons.png",
    "Lateral-shift candidate":
        "scenario_lateral_shift_comparisons.png"
}

for category, filename in scenario_files.items():

    subset = scenarios[
        scenarios["scenario_candidate"] == category
    ].head(10)

    if subset.empty:
        print("No samples found for:", category)
        continue

    fig, axes = plt.subplots(
        2, 5, figsize=(20, 9)
    )
    axes = axes.flatten()

    for ax, (_, row) in zip(axes, subset.iterrows()):

        token = str(row["token"])

        if token not in token_to_index:
            ax.set_visible(False)
            continue

        i = token_to_index[token]

        # Ground truth
        gt = common_gt[i]

        ax.plot(
            np.r_[0, gt[:, 0]],
            np.r_[0, gt[:, 1]],
            color=colors["Ground truth"],
            marker="o",
            linewidth=2.5
        )

        # Model predictions
        for name, predictions in model_predictions.items():
            pred = predictions[i]

            ax.plot(
                np.r_[0, pred[:, 0]],
                np.r_[0, pred[:, 1]],
                color=colors[name],
                marker="o",
                linewidth=1.6
            )

        ax.set_title(
            f"Frame {int(row['frame_idx'])}\n"
            f"Token: {token[:8]}",
            fontsize=9
        )

        ax.set_xlabel("Lateral x (m)", fontsize=8)
        ax.set_ylabel("Forward y (m)", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.axis("equal")
        ax.tick_params(labelsize=7)

    for ax in axes[len(subset):]:
        ax.set_visible(False)

    fig.suptitle(
        category + " - Three-model trajectory comparison",
        fontsize=15
    )

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.015)
    )

    fig.tight_layout(rect=[0, 0.06, 1, 0.94])

    path = os.path.join(OUT, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path)

print("\nScenario comparison figures generated.")
