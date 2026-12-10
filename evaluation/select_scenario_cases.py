import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("COMPARISON_RESULTS_DIR", str(REPO_ROOT / "results"))).expanduser().resolve()
RUN_OUTPUT = Path(os.environ.get("COMPARISON_OUTPUT_DIR", str(REPO_ROOT / "generated_results"))).expanduser().resolve()
import numpy as np
import pandas as pd

OUT = RUN_OUTPUT
os.makedirs(OUT, exist_ok=True)

print("Loading trajectories...")

df = pd.read_csv(RESULTS / "uniad/uniad_traj_4819.csv")
errors = pd.read_csv(os.path.join(OUT, "failure_cases_all_models.csv"))

# Merge each model's 3-second error into the sample table.
err = errors.pivot(
    index="token",
    columns="model",
    values="error_3.0s_m"
).reset_index()

df = df.merge(err, on="token", how="left")

records = []

for _, row in df.iterrows():
    x = np.array([row[f"gt_x_{t:.1f}s"] for t in
                  [0.5, 1, 1.5, 2, 2.5, 3]], dtype=float)
    y = np.array([row[f"gt_y_{t:.1f}s"] for t in
                  [0.5, 1, 1.5, 2, 2.5, 3]], dtype=float)

    # Heading relative to the forward y-axis.
    heading = np.degrees(np.arctan2(x, y))

    final_lateral = x[-1]
    final_heading = heading[-1]
    max_heading = np.max(np.abs(heading))
    max_lateral = np.max(np.abs(x))

    records.append({
        "token": row["token"],
        "scene_token": row["scene_token"],
        "frame_idx": row["frame_idx"],
        "command": row["command"],
        "final_lateral_displacement_m": final_lateral,
        "final_heading_deg": final_heading,
        "max_abs_heading_deg": max_heading,
        "max_abs_lateral_m": max_lateral,
        "VAD_Tiny_3s_error_m": row["VAD-Tiny"],
        "UniAD_3s_error_m": row["UniAD"],
        "ST_P3_3s_error_m": row["ST-P3"]
    })

features = pd.DataFrame(records)

# -------------------------------------------------------
# Candidate classification using ground-truth geometry
# -------------------------------------------------------

turns = features[
    (features["max_abs_heading_deg"] >= 25) &
    (features["max_abs_lateral_m"] >= 1.0)
].copy()

# Lateral-shift candidates: meaningful lateral displacement,
# but the final direction is approximately parallel to forward.
lane_candidates = features[
    (features["final_lateral_displacement_m"].abs() >= 1.5) &
    (features["final_heading_deg"].abs() <= 12) &
    (features["max_abs_heading_deg"] < 25)
].copy()

straight = features[
    (features["final_lateral_displacement_m"].abs() <= 0.75) &
    (features["max_abs_heading_deg"] <= 10)
].copy()

# Rank candidates by how strongly they satisfy the geometry.
straight["selection_score"] = (
    straight["final_lateral_displacement_m"].abs() +
    straight["max_abs_heading_deg"] / 10
)

turns["selection_score"] = turns["max_abs_heading_deg"]

lane_candidates["selection_score"] = (
    lane_candidates["final_lateral_displacement_m"].abs()
)

# -------------------------------------------------------
# Select up to 10 examples from distinct scenes per class
# -------------------------------------------------------

def choose_examples(data, category, ascending=False):
    data = data.sort_values(
        "selection_score",
        ascending=ascending
    )

    # Avoid selecting multiple frames from the same scene.
    selected = data.drop_duplicates(
        subset=["scene_token"],
        keep="first"
    ).head(10).copy()

    selected.insert(0, "scenario_candidate", category)
    return selected

selected_straight = choose_examples(
    straight, "Straight-driving candidate", ascending=True
)

selected_turns = choose_examples(
    turns, "Turning candidate", ascending=False
)

selected_lane = choose_examples(
    lane_candidates, "Lateral-shift candidate", ascending=False
)

result = pd.concat(
    [selected_straight, selected_turns, selected_lane],
    ignore_index=True
)

output_file = os.path.join(OUT, "scenario_candidate_samples.csv")
result.to_csv(output_file, index=False)

# Save the full geometric classification for further review.
features.to_csv(
    os.path.join(OUT, "all_sample_trajectory_geometry.csv"),
    index=False
)

print("\nCANDIDATE COUNTS")
print("Straight:", len(straight))
print("Turning:", len(turns))
print("Lateral-shift:", len(lane_candidates))

print("\nSELECTED EXAMPLES")
print(
    result[
        [
            "scenario_candidate",
            "token",
            "scene_token",
            "frame_idx",
            "final_lateral_displacement_m",
            "final_heading_deg",
            "VAD_Tiny_3s_error_m",
            "UniAD_3s_error_m",
            "ST_P3_3s_error_m"
        ]
    ].round(3).to_string(index=False)
)

print("\nSaved:", output_file)
print("Saved: all_sample_trajectory_geometry.csv")
print("\nScenario candidate selection completed.")
