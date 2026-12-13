"""UniAD metrics under both L2/collision definitions on the common 4,819 frames.

Definition A (UniAD native): value at the single horizon t.
Definition B (ST-P3 / VAD): running mean of the per-step values from 0.5 s up to t.

Inputs (no GPU needed):
  results/uniad/planning_common4819.json   UniAD native per-step metrics (key subset_first2_dropped)
  results/uniad/uniad_traj_4819.csv        per-frame planned and ground-truth trajectories
Outputs (default generated_results/, override with COMPARISON_OUTPUT_DIR):
  uniad_definition_b_metrics.csv
"""
import csv, json, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("COMPARISON_RESULTS_DIR", ROOT / "results")).expanduser()
OUT = Path(os.environ.get("COMPARISON_OUTPUT_DIR", ROOT / "generated_results")).expanduser()
OUT.mkdir(parents=True, exist_ok=True)

native = json.load(open(RES / "uniad" / "planning_common4819.json"))["subset_first2_dropped"]
box_step = np.array(native["obj_box_col"]) * 100.0          # per-step box collision, percent
HORIZONS = {"1s": 1, "2s": 3, "3s": 5}                      # index of the 1.0 / 2.0 / 3.0 s waypoint

rows = list(csv.DictReader(open(RES / "uniad" / "uniad_traj_4819.csv")))
steps = [f"{h:.1f}s" for h in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)]
P = np.array([[[float(r[f"pred_{c}_{s}"]) for c in "xy"] for s in steps] for r in rows])
G = np.array([[[float(r[f"gt_{c}_{s}"]) for c in "xy"] for s in steps] for r in rows])
err = np.linalg.norm(P - G, axis=-1).mean(0)                 # mean L2 per step over frames
assert len(rows) == 4819, len(rows)

def defA(v, i): return float(v[i])
def defB(v, i): return float(v[: i + 1].mean())

out = OUT / "uniad_definition_b_metrics.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["metric", "definition", "1s", "2s", "3s"])
    w.writerow(["L2_m", "A_single_time"] + [f"{defA(err, i):.4f}" for i in HORIZONS.values()])
    w.writerow(["L2_m", "B_running_mean"] + [f"{defB(err, i):.4f}" for i in HORIZONS.values()])
    w.writerow(["box_collision_percent", "A_single_time"] + [f"{defA(box_step, i):.4f}" for i in HORIZONS.values()])
    w.writerow(["box_collision_percent", "B_running_mean"] + [f"{defB(box_step, i):.4f}" for i in HORIZONS.values()])
print(open(out).read())