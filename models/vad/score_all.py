import json, os
import numpy as np

T = "/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/shared_data/TEAM24"
B = "/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/ngunabal"

def at_t(pred, gt):
    # per-step mean L2 error (m) over frames, steps 0.5..3.0 s
    return np.linalg.norm(pred - gt, axis=-1).mean(axis=0)

def cum(v):
    v = np.asarray(v, dtype=float)
    return np.cumsum(v) / np.arange(1, len(v) + 1)

def pick(v):
    return [v[1], v[3], v[5], (v[1] + v[3] + v[5]) / 3.0]

# results: name, n_frames, L2 at-t (6,), collision % at-t (6,) or None, collision % in ST-P3 def (4,) or None
results = []

d = np.load(T + "/stp3_results/stp3_trainval_raw.npz", allow_pickle=True)
common = [str(t) for t in d["tokens"]]
cs = set(common)
# ST-P3 collision (ST-P3 definition, 1/2/3 s/avg, %) comes from Vaarshik's own evaluator run
results.append(("ST-P3 (ours, 4819)", len(common), at_t(d["pred"], d["stp3_gt"]), None, [0.25, 0.60, 1.24, 0.70]))

j = json.load(open(T + "/uniad_results/planning_common4819.json"))["subset_first2_dropped"]
results.append(("UniAD (ours, 4819)", 4819, np.array(j["L2"]), np.array(j["obj_box_col"]) * 100, None))

vp = B + "/vad_out/vad_tiny_traj.npz"
if os.path.exists(vp):
    v = np.load(vp, allow_pickle=True)
    toks = [str(t) for t in v["tokens"]]
    keep = np.array([t in cs for t in toks])
    c3 = np.asarray(v["box_col3"], dtype=float)[keep].mean(axis=0) * 100
    col_stp3 = [c3[0], c3[1], c3[2], c3.mean()]
    results.append(("VAD-Tiny (ours, %d)" % keep.sum(), int(keep.sum()),
                    at_t(v["pred"][keep], v["gt"][keep]), None, col_stp3))

def f(x):
    return "     n/a" if x is None or np.isnan(x) else "%8.2f" % x

def table(title, stp3def):
    print("\n" + title)
    print("%-26s | %8s%8s%8s%8s | %8s%8s%8s%8s" % ("model", "L2 1s", "2s", "3s", "avg", "col 1s", "2s", "3s", "avg"))
    for name, n, l2, col, col_stp3 in results:
        a = pick(cum(l2) if stp3def else l2)
        if col is not None:
            c = pick(cum(col) if stp3def else col)
        elif stp3def and col_stp3 is not None:
            c = col_stp3
        else:
            c = [None] * 4
        print("%-26s | %s | %s" % (name, "".join(f(x) for x in a), "".join(f(x) for x in c)))

table("UniAD definition (error at each single time), nuScenes val, common 4819 frames", False)
table("ST-P3 definition (average from 0 s up to each time), nuScenes val, common 4819 frames", True)
print("\nL2 in m, collision in % (box). Collision for ST-P3 and UniAD comes from their own evaluators.")
