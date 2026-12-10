import numpy as np, mmcv
B = "/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/ngunabal"
T = "/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/shared_data/TEAM24"

def f(x):
    return float(x.detach().cpu().item()) if hasattr(x, "item") else float(x)

res = mmcv.load(B + "/vad_out/vad_tiny_results.pkl")
if isinstance(res, dict):
    res = res.get("bbox_results", res)
d = mmcv.load(B + "/VAD/data/nuscenes/vad_nuscenes_infos_temporal_val.pkl")
infos = d["infos"] if isinstance(d, dict) else d
infos = sorted(infos, key=lambda e: e["timestamp"])
print("results", len(res), "infos", len(infos))
print("info keys:", sorted(infos[0].keys()))
assert len(res) == len(infos)

tok = np.array([i["token"] for i in infos])
valid = np.array([bool(f(r["metric_results"]["fut_valid_flag"])) for r in res])
pred = np.zeros((len(res), 6, 2)); gt = np.zeros((len(res), 6, 2))
cmd_mismatch = 0
for n, (r, info) in enumerate(zip(res, infos)):
    pb = r["pts_bbox"]
    idx = int(np.argmax(pb["ego_fut_cmd"].reshape(-1).cpu().numpy()))
    cmd_gt = int(np.argmax(np.asarray(info["gt_ego_fut_cmd"]).reshape(-1)))
    cmd_mismatch += int(idx != cmd_gt)
    pred[n] = np.cumsum(pb["ego_fut_preds"][idx].cpu().numpy(), axis=0)
    gt[n] = np.cumsum(np.asarray(info["gt_ego_fut_trajs"]), axis=0)
print("valid frames:", int(valid.sum()), " command mismatches:", cmd_mismatch)

err = np.linalg.norm(pred - gt, axis=-1)
def mr(key):
    return np.array([f(r["metric_results"][key]) for r in res])

print("\nCHECK on VAD-valid frames (builtin vs recomputed)")
for k in (1, 2, 3):
    b = mr("plan_L2_%ds" % k)
    at_t = err[:, 2 * k - 1]
    avg = err[:, :2 * k].mean(axis=1)
    print("%ds builtin %.4f | at-t %.4f | averaged %.4f | maxdiff vs at-t %.5f | vs averaged %.5f" % (
        k, b[valid].mean(), at_t[valid].mean(), avg[valid].mean(),
        np.abs(b[valid] - at_t[valid]).max(), np.abs(b[valid] - avg[valid]).max()))

common = set(str(t) for t in np.load(T + "/stp3_results/stp3_trainval_raw.npz", allow_pickle=True)["tokens"])
keep = np.array([t in common for t in tok])
print("\ncommon frames kept:", int(keep.sum()), " all valid:", bool(valid[keep].all()))
at = err[keep].mean(axis=0)
cu = np.cumsum(at) / np.arange(1, 7)
print("COMMON-4819 L2 at-t   1/2/3s:", [round(float(at[i]), 4) for i in (1, 3, 5)])
print("COMMON-4819 L2 avg-def 1/2/3s:", [round(float(cu[i]), 4) for i in (1, 3, 5)])
box = np.stack([mr("plan_obj_box_col_%ds" % k) for k in (1, 2, 3)], axis=1)
pt = np.stack([mr("plan_obj_col_%ds" % k) for k in (1, 2, 3)], axis=1)
print("COMMON-4819 box collision %% (builtin def) 1/2/3s:", [round(float(x) * 100, 3) for x in box[keep].mean(axis=0)])
print("COMMON-4819 point collision %% (builtin def) 1/2/3s:", [round(float(x) * 100, 4) for x in pt[keep].mean(axis=0)])
np.savez(B + "/vad_out/vad_tiny_traj.npz", tokens=tok[keep], pred=pred[keep], gt=gt[keep],
         box_col3=box[keep], pt_col3=pt[keep])
print("saved npz")
