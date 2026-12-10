import sys, os, time, runpy
import numpy as np, torch
B = "/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/ngunabal"
sys.path.insert(0, B + "/VAD")
os.chdir(B + "/VAD")
from projects.mmdet3d_plugin.VAD import VAD
orig = VAD.forward_test
orig_metric = VAD.compute_planner_metric_stp3
WARM, N = 50, 1000
tot, met = [], []
cnt = [0]
mt = [0.0]
def timed_metric(self, *a, **k):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = orig_metric(self, *a, **k)
    torch.cuda.synchronize()
    mt[0] += (time.perf_counter() - t) * 1000.0
    return r
def timed(self, *a, **k):
    mt[0] = 0.0
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = orig(self, *a, **k)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) * 1000.0
    cnt[0] += 1
    if cnt[0] > WARM:
        tot.append(dt)
        met.append(mt[0])
    if len(tot) >= N:
        raise SystemExit(0)
    return r
VAD.forward_test = timed
VAD.compute_planner_metric_stp3 = timed_metric
sys.argv = ["tools/test.py", "projects/configs/VAD/VAD_tiny_stage_2_bgr.py", "ckpts/VAD_tiny.pth", "--launcher", "none", "--eval", "bbox", "--tmpdir", "tmp_bench2"]
try:
    runpy.run_path("tools/test.py", run_name="__main__")
except SystemExit:
    pass
T = np.array(tot); M = np.array(met); O = T - M
def st(a):
    return "mean %.2f ms | median %.2f ms | p95 %.2f ms | std %.2f | min %.2f | max %.2f" % (a.mean(), np.median(a), np.percentile(a, 95), a.std(), a.min(), a.max())
if len(T) == 0:
    lines = ["NO TIMINGS RECORDED"]
else:
    lines = [
        "VAD-Tiny latency split (forward_test patched)",
        "GPU: %s | torch %s | CUDA %s | batch size 1 | fp32" % (torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda),
        "warm-up skipped: %d | timed samples: %d | cuda-synchronized timers" % (WARM, len(T)),
        "forward_test total:            " + st(T),
        "planning-metric computation:   " + st(M) + " (called in %d of %d samples)" % ((M > 0).sum(), len(M)),
        "model-only = total - metric:   " + st(O),
        "FPS model-only (1000/mean) %.2f | (1000/median) %.2f" % (1000.0 / O.mean(), 1000.0 / np.median(O)),
    ]
    np.savetxt(B + "/vad_out/vad_tiny_latency_split_samples.csv", np.stack([T, M, O], axis=1), fmt="%.3f", delimiter=",", header="total_ms,metric_ms,model_only_ms", comments="")
txt = "\n".join(lines)
print("\n" + txt)
open(B + "/vad_out/vad_tiny_latency_split.txt", "w").write(txt + "\n")
