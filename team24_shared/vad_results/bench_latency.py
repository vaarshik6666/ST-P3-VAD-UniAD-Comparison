import sys, os, time, runpy
import numpy as np, torch
B = "/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/ngunabal"
sys.path.insert(0, B + "/VAD")
os.chdir(B + "/VAD")
from mmcv import Config
cfg_path = "projects/configs/VAD/VAD_tiny_stage_2_bgr.py"
fp16 = Config.fromfile(cfg_path).get("fp16")
from projects.mmdet3d_plugin.VAD import VAD
name = "forward_test" if hasattr(VAD, "forward_test") else "forward"
orig = getattr(VAD, name)
WARM, N = 50, 1000
times, cnt = [], [0]
def timed(self, *a, **k):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = orig(self, *a, **k)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) * 1000.0
    cnt[0] += 1
    if cnt[0] > WARM:
        times.append(dt)
    if len(times) >= N:
        raise SystemExit(0)
    return r
setattr(VAD, name, timed)
sys.argv = ["tools/test.py", cfg_path, "ckpts/VAD_tiny.pth", "--launcher", "none", "--eval", "bbox", "--tmpdir", "tmp_bench"]
try:
    runpy.run_path("tools/test.py", run_name="__main__")
except SystemExit:
    pass
t = np.array(times)
lines = []
if len(t) == 0:
    lines.append("NO TIMINGS RECORDED")
else:
    lines += [
        "VAD-Tiny model-only latency (patched method: %s)" % name,
        "GPU: %s | torch %s | CUDA %s | batch size 1" % (torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda),
        "config fp16 setting: %s (None means plain fp32)" % (fp16,),
        "warm-up samples skipped: %d | timed samples: %d" % (WARM, len(t)),
        "timing: torch.cuda.synchronize() before and after the model forward; excludes data loading, host-to-GPU copy and evaluation",
        "mean %.2f ms | median %.2f ms | p95 %.2f ms | std %.2f ms | min %.2f ms | max %.2f ms" % (t.mean(), np.median(t), np.percentile(t, 95), t.std(), t.min(), t.max()),
        "FPS (1000/mean) %.2f | FPS (1000/median) %.2f" % (1000.0 / t.mean(), 1000.0 / np.median(t)),
    ]
    np.savetxt(B + "/vad_out/vad_tiny_latency_samples.csv", t, fmt="%.3f", header="latency_ms")
txt = "\n".join(lines)
print("\n" + txt)
open(B + "/vad_out/vad_tiny_latency.txt", "w").write(txt + "\n")
