import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("COMPARISON_RESULTS_DIR", str(REPO_ROOT / "results"))).expanduser().resolve()
RUN_OUTPUT = Path(os.environ.get("COMPARISON_OUTPUT_DIR", str(REPO_ROOT / "generated_results"))).expanduser().resolve()
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = RUN_OUTPUT
os.makedirs(OUT, exist_ok=True)

# Reported measurements. FPS is calculated as 1000 / mean latency.
rows = [
    {
        "model": "VAD-Tiny",
        "measurement": "Model forward",
        "mean_ms": 123.41,
        "median_ms": 121.46,
        "p95_ms": 144.65,
        "fps_mean": 1000 / 123.41,
        "timed_samples": 1000,
        "warmup_samples": 50,
        "gpu": "NVIDIA A40",
        "precision": "FP32",
        "scope": "forward_test; excludes data loading and host-to-GPU copy"
    },
    {
        "model": "UniAD",
        "measurement": "Model call",
        "mean_ms": 748.5854,
        "median_ms": 710.9176,
        "p95_ms": 944.4516,
        "fps_mean": 1000 / 748.5854,
        "timed_samples": 400,
        "warmup_samples": 20,
        "gpu": "NVIDIA A40",
        "precision": "As reported in benchmark environment",
        "scope": "mod(return_loss=False, rescale=True, **kw); excludes dataloader and scatter_kwargs"
    },
    {
        "model": "ST-P3",
        "measurement": "Forward pass",
        "mean_ms": 664.5,
        "median_ms": 665.0,
        "p95_ms": 667.1,
        "fps_mean": 1000 / 664.5,
        "timed_samples": 300,
        "warmup_samples": 20,
        "gpu": "NVIDIA A40",
        "precision": "FP32",
        "scope": "forward pass on preloaded GPU samples; excludes data loading and GPU transfer"
    },
    {
        "model": "ST-P3",
        "measurement": "Total (forward + planning)",
        "mean_ms": 690.8,
        "median_ms": 688.8,
        "p95_ms": 696.6,
        "fps_mean": 1000 / 690.8,
        "timed_samples": 300,
        "warmup_samples": 20,
        "gpu": "NVIDIA A40",
        "precision": "FP32",
        "scope": "forward pass plus planning; excludes data loading and GPU transfer"
    },
    {
        "model": "ST-P3",
        "measurement": "Planning only",
        "mean_ms": 26.3,
        "median_ms": 23.8,
        "p95_ms": 34.4,
        "fps_mean": 1000 / 26.3,
        "timed_samples": 300,
        "warmup_samples": 20,
        "gpu": "NVIDIA A40",
        "precision": "FP32",
        "scope": "planning component only; not a full-model FPS"
    }
]

csv_path = os.path.join(OUT, "latency_comparison.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# Main comparison: model-call/forward measurements only.
main = [r for r in rows if r["measurement"] in
        ("Model forward", "Model call", "Forward pass")]

fig, ax = plt.subplots(figsize=(9, 5.5))
labels = [r["model"] for r in main]
values = [r["mean_ms"] for r in main]
bars = ax.bar(labels, values)

ax.set_ylabel("Mean latency (ms)")
ax.set_title("Reported Model-Call Latency (A40, Batch Size 1)")
ax.grid(axis="y", alpha=0.25)

for bar, r in zip(bars, main):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f'{r["mean_ms"]:.1f} ms\n{r["fps_mean"]:.2f} FPS',
        ha="center", va="bottom", fontsize=9
    )

ax.set_ylim(0, max(values) * 1.22)
fig.tight_layout()
plot_path = os.path.join(OUT, "latency_comparison.png")
fig.savefig(plot_path, dpi=220)
plt.close(fig)

# Separate ST-P3 component breakdown.
stp3 = [r for r in rows if r["model"] == "ST-P3"]
fig, ax = plt.subplots(figsize=(8, 5))
labels = ["Forward pass", "Planning only", "Total"]
values = [664.5, 26.3, 690.8]
bars = ax.bar(labels, values)
ax.set_ylabel("Mean latency (ms)")
ax.set_title("ST-P3 Latency Breakdown")
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, value,
            f"{value:.1f} ms", ha="center", va="bottom")
ax.set_ylim(0, max(values) * 1.2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "stp3_latency_breakdown.png"), dpi=220)
plt.close(fig)

note = """TEAM 24: LATENCY AND FPS RESULTS

Hardware and batch:
- All three measurements are reported on an NVIDIA A40 at batch size 1.
- VAD-Tiny: FP32; 50 warmups and 1000 timed samples.
- UniAD: 20 warmups and 400 timed samples.
- ST-P3: FP32; 20 warmups and 300 timed samples.

Reported model-call measurements:
- VAD-Tiny: mean 123.41 ms; median 121.46 ms; p95 144.65 ms;
  reciprocal-mean FPS 8.10.
- UniAD: mean 748.59 ms; median 710.92 ms; p95 944.45 ms;
  reciprocal-mean FPS 1.34.
- ST-P3 forward pass: mean 664.50 ms; median 665.00 ms;
  p95 667.10 ms; reciprocal-mean FPS 1.50.
- ST-P3 total forward-plus-planning: mean 690.80 ms;
  median 688.80 ms; p95 696.60 ms; reciprocal-mean FPS 1.45.
- ST-P3 planning-only: mean 26.30 ms. This is a component timing,
  not a full-model FPS.

Timing scope:
- VAD-Tiny times forward_test with CUDA synchronization. Its reported
  scope excludes data loading and host-to-GPU copy.
- UniAD performs data loading and scatter_kwargs before starting its
  timer. It synchronizes CUDA before and after the model call:
  mod(return_loss=False, rescale=True, **kw). Thus the timer excludes
  dataloader and explicit scatter/input-distribution time, and measures
  the model call and processing inside that call.
- ST-P3 timing uses preloaded GPU samples. Forward-pass timing excludes
  data loading and GPU transfer. The reported total adds planning.

Interpretation and limitations:
- These are reported measurements, not a newly rerun, strictly
  standardized benchmark.
- The timing boundaries are similar at a broad model-call level but
  are not guaranteed to be identical across repositories.
- The number of timed samples differs.
- UniAD's precision should be confirmed from its benchmark configuration
  before describing all three as a verified FP32 comparison.
- FPS values are reciprocals of mean latency, not independently measured
  throughput under continuous batching.
- Do not describe these as end-to-end driving-system FPS.

Recommended poster wording:
"On an NVIDIA A40 at batch size 1, the reported model-call latency was
123.4 ms for VAD-Tiny, 748.6 ms for UniAD, and 664.5 ms for the ST-P3
forward pass. ST-P3's forward-plus-planning latency was 690.8 ms.
Measurements exclude data loading and are reported using each model's
benchmark implementation; timing boundaries are not fully identical."
"""
note_path = os.path.join(OUT, "LATENCY_METHODS_AND_RESULTS.txt")
with open(note_path, "w") as f:
    f.write(note)

print("Created:")
print(csv_path)
print(plot_path)
print(os.path.join(OUT, "stp3_latency_breakdown.png"))
print(note_path)
print("\nMain comparison:")
for r in main:
    print(f'{r["model"]}: {r["mean_ms"]:.2f} ms, {r["fps_mean"]:.2f} FPS')
