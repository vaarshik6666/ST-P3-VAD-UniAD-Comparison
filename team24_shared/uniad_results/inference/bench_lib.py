import os, time, json, socket, subprocess
import numpy as np
import torch
from mmcv.parallel import scatter_kwargs


def _meta(data):
    try:
        m = data['img_metas'][0].data[0][0]
        return m.get('sample_idx'), m.get('scene_token')
    except Exception:
        return None, None


def _smi():
    try:
        q = 'name,driver_version,clocks.sm,clocks.max.sm,power.limit'
        return subprocess.check_output(['nvidia-smi', '--query-gpu=' + q, '--format=csv,noheader'], text=True).strip()
    except Exception as e:
        return str(e)


def run(model, data_loader, args):
    warmup = int(os.environ.get('BENCH_WARMUP', 20))
    n_time = int(os.environ.get('BENCH_FRAMES', 400))
    prefix = os.environ.get('BENCH_OUT', 'uniad_latency')
    mod = model.module
    mod.eval()
    dev = torch.cuda.current_device()
    rows = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i, data in enumerate(data_loader):
            if i >= warmup + n_time:
                break
            _, kw = scatter_kwargs((), data, [dev])
            kw = kw[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            mod(return_loss=False, rescale=True, **kw)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            tok, sc = _meta(data)
            rows.append((i, tok, sc, ms, int(i < warmup)))
    t = np.array([r[3] for r in rows if not r[4]])
    with open(prefix + '.csv', 'w') as f:
        f.write('idx,token,scene_token,ms,is_warmup\n')
        for r in rows:
            f.write('%d,%s,%s,%.3f,%d\n' % r)
    s = dict(model='UniAD 2.0 R101 base e2e', config=args.config, checkpoint=args.checkpoint,
             batch_size=1, warmup_frames=warmup, timed_frames=int(len(t)),
             mean_ms=float(t.mean()), median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)),
             std_ms=float(t.std()), min_ms=float(t.min()), max_ms=float(t.max()),
             fps_from_mean=1000.0 / float(t.mean()), fps_from_median=1000.0 / float(np.median(t)),
             peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
             gpu=torch.cuda.get_device_name(0), nvidia_smi=_smi(), torch=torch.__version__,
             cuda=torch.version.cuda, host=socket.gethostname(), slurm_job=os.environ.get('SLURM_JOB_ID'),
             dataloader_workers=data_loader.num_workers)
    json.dump(s, open(prefix + '.json', 'w'), indent=1)
    print('BENCH_SUMMARY ' + json.dumps(s))
