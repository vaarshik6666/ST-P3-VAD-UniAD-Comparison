"""Model-only latency benchmark for ST-P3 (batch size 1, one GPU).

Timed: the model forward pass (perception + prediction heads) plus the planning step
(argmax of the predicted segmentation, occupancy, model.planning), as in evaluate.py.
NOT timed: data loading, moving the batch to the GPU, label preparation, metrics, saving.
Inputs are loaded onto the GPU once, then reused. Every timed call is bracketed by
torch.cuda.synchronize(), after warm-up iterations.

Run from the ST-P3 repo root:  python benchmark_stp3.py --checkpoint CKPT --dataroot DATA
"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
import torch.utils.data
from nuscenes.nuscenes import NuScenes
from stp3.datas.NuscenesData import FuturePredictionDataset
from stp3.trainer import TrainingModule
from stp3.utils.network import preprocess_batch


def summ(ms):
    x = np.asarray(ms, dtype=np.float64)
    return {'mean_ms': float(x.mean()), 'median_ms': float(np.median(x)), 'p95_ms': float(np.percentile(x, 95)),
            'std_ms': float(x.std()), 'min_ms': float(x.min()), 'max_ms': float(x.max()),
            'fps_from_mean': float(1000.0 / x.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--dataroot', required=True)
    ap.add_argument('--version', default=None, help="e.g. mini; default uses the checkpoint's config (trainval)")
    ap.add_argument('--n-samples', type=int, default=60, help='distinct samples, spread evenly over the split')
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    device = torch.device('cuda:0')
    trainer = TrainingModule.load_from_checkpoint(a.checkpoint, strict=True)
    trainer.eval()
    trainer.to(device)
    model = trainer.model
    cfg = model.cfg
    cfg.GPUS = "[0]"
    cfg.BATCHSIZE = 1
    cfg.LIFT.GT_DEPTH = False
    cfg.DATASET.DATAROOT = a.dataroot
    cfg.DATASET.MAP_FOLDER = a.dataroot
    if a.version:
        cfg.DATASET.VERSION = a.version
    nusc = NuScenes(version='v1.0-{}'.format(cfg.DATASET.VERSION), dataroot=a.dataroot, verbose=False)
    valdata = FuturePredictionDataset(nusc, 1, cfg)
    idx = sorted(set(int(i) for i in np.linspace(0, len(valdata) - 1, min(a.n_samples, len(valdata)))))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(valdata, idx), batch_size=1, shuffle=False,
                                         num_workers=cfg.N_WORKERS, pin_memory=True)
    items = []
    for batch in loader:
        preprocess_batch(batch, device)
        labels = trainer.prepare_future_labels(batch)
        items.append(dict(image=batch['image'], intrinsics=batch['intrinsics'], extrinsics=batch['extrinsics'],
                          future_egomotion=batch['future_egomotion'], command=batch['command'],
                          trajs=batch['sample_trajectory'], target_points=batch['target_point'],
                          gt_traj=labels['gt_trajectory']))
    print('preloaded', len(items), 'samples on the GPU')

    n_present = model.receptive_field
    ped_enabled = cfg.SEMANTIC_SEG.PEDESTRIAN.ENABLED

    def infer(it):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(it['image'], it['intrinsics'], it['extrinsics'], it['future_egomotion'])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            seg = torch.argmax(out['segmentation'].detach(), dim=2, keepdim=True)
            ped = torch.argmax(out['pedestrian'].detach(), dim=2, keepdim=True) if ped_enabled else torch.zeros_like(seg)
            occ = torch.logical_or(seg, ped)
            model.planning(cam_front=out['cam_front'].detach(), trajs=it['trajs'][:, :, 1:],
                           gt_trajs=it['gt_traj'][:, 1:], cost_volume=out['costvolume'][:, n_present:].detach(),
                           semantic_pred=occ[:, n_present:].squeeze(2), hd_map=out['hdmap'].detach(),
                           commands=it['command'], target_points=it['target_points'])
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3

    for k in range(a.warmup):
        infer(items[k % len(items)])
    rows = [infer(items[k % len(items)]) for k in range(a.iters)]
    fwd, plan, total = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]

    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
    except Exception:
        commit = 'unknown'
    res = {
        'model': 'ST-P3', 'commit': commit, 'checkpoint': a.checkpoint, 'dataset_version': 'v1.0-' + cfg.DATASET.VERSION,
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'cudnn_benchmark': bool(torch.backends.cudnn.benchmark), 'batch_size': 1, 'precision': 'fp32',
        'params_millions': sum(p.numel() for p in model.parameters()) / 1e6,
        'n_distinct_samples': len(items), 'warmup_iters': a.warmup, 'timed_iters': a.iters,
        'timed': 'model forward + planning step; data loading, host-to-GPU copy, labels and metrics excluded',
        'summary_total': summ(total), 'summary_forward': summ(fwd), 'summary_planning': summ(plan),
        'per_iter_total_ms': total, 'per_iter_forward_ms': fwd, 'per_iter_planning_ms': plan,
    }
    json.dump(res, open(a.out, 'w'), indent=1)
    for name, v in (('total', total), ('forward', fwd), ('planning', plan)):
        s = summ(v)
        print('%-9s mean %.1f ms | median %.1f ms | p95 %.1f ms | FPS %.2f' % (name, s['mean_ms'], s['median_ms'], s['p95_ms'], s['fps_from_mean']))
    print('GPU:', res['gpu'], '| saved', a.out)


if __name__ == '__main__':
    main()
