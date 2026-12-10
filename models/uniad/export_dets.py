import sys, os, gzip, mmcv, numpy as np
from collections import Counter
from mmcv import Config
out = mmcv.load(sys.argv[1]); br = out['bbox_results']
cfg = Config.fromfile('projects/configs/stage2_e2e/base_e2e.py')
names = list(cfg.class_names)
pcr = cfg.get('point_cloud_range', None)
thr = float(os.environ.get('COUNT_THR', 0.3))
minsc = float(os.environ.get('BOX_MIN_SCORE', 0.1))
d = mmcv.load('data/infos/nuscenes_infos_temporal_val.pkl')
infos = d['infos'] if isinstance(d, dict) else d
info = {i['token']: i for i in infos}
n = Counter(i['scene_token'] for i in infos)
V5 = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer']
V7 = V5 + ['motorcycle', 'bicycle']
def arr(x):
    if hasattr(x, 'tensor'):
        x = x.tensor
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy().astype(float)
    return np.asarray(x, dtype=float)
r0 = br[0]
for k in ('boxes_3d', 'scores_3d', 'labels_3d', 'track_ids', 'boxes_3d_det', 'scores_3d_det', 'labels_3d_det'):
    print('SHAPE', k, arr(r0[k]).shape if k in r0 else 'MISSING')
print('CLASSES', names, 'PCR', pcr)
cnt_rows = []
f = gzip.open(sys.argv[3], 'wt')
f.write('token,src,box_idx,label,class,score,x,y,z_bottom,dx,dy,dz,yaw,vx,vy,track_id\n')
for r in br:
    i = info[r['token']]
    if i['frame_idx'] < 2 or n[i['scene_token']] - 1 - i['frame_idx'] < 6:
        continue
    gn = np.array(i['gt_names']); ok = np.array(i['valid_flag']).astype(bool)
    gb = arr(i['gt_boxes'])
    if pcr is not None and gb.ndim == 2 and len(gb) == len(ok):
        ok &= (gb[:, 0] >= pcr[0]) & (gb[:, 0] <= pcr[3]) & (gb[:, 1] >= pcr[1]) & (gb[:, 1] <= pcr[4])
    gc = Counter(gn[ok].tolist())
    sc = arr(r['scores_3d']); lb = arr(r['labels_3d']).astype(int)
    pc = Counter(names[k] for k in lb[sc >= thr])
    row = [r['token'], i['scene_token'], str(i['frame_idx']),
           str(sum(gc[c] for c in V5)), str(sum(gc[c] for c in V7)),
           str(sum(pc[c] for c in V5)), str(sum(pc[c] for c in V7))]
    row += [str(gc[c]) for c in names] + [str(pc[c]) for c in names]
    cnt_rows.append(row)
    for src, kb, ks, kl in (('track', 'boxes_3d', 'scores_3d', 'labels_3d'), ('det', 'boxes_3d_det', 'scores_3d_det', 'labels_3d_det')):
        if kb not in r:
            continue
        b = arr(r[kb]); s = arr(r[ks]); l = arr(r[kl]).astype(int)
        tid = arr(r['track_ids']).astype(int) if (src == 'track' and 'track_ids' in r) else None
        for j in np.where(s >= minsc)[0]:
            v = b[j]
            vx, vy = (v[7], v[8]) if len(v) >= 9 else (float('nan'), float('nan'))
            t = tid[j] if (tid is not None and j < len(tid)) else ''
            f.write('%s,%s,%d,%d,%s,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%s\n' % (r['token'], src, j, l[j], names[l[j]], s[j], v[0], v[1], v[2], v[3], v[4], v[5], v[6], vx, vy, t))
f.close()
hdr = ['token', 'scene_token', 'frame_idx', 'gt_vehicles', 'gt_vehicles_incl_2w', 'pred_vehicles', 'pred_vehicles_incl_2w'] + ['gt_' + c for c in names] + ['pred_' + c for c in names]
open(sys.argv[2], 'w').write(','.join(hdr) + '\n' + '\n'.join(','.join(x) for x in cnt_rows) + '\n')
print('WROTE', len(cnt_rows), 'frames; mean gt vehicles %.1f; mean pred vehicles (score>=%.2f) %.1f' % (np.mean([int(x[3]) for x in cnt_rows]), thr, np.mean([int(x[5]) for x in cnt_rows])))
