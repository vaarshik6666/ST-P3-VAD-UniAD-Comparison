import sys, mmcv, numpy as np
from collections import Counter
from pyquaternion import Quaternion
out = mmcv.load(sys.argv[1]); br = out['bbox_results']
d = mmcv.load('data/infos/nuscenes_infos_temporal_val.pkl')
infos = d['infos'] if isinstance(d, dict) else d
info = {i['token']: i for i in infos}
n = Counter(i['scene_token'] for i in infos)
def np_(x):
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy().astype(float)
    if isinstance(x, (list, tuple)):
        return np.asarray([np_(y) for y in x], dtype=float)
    return np.asarray(x, dtype=float)
def T(tr, rot):
    m = np.eye(4); m[:3, :3] = Quaternion(rot).rotation_matrix; m[:3, 3] = tr; return m
def l2g(i):
    return T(i['ego2global_translation'], i['ego2global_rotation']) @ T(i['lidar2ego_translation'], i['lidar2ego_rotation'])
def ref(i):
    inv = np.linalg.inv(l2g(i)); cur = i; pts = []
    for _ in range(6):
        cur = info[cur['next']]
        pts.append((inv @ l2g(cur) @ np.array([0, 0, 0, 1.0]))[:2])
    return np.array(pts)
rows = []
for r in br:
    i = info[r['token']]
    if i['frame_idx'] < 2 or n[i['scene_token']] - 1 - i['frame_idx'] < 6:
        continue
    p = np_(r['planning_traj']); p = p.reshape(-1, p.shape[-1])[:6, :2]
    g = np_(r['planning_traj_gt']); g = g.reshape(-1, g.shape[-1])[:6, :2]
    c = np_(r['command']).reshape(-1); cmd = int(c[0]) if c.size == 1 else int(c.argmax())
    rows.append((r['token'], i['scene_token'], i['frame_idx'], cmd, p, g, ref(i)))
G = np.stack([x[5] for x in rows]); R = np.stack([x[6] for x in rows]); P = np.stack([x[4] for x in rows])
best = None
for swap in (False, True):
    for sx in (1, -1):
        for sy in (1, -1):
            X = (G[:, :, ::-1] if swap else G) * np.array([sx, sy])
            e = float(np.abs(X - R).mean())
            print('HYP swap=%s sx=%d sy=%d mean_abs_diff_m=%.4f' % (swap, sx, sy, e))
            if best is None or e < best[0]:
                best = (e, swap, sx, sy)
e, swap, sx, sy = best
print('BEST swap=%s sx=%d sy=%d mean_abs_diff_m=%.4f  (N=%d)' % (swap, sx, sy, e, len(rows)))
def conv(A):
    return (A[:, :, ::-1] if swap else A) * np.array([sx, sy])
Pc, Gc = conv(P), conv(G)
print('CHECK L2@3s after conversion', round(float(np.linalg.norm(Pc[:, 5] - Gc[:, 5], axis=-1).mean()), 4), 'expect 1.531')
hdr = ['token', 'scene_token', 'frame_idx', 'command']
for k in range(1, 7):
    hdr += ['pred_x_%.1fs' % (0.5 * k), 'pred_y_%.1fs' % (0.5 * k)]
for k in range(1, 7):
    hdr += ['gt_x_%.1fs' % (0.5 * k), 'gt_y_%.1fs' % (0.5 * k)]
with open(sys.argv[2], 'w') as f:
    f.write(','.join(hdr) + '\n')
    for j, x in enumerate(rows):
        vals = list(Pc[j].reshape(-1)) + list(Gc[j].reshape(-1))
        f.write('%s,%s,%d,%d,' % x[:4] + ','.join('%.4f' % v for v in vals) + '\n')
print('WROTE', sys.argv[2], len(rows))
