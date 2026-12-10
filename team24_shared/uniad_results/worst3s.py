import sys, mmcv, numpy as np
from collections import Counter
out = mmcv.load(sys.argv[1])
br = out['bbox_results']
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
r0 = br[0]
print('KEYS', list(r0.keys()))
for k in ('planning_traj', 'planning_traj_gt', 'command'):
    print('SHAPE', k, np_(r0[k]).shape if k in r0 else 'MISSING')
toks, rows = [], []
for r in br:
    i = info[r['token']]
    if i['frame_idx'] < 2 or n[i['scene_token']] - 1 - i['frame_idx'] < 6:
        continue
    p = np_(r['planning_traj']); g = np_(r['planning_traj_gt'])
    p = p.reshape(-1, p.shape[-1])[:6, :2]
    g = g.reshape(-1, g.shape[-1])[:6, :2]
    c = np_(r['command']).reshape(-1)
    cmd = int(c[0]) if c.size == 1 else int(c.argmax())
    toks.append(r['token'])
    rows.append((i['scene_token'][:6], i['frame_idx'], cmd, p, g))
P = np.stack([x[3] for x in rows]); G = np.stack([x[4] for x in rows])
N = len(rows)
err = np.linalg.norm(P - G, axis=-1)
print('N frames', N)
print('CHECK mean L2 per step', np.round(err.mean(0), 4).tolist())
print('EXPECT              ', [0.2622, 0.3861, 0.5602, 0.8076, 1.1319, 1.5310])
pd_ = np.linalg.norm(P[:, 5], axis=-1); gd = np.linalg.norm(G[:, 5], axis=-1); e3 = err[:, 5]
print('WORST 15 by 3s error: scene frame cmd pred_dist gt_dist err (m)')
for j in np.argsort(-e3)[:15]:
    print(rows[j][0], rows[j][1], rows[j][2], round(pd_[j], 2), round(gd[j], 2), round(e3[j], 2))
print('share of frames with gt_dist<3m (stopped/crawling):', round(float((gd < 3).mean()), 3))
k = int(np.ceil(0.05 * N)); top = np.argsort(-e3)[:k]
print('worst 5%% (%d frames): share gt_dist<3m = %.3f ; share pred overshoots gt by >2m = %.3f' % (k, float((gd[top] < 3).mean()), float((pd_[top] > gd[top] + 2).mean())))
print('BUCKETS by gt_dist: count, mean 3s err, share of total 3s error, mean(pred_dist-gt_dist)')
for lo, hi in [(0, 1), (1, 3), (3, 10), (10, 20), (20, 1e9)]:
    m = (gd >= lo) & (gd < hi)
    if m.sum():
        print(lo, hi, int(m.sum()), round(float(e3[m].mean()), 2), round(float(e3[m].sum() / e3.sum()), 3), round(float((pd_[m] - gd[m]).mean()), 2))
with open('../results/uniad_3s_cases.csv', 'w') as f:
    f.write('token,scene,frame_idx,command,pred_dist_3s,gt_dist_3s,err_3s\n')
    for j in range(N):
        f.write('%s,%s,%d,%d,%.3f,%.3f,%.3f\n' % (toks[j], rows[j][0], rows[j][1], rows[j][2], pd_[j], gd[j], e3[j]))
