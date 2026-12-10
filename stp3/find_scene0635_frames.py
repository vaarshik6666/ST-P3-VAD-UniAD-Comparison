"""Find and copy the front-camera frames for ST-P3's worst scene (scene-0635).

Run on a Great Lakes login node from VAD_project (light: reads JSONs + the .npz only):
    module load python3.10-anaconda/2023.03
    cd /scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/VAD_project
    python3 find_scene0635_frames.py

Copies the 5 worst frames in scene-0635 by ST-P3 error, plus 2 context frames
(~5 s and ~2.5 s before the worst one), into dumps/scene-0635_frames/.
Then copy that folder to your Mac to view them, e.g.:
    scp -r <uniqname>@gl-login4.arc-ts.umich.edu:/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/VAD_project/dumps/scene-0635_frames ~/Documents/VAD/
"""
import json
import os
import shutil

import numpy as np

R = 'data/nuscenes/v1.0-trainval/'
samples = {s['token']: s for s in json.load(open(R + 'sample.json'))}
scenes = {s['token']: s for s in json.load(open(R + 'scene.json'))}
sample_data = json.load(open(R + 'sample_data.json'))

front = {}
for sd in sample_data:
    fn = sd.get('filename', '')
    # '__CAM_FRONT__' (not CAM_FRONT_LEFT/RIGHT) and keyframes only, so a sweep
    # entry never overwrites the keyframe entry for the same sample
    if '__CAM_FRONT__' in fn and sd.get('is_key_frame'):
        front[sd['sample_token']] = fn

d = np.load('dumps/stp3_trainval_raw.npz')
err = np.linalg.norm(d['pred'] - d['stp3_gt'], axis=-1).mean(1)

scene = next(s for s in scenes.values() if s['name'] == 'scene-0635')
scene_samples = set()
tok = scene['first_sample_token']
while tok:
    scene_samples.add(tok)
    tok = samples[tok]['next']

idx = [i for i, t in enumerate(d['tokens']) if str(t) in scene_samples]
idx = sorted(idx, key=lambda i: -err[i])
print('scene-0635 samples in dump:', len(idx))

out = 'dumps/scene-0635_frames'
os.makedirs(out, exist_ok=True)

def copy_frame(i, label):
    t = str(d['tokens'][i])
    src = os.path.join('data/nuscenes', front[t])
    dst = os.path.join(out, f'{label}_{t}.jpg')
    shutil.copy(src, dst)
    print(label, 'token', t, 'error', round(float(err[i]), 1), '->', dst)

for rank, i in enumerate(idx[:5], 1):
    copy_frame(i, f'{rank}_worst')
# context: frames ~5 s and ~2.5 s before the worst one (2 Hz, same scene)
worst = idx[0]
for back, label in ((10, 'context_minus5s'), (5, 'context_minus2p5s')):
    j = worst - back
    if j in idx:
        copy_frame(j, label)
print('done. folder:', out)
