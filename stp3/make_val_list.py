import argparse
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

ap = argparse.ArgumentParser()
ap.add_argument('--dataroot', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()

CAMS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
nusc = NuScenes(version='v1.0-trainval', dataroot=a.dataroot, verbose=False)
val = set(create_splits_scenes()['val'])
files, n_scenes, n_samples = [], 0, 0
for scene in nusc.scene:
    if scene['name'] not in val:
        continue
    n_scenes += 1
    tok = scene['first_sample_token']
    while tok:
        s = nusc.get('sample', tok)
        n_samples += 1
        for cam in CAMS:
            files.append(nusc.get('sample_data', s['data'][cam])['filename'])
        tok = s['next']
open(a.out, 'w').write('\n'.join(files) + '\n')
print(f'val scenes: {n_scenes}, keyframes: {n_samples}, camera files: {len(files)} -> {a.out}')
