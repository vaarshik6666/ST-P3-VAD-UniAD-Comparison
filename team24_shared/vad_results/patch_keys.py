import re
p = '/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/ngunabal/VAD/projects/configs/VAD/VAD_tiny_stage_2_bgr.py'
s = open(p).read()
n = 0
for pat in (r"'points'\s*,\s*", r"\"points\"\s*,\s*", r",\s*'points'", r",\s*\"points\"", r"'points'", r"\"points\""):
    s, k = re.subn(pat, '', s)
    n += k
open(p, 'w').write(s)
print('removed points keys:', n)
