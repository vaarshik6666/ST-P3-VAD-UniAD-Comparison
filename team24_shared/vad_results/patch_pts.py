import re
p = '/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/ngunabal/VAD/projects/configs/VAD/VAD_tiny_stage_2_bgr.py'
s = open(p).read()
removed = 0
for name in ('LoadPointsFromFile', 'LoadPointsFromMultiSweeps'):
    for q in ("'", '"'):
        key = "dict(type=%s%s%s" % (q, name, q)
        while True:
            i = s.find(key)
            if i < 0:
                break
            depth = 0
            j = i
            while True:
                c = s[j]
                if c == '(':
                    depth += 1
                elif c == ')':
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            end = j + 1
            m = re.match(r"\s*,", s[end:])
            if m:
                end += m.end()
            s = s[:i] + s[end:]
            removed += 1
open(p, 'w').write(s)
print('removed point-loading steps:', removed)
