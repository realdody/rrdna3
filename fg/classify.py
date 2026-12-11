#!/usr/bin/env python3
# classify.py - list every mlfi shader that uses ANY FP8 wave-matrix operation (loads, stores,
# copies to/from FP8 by either operand, MulAcc FP8, Float8Cvt), using the same predicate as the
# rewriter's final check. Writes fp8_shaders.txt (hash name).
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rewrite_fg as R
r = json.load(open(os.path.join(HERE, 'survey.json')))
rows = []
for h, v in r.items():
    if not v.get('counts'):
        continue
    rw = R.Rewriter.__new__(R.Rewriter)
    rw.lines = open(os.path.join(HERE, 'll', h + '.ll'), encoding='utf-8').read().split('\n')
    try:
        rw.check()
    except R.Fail:
        rows.append((v['name'], h))
rows.sort()
open(os.path.join(HERE, 'fp8_shaders.txt'), 'w').write(''.join(f'{h} {n}\n' for n, h in rows))
print(f'{len(rows)} shaders use FP8 wave-matrix operations')
