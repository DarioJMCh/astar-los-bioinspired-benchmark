#!/usr/bin/env python3
"""Download the Moving AI benchmark sets used in the study (street, bg512, dao) from https://movingai.com/benchmarks/,
extract them into benchmark/data/, and check the SHA-256 of the 22 maps against maps_sha256.txt.
The maps are not redistributed in this repository. Usage: python3 fetch_maps.py"""
import hashlib, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'benchmark'))
import movingai
dest = os.path.join(ROOT, 'benchmark', 'data')
for which in ('street', 'bg512', 'dao'):
    movingai.download(which, dest)
bad = 0
for line in open(os.path.join(ROOT, 'maps_sha256.txt')):
    h, m = line.split()
    p = os.path.join(dest, 'maps', m)
    ok = os.path.exists(p) and hashlib.sha256(open(p, 'rb').read()).hexdigest() == h
    bad += not ok
    print(('OK   ' if ok else 'FAIL ') + m)
sys.exit(1 if bad else 0)
