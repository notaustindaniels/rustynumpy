#!/usr/bin/env python3
"""fuzz_groups.py [--skip KIND]... FILE...: join the differences saved by tools/fuzz/run.py --save, one shortest case per function and kind."""
import json,sys,collections
sys.path.insert(0,'/tmp/claude-0/s/451962231063/scratchpad/skel/tools/fuzz')
from run import short
args=sys.argv[1:]; skip=set(); files=[]; width=300
while args:
    a=args.pop(0)
    if a=='--skip': skip.add(args.pop(0))
    elif a=='--width': width=int(args.pop(0))
    else: files.append(a)
g=collections.defaultdict(list)
for f in files:
    for l in open(f):
        r=json.loads(l)
        for k in r['kinds']:
            if k not in skip: g[r['name'],k].append(r)
print(sum(map(len,g.values())),'differences,',len(g),'groups')
for (n,k),rs in sorted(g.items(),key=lambda x:(x[0][1],-len(x[1]))):
    r=min(rs,key=lambda r:len(r['case']))
    print(f"\n{n}: {k} ({len(rs)}x)\n  {r['case']}\n  NumPy: {short(r['numpy'],width)}\n  port:  {short(r['port'],width)}")
