#!/usr/bin/env python3
"""debts.py [package...]: what the last report about each package leaves open."""
import json, glob, os, sys
want = sys.argv[1:]
last = {}
for p in sorted(glob.glob('/root/.claude/projects/-home-user-rustynumpy/*/subagents/workflows/*/journal.jsonl'), key=os.path.getmtime):
    lab = {}
    for l in open(p):
        r = json.loads(l)
        if r.get('type') == 'started': lab[r['agentId']] = r.get('label', '').removesuffix(' (2nd try)')
        elif r.get('type') == 'result' and isinstance(r.get('result'), dict):
            role, _, pid = lab.get(r['agentId'], '').partition(':')
            if role in ('build', 'review', 'rework', 'review2', 'repair'): last.setdefault(pid, {})[role] = r['result']
            elif role == 'merge':
                for x in pid.split('+'): last.setdefault(x, {})['merge'] = r['result']
for pid, roles in last.items():
    if want and pid not in want: continue
    print(f'## {pid} ({", ".join(roles)})')
    for role in ('build', 'review', 'rework', 'review2', 'repair', 'merge'):
        v = roles.get(role)
        if not v: continue
        for k in ('missing', 'late', 'failing_tests', 'remaining', 'problems'):
            if role == 'build' and k == 'missing' and 'review' in roles: continue
            for x in v.get(k) or []: print(f'- [{role} {k}] {x}')
