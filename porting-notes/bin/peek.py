#!/usr/bin/env python3
"""peek.py <agent id or label part> [n] [--calls]: last texts (and calls) of a workflow agent."""
import json, glob, sys, os
key = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 6
calls = '--calls' in sys.argv
ids = {}
for p in glob.glob('/root/.claude/projects/-home-user-rustynumpy/*/subagents/workflows/*/journal.jsonl'):
    for l in open(p):
        r = json.loads(l)
        if r.get('type') == 'started': ids[r['agentId']] = (r['label'], os.path.dirname(p))
for a, (label, d) in ids.items():
    if key not in a and key not in label: continue
    out = []
    for l in open(f'{d}/agent-{a}.jsonl'):
        r = json.loads(l); m = r.get('message') or {}; c = m.get('content')
        if m.get('role') != 'assistant' or isinstance(c, str): continue
        for b in c or []:
            if b.get('type') == 'text': out.append('T ' + b['text'].replace('\n', ' ')[:600])
            elif b.get('type') == 'tool_use' and calls: out.append('C ' + json.dumps(b['input'])[:260])
    print(f'== {label} {a}: {len(out)}')
    for o in out[-n:]: print('  ', o)
