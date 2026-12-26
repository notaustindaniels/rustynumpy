#!/usr/bin/env python3
"""report.py <label> [fields...]: the report of a finished workflow agent."""
import json, glob, os, sys
want, fields = sys.argv[1], sys.argv[2:] or ['summary', 'missing', 'late', 'shared_fixes', 'performance', 'verdict', 'fixed', 'remaining', 'api_changes', 'merged', 'failed', 'problems']
for p in sorted(glob.glob('/root/.claude/projects/-home-user-rustynumpy/*/subagents/workflows/*/journal.jsonl'), key=os.path.getmtime):
    lab = {}
    for l in open(p):
        r = json.loads(l)
        if r.get('type') == 'started': lab[r['agentId']] = r.get('label', '')
        elif r.get('type') == 'result' and want in lab.get(r['agentId'], '') and isinstance(r.get('result'), dict):
            print('=====', lab[r['agentId']])
            for k in fields:
                x = r['result'].get(k)
                if x in (None, [], ''): continue
                if isinstance(x, list): x = ''.join('\n  - ' + (y if isinstance(y, str) else json.dumps(y)) for y in x)
                print(f'{k}: {x}')
