#!/usr/bin/env python3
"""status.py [n]: what the workflows are doing, newest results first."""
import json, glob, os, sys, time
n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
for p in sorted(glob.glob('/root/.claude/projects/-home-user-rustynumpy/*/subagents/workflows/*/journal.jsonl'), key=os.path.getmtime):
    lab, done = {}, []
    start = {}
    for l in open(p):
        r = json.loads(l)
        if r.get('type') == 'started':
            lab[r['agentId']] = r['label']
        elif r.get('type') == 'result':
            name = lab.pop(r.get('agentId'), '?')
            v = r.get('result') or {}
            if not isinstance(v, dict): v = {}
            done.append(name + (':' + v['verdict'] if 'verdict' in v else '') + ((':merged' if v['merged'] else ':NOT MERGED') if 'merged' in v else ''))
    if not lab: continue
    d = os.path.dirname(p)
    def age(a):
        f = f'{d}/agent-{a}.jsonl'
        try:
            st = os.stat(f)
            first = json.loads(open(f).readline()).get('timestamp', '')
            return f"idle {int(time.time() - st.st_mtime)}s"
        except Exception: return '?'
    print(os.path.basename(d), f'finished {len(done)}:', ' '.join(done[-n:]))
    for a, l in lab.items(): print('   ', l, age(a), a)
