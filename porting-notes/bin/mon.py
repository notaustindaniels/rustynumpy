#!/usr/bin/env python3
"""mon.py: print one line per new result of the porting workflows; remembers across restarts what it has printed."""
import glob, json, os, sys, time
S = '/tmp/claude-0/s/451962231063/scratchpad'
SEEN = f'{S}/mon.seen'
seen = set(open(SEEN).read().split('\n')) if os.path.exists(SEEN) else None
out = open(SEEN, 'a')
def text(n, v):
    if not isinstance(v, dict): return f'{n}: NO RESULT'
    if isinstance(v.get('merged'), bool): return f"{n} " + ('merged' if v['merged'] else 'NOT MERGED: ' + '; '.join(map(str, v.get('problems') or []))[:300])
    if n.startswith('merge'): return f"{n}: merged {v.get('merged')}" + (f" FAILED {json.dumps(v['failed'])[:500]}" if v.get('failed') else '')
    if v.get('verdict') == 'needs_rework': return f'{n} NEEDS REWORK'
    if 'verdict' in v: return ''   # a merge follows
    return f'{n} written'
while True:
    for p in glob.glob('/root/.claude/projects/-home-user-rustynumpy/*/subagents/workflows/*/journal.jsonl'):
        lab = {}
        for i, l in enumerate(open(p)):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get('type') == 'started': lab[r['agentId']] = r.get('label', '')
            elif r.get('type') == 'result':
                k = f'{os.path.basename(os.path.dirname(p))}:{i}'
                if seen is not None and k in seen: continue
                out.write(k + '\n'); out.flush()
                if seen is not None:
                    seen.add(k)
                    t = text(lab.get(r.get('agentId'), '?'), r.get('result'))
                    if t: print(t, flush=True)
    if seen is None: seen = set(open(SEEN).read().split('\n'))
    time.sleep(20)
