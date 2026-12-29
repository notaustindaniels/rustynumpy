"""Test the complete, unmodified installed matplotlib package nine times.

Use a cyclic Latin square on one runner. Each wheel installation and the
port start once in each position. Watch for changes within each install
as well as between the two NumPy wheels and across implementations.
"""

from collections import Counter
import csv
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys


def main(base, output, scratch):
    assert sys.platform == 'darwin' and sys.flags.isolated
    assert not ({'PYTHONPATH', 'PYTEST_ADDOPTS', 'PYTEST_PLUGINS', 'MPLBACKEND'} & os.environ.keys())
    runner = base / 'tools/downstream_tests.py'
    names = ('left', 'right', 'port')
    entries = {}
    columns = []
    for trial in range(3):
        order = names[trial:] + names[:trial]
        for position, name in enumerate(order, 1):
            label = f"{trial + 1}-{position}-{name}"
            print('Starting', label, flush=True)
            work = scratch / label
            work.mkdir()
            venv = base / 'build' / name
            exe = venv / 'bin/python'
            side = 'port' if name == 'port' else 'reference'
            env = os.environ | {'VIRTUAL_ENV': str(venv), 'PATH': str(venv / 'bin') + ':' + os.environ['PATH']}
            spec = "import sysconfig; print(sysconfig.get_path('platlib'))"
            site = Path(subprocess.check_output([exe, '-I', '-c', spec], text=True, env=env).strip())
            if name == 'port':
                env['PATH'] = str(site / '.dev-bin') + ':' + env['PATH']
            for key in ('HOME', 'TMPDIR', 'MPLCONFIGDIR', 'XDG_CACHE_HOME', 'XDG_CONFIG_HOME', 'HYPOTHESIS_STORAGE_DIRECTORY'):
                path = work / key.lower()
                path.mkdir()
                env[key] = str(path)
            env.update(TEMP=env['TMPDIR'], TMP=env['TMPDIR'])
            result = output / label
            log = output / (label + '.log')
            with log.open('xb') as stream:
                run = subprocess.run(
                    [exe, '-I', '-B', '-X', 'faulthandler', '-u', runner,
                     'run', 'matplotlib', '--installed', '--which', side, '--output', result],
                    cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=1900
                )
            if run.returncode:
                print(log.read_text(errors='replace')[-2600:])
                run.check_returncode()
            row = json.loads((result / side / 'matplotlib.all.json').read_bytes())
            assert row['attempts'] == 1 and row['implementation'] == side
            assert row['environment']['test_modules'] == 101
            assert row['environment']['isolated'] and row['environment']['mode'] == 'installed'
            assert row['environment']['packages']['matplotlib'] == '3.11.2'
            assert row['environment']['packages']['numpy'] == '2.5.3'
            assert row['environment']['python'].startswith('3.13.18 ')
            assert len(row['tests']) > 10000
            assert bool(row['numpy_record']) == (side == 'reference')
            counts = Counter(v[0] for v in row['tests'].values())
            assert not set(counts) - {'passed','skipped','failed','xfailed','xpassed'}
            print(label, counts, round(row['duration'], 2), flush=True)
            entries[trial, name] = row
            columns.append((label, trial, name))

    original = entries[0, 'left']
    for (trial, name), row in entries.items():
        for key in ['environment', 'targets', 'group']:
            assert row[key] == original[key]
        if name != 'port':
            assert row['numpy_record'] == original['numpy_record']
            assert row['numpy_sha256'] == original['numpy_sha256']
        else:
            assert row['numpy_sha256'] != original['numpy_sha256']
            assert row['numpy_sha256'] == entries[0, 'port']['numpy_sha256']

    all_ids = sorted(set().union(*(row['tests'] for row in entries.values())))
    summary = {'test_ids':len(all_ids), 'columns':columns, 'observations':{}, 'pairs':[]}
    with (output / 'all.tsv').open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['Test ID', *(label for label,_,_ in columns)])
        for ident in all_ids:
            def status(trial, name):
                return entries[trial, name]['tests'].get(ident, ['missing'])[0]

            values = [status(t,n) for _,t,n in columns]
            writer.writerow([ident,*values])
            if len(set(values)) > 1 or 'other_signal_before_sigint' in ident:
                groups = {name:[status(t,name) for t in range(3)] for name in names}
                summary['observations'][ident] = groups
                print('Observed', ident, groups)

    unequal = 0
    for t in range(3):
        for a,b in combinations(names, 2):
            left = entries[t,a]['tests']
            right = entries[t,b]['tests']
            changes = {}
            for ident in all_ids:
                x,y = left.get(ident,['missing'])[0],right.get(ident,['missing'])[0]
                if x != y:
                    changes[ident] = [x,y]
            print('Pair', t+1, a,b, len(changes), 'changes', flush=True)
            summary['pairs'].append([t+1,a,b,changes])
            unequal += int(bool(changes))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(len(entries), 'complete sessions,', len(all_ids), 'test IDs,', unequal, 'pairs with changes')
    if unequal:
        raise SystemExit('Observed changes in one or more pairs. See summary.json for every ID.')


if __name__ == '__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
