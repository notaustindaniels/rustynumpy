"""Check all scipy.signal tests in each of three independent runtimes.

Apply the same rotation before and after adding SciPy's extended fixtures.
Compare every ID and status, including changes between wheel installations.
"""

import csv
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys


def main(profile):
    assert sys.platform == "darwin" and sys.version_info[:3] == (3, 13, 18)
    assert profile in ("standard", "extended")
    output = Path("build/reports") / profile
    output.mkdir()
    names = ("left", "right", "port")
    entries = {}
    columns = []
    for trial in range(3):
        order = names[trial:] + names[:trial]
        for position, name in enumerate(order, 1):
            label = f"{trial + 1}-{position}-{name}"
            print("Starting", profile, label, flush=True)
            side = "port" if name == "port" else "reference"
            source = "left" if name == "port" else name
            result = output / label
            subprocess.run([
                sys.executable, "-P", "tools/downstream_tests.py", "run", "scipy",
                "--reference", "build/" + source, "--port", "build/port",
                "--group", "scipy.signal", "--which", side, "--output", result
            ], check=True, timeout=500)
            row = json.loads((result / side / "scipy.signal.json").read_bytes())
            assert row["attempts"] == 1 and row["implementation"] == side
            assert row["targets"] == ["scipy/signal"]
            env = row["environment"]
            assert env["isolated"] and env["packages"]["scipy"] == "1.18.1"
            assert env["packages"]["numpy"] == "2.5.3"
            assert ("numba" in {k.lower() for k in env["packages"]}) == (profile == "extended")
            assert len(row["tests"]) > 1000
            assert any("test_sepfir2d_strided_3[" in key for key in row["tests"])
            entries[trial, name] = row
            columns.append((label, trial, name))

    original = entries[0, 'left']
    for (trial, name), row in entries.items():
        for key in ['environment', 'targets', 'group']:
            assert row[key] == original[key]
        if name != 'port':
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
            if len(set(values)) > 1 or 'test_sepfir2d_strided_3' in ident:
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


if __name__ == "__main__":
    main(sys.argv[1])
