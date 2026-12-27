"""Exercise the comparison without requiring the external corpus."""

import gzip
import json

from replay_golden import compare_topic


def compare(tmp_path, expected, actual):
    def records(name, rows):
        path = tmp_path / name
        with gzip.open(path, "wt") as f:
            for row in rows:
                print(json.dumps(row), file=f)
        return path

    log = []
    result = compare_topic(
        records("expected.gz", expected),
        records("actual.gz", actual),
        lambda *args: log.append(args),
    )
    return result, log


def test_exact_inputs_and_mutations(tmp_path):
    a = {"op": "example", "args": [1], "bufs": [{"x": "AA=="}], "ok": 2}
    b = {"op": "example", "args": [2], "ok": 2}
    changed = dict(a, after={"0": {"x": "AQ=="}})
    result, log = compare(tmp_path, [a, b], [b, changed])
    assert result == {"match": 1, "different": 1}
    assert log[0][0:3] == (0, "different", "example")
    assert "after" in log[0][3]
    other = dict(a, bufs=[{"x": "AQ=="}])
    result, _ = compare(tmp_path, [a], [other])
    assert result == {"unmatched_input": 1, "unpaired_outputs": 1}


def test_kernel_rows_and_missing_outputs(tmp_path):
    a = {"kind": "stream", "words": [0, 1]}
    b = {"op": "thing", "args": [], "err": ["ValueError", "bad"]}
    result, log = compare(tmp_path, [a, a, b], [a])
    assert result == {"kernel_match": 1, "kernel_difference": 1, "unmatched_input": 1}
    assert [entry[0] for entry in log] == [1, 2]
