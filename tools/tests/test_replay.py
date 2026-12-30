"""Exercise the comparison without requiring the external corpus."""

import gzip
import json

from replay_golden import compare_topic, markdown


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


def test_independent_outcome_indices(tmp_path):
    left = [{"outcomes": ["d d", "f f"]}, {"u": "abs", "r": [1, 0]}]
    reordered = [{"outcomes": ["f f", "d d"]}, {"u": "abs", "r": [0, 1]}]
    assert compare(tmp_path, left, reordered)[0] == {"kernel_match": 2}
    # Identical indices by themselves do not imply identical outcomes.
    changed = [reordered[0], left[1]]
    result, _ = compare(tmp_path, left, changed)
    assert result["kernel_difference"] == 1


def test_dtype_equivalence_classes(tmp_path):
    left = [{"spec": "i4", "class": 0}, {"spec": "i", "class": 0}]
    right = [{"spec": "i4", "class": 1}, {"spec": "i", "class": 1}]
    assert compare(tmp_path, left, right)[0] == {"kernel_match": 2}
    result, _ = compare(tmp_path, left, [left[0], {"spec": "i", "class": 1}])
    assert result["kernel_difference"] == 1


def test_counts_missing_kernel_rows_separately_from_changed_values(tmp_path):
    old = tmp_path / "a.gz"
    new = tmp_path / "b.gz"
    with gzip.open(old, "wt") as f:
        f.write('{"x":1}\n{"x":2}\n{"x":3}\n')
    with gzip.open(new, "wt") as f:
        f.write('{"x":2}\n{"x":4}\n')
    coverage = {}
    log = []
    counts = compare_topic(old, new, lambda *entry: log.append(entry), coverage)
    assert counts == {"kernel_match": 1, "kernel_difference": 2, "unpaired_outputs": 1}
    assert coverage["kernel_records"] == 3
    assert coverage["kernel_outputs"] == 2
    assert log == [
        (0, "kernel_difference", None, {"same_position": {"x": ["1", "2"]}}),
        (2, "kernel_difference", None, {}),
    ]


def test_summary_separates_excess_output_from_recorded_calls():
    text = markdown(
        {
            "count": 12,
            "topics": {"a": {}, "b": {}},
            "totals": {
                "match": 3,
                "different": 1,
                "kernel_match": 4,
                "kernel_difference": 2,
                "missing": 2,
                "unpaired_outputs": 5,
            },
            "runs": {"driver": {"returncode": 1}},
        }
    )
    assert "12 records in 2 files" in text and "1 of 1 drivers failed" in text
    assert "| Calls | 3 | 1 | 0 |" in text
    assert "| Kernel results | 4 | 2 |" in text
    assert "2 records lacked" in text and "5 unpaired" in text
