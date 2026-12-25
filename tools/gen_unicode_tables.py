#!/usr/bin/env python3
"""Generate crates/rnp-text/src/unicode/tables.rs from CPython's Unicode data.

NumPy classifies and case-maps ``U`` and ``StringDType`` elements with
CPython's own database (``Py_UNICODE_ISALPHA`` and friends), so the tables must
be produced by the Python version the port is compared with.  Everything is
derived from the behaviour of ``str`` and ``unicodedata``; no downloaded data
files are involved.

Usage (with the reference interpreter)::

    /opt/rnp/ref/bin/python tools/gen_unicode_tables.py           # rewrite
    /opt/rnp/ref/bin/python tools/gen_unicode_tables.py --check   # verify only
"""

import argparse
import pathlib
import sys
import unicodedata

EXPECTED_PYTHON = (3, 13)
EXPECTED_UNIDATA = "15.1.0"

OUTPUT = (pathlib.Path(__file__).resolve().parent.parent
          / "crates" / "rnp-text" / "src" / "unicode" / "tables.rs")

MAX_CODE_POINT = 0x10FFFF

FLAGS = [
    # (name, documentation)
    ("ALPHA", "`Py_UNICODE_ISALPHA`: general category Ll, Lu, Lt, Lo or Lm."),
    ("DECIMAL", "`Py_UNICODE_ISDECIMAL`."),
    ("DIGIT", "`Py_UNICODE_ISDIGIT`."),
    ("NUMERIC", "`Py_UNICODE_ISNUMERIC`."),
    ("SPACE", "`Py_UNICODE_ISSPACE`."),
    ("LOWER", "`Py_UNICODE_ISLOWER`."),
    ("UPPER", "`Py_UNICODE_ISUPPER`."),
    ("TITLE", "`Py_UNICODE_ISTITLE`: general category Lt."),
    ("PRINTABLE", "`Py_UNICODE_ISPRINTABLE`."),
    ("CASED", "`_PyUnicode_IsCased`."),
    ("CASE_IGNORABLE", "`_PyUnicode_IsCaseIgnorable`."),
]

FINAL_SIGMA = "\N{GREEK SMALL LETTER FINAL SIGMA}"
CAPITAL_SIGMA = "\N{GREEK CAPITAL LETTER SIGMA}"


def code_point_flags(c):
    s = chr(c)
    # `istitle()` on one character is also true for upper case characters, so
    # the title case property has to come from the category.  CASED and
    # CASE_IGNORABLE are not exposed; they are observed through the context
    # rules of `str.title` and of the final sigma in `str.lower`.
    cased = (s + "a").title().endswith("a")
    after_letter = ("A" + s + CAPITAL_SIGMA).lower().endswith(FINAL_SIGMA)
    after_digit = ("1" + s + CAPITAL_SIGMA).lower().endswith(FINAL_SIGMA)
    values = [
        s.isalpha(),
        s.isdecimal(),
        s.isdigit(),
        s.isnumeric(),
        s.isspace(),
        s.islower(),
        s.isupper(),
        unicodedata.category(s) == "Lt",
        s.isprintable(),
        cased,
        after_letter and not after_digit,
    ]
    return sum(bool(v) << i for i, v in enumerate(values))


def dedup_blocks(values, shift):
    """Split *values* into blocks of ``1 << shift`` and share equal ones."""
    size = 1 << shift
    assert len(values) % size == 0
    seen = {}
    index = []
    for i in range(0, len(values), size):
        block = tuple(values[i:i + size])
        index.append(seen.setdefault(block, len(seen)))
    data = [v for block in seen for v in block]
    return index, data


def three_stage(values, leaf_shift, mid_shift):
    mid_index, leaf = dedup_blocks(values, leaf_shift)
    top, mid = dedup_blocks(mid_index, mid_shift)
    return top, mid, leaf


def fnv1a(data):
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def rust_type(values):
    top = max(values)
    if top < 1 << 8:
        return "u8"
    if top < 1 << 16:
        return "u16"
    return "u32"


def emit_array(out, doc, name, values, typ=None):
    typ = typ or rust_type(values)
    out.append(f"/// {doc}")
    out.append("#[rustfmt::skip]")
    out.append(f"pub(super) static {name}: [{typ}; {len(values)}] = [")
    line = "   "
    for v in values:
        item = f" {v},"
        if len(line) + len(item) > 100:
            out.append(line)
            line = "   "
        line += item
    out.append(line)
    out.append("];")
    out.append("")


def generate():
    flags = [code_point_flags(c) for c in range(MAX_CODE_POINT + 1)]

    # The most common combination is unassigned (0); keep it at record 0 so
    # that out-of-range code points can share it, as in CPython.
    combos = sorted(set(flags))
    assert combos[0] == 0
    combo_index = {v: i for i, v in enumerate(combos)}
    records = [combo_index[v] for v in flags]
    FLAG_LEAF, FLAG_MID = 4, 5
    ftop, fmid, fleaf = three_stage(records, FLAG_LEAF, FLAG_MID)

    # Case mappings: signed deltas for one-to-one mappings, and an index into
    # EXPANSIONS (offset by EXPANSION_BASE) for the one-to-many ones.
    EXPANSION_BASE = 1 << 24
    expansions = {}
    case_records = {}
    case_ids = []
    mapping_bytes = bytearray()
    last = 0
    for c in range(MAX_CODE_POINT + 1):
        s = chr(c)
        record = []
        for mapped in (s.upper(), s.lower(), s.title()):
            assert 1 <= len(mapped) <= 3
            if len(mapped) == 1:
                record.append(ord(mapped) - c)
            else:
                record.append(EXPANSION_BASE
                              + expansions.setdefault(mapped, len(expansions)))
            for ch in mapped:
                mapping_bytes += ord(ch).to_bytes(4, "little")
            mapping_bytes += b"\xff"
        case_ids.append(case_records.setdefault(tuple(record),
                                                len(case_records)))
        if case_ids[-1]:
            last = c
    assert next(iter(case_records)) == (0, 0, 0)
    CASE_LEAF, CASE_MID = 4, 5
    span = 1 << (CASE_LEAF + CASE_MID)
    limit = (last // span + 1) * span
    ctop, cmid, cleaf = three_stage(case_ids[:limit], CASE_LEAF, CASE_MID)

    flag_hash = fnv1a(b"".join(v.to_bytes(2, "little") for v in flags))
    case_hash = fnv1a(mapping_bytes)

    version = ".".join(map(str, sys.version_info[:2]))
    out = []
    out.append("//! Character property and case mapping tables.")
    out.append("//!")
    out.append("//! Generated by `tools/gen_unicode_tables.py` from Python "
               f"{version} (Unicode {unicodedata.unidata_version}).")
    out.append("//! Do not edit by hand.")
    out.append("")
    out.append("/// Version of the Unicode database the tables were built from.")
    out.append("pub const UNICODE_VERSION: &str = "
               f"\"{unicodedata.unidata_version}\";")
    out.append("")
    for i, (name, doc) in enumerate(FLAGS):
        out.append(f"/// {doc}")
        out.append(f"pub(super) const {name}: u16 = 1 << {i};")
    out.append("")
    out.append("pub(super) const FLAG_LEAF_SHIFT: u32 = %d;" % FLAG_LEAF)
    out.append("pub(super) const FLAG_MID_SHIFT: u32 = %d;" % FLAG_MID)
    emit_array(out, "Distinct flag combinations.", "FLAG_RECORDS", combos,
               "u16")
    emit_array(out, "Flag record of the first 256 code points.",
               "FLAG_LATIN1", records[:256])
    emit_array(out, "First stage of the flag lookup.", "FLAG_TOP", ftop)
    emit_array(out, "Second stage of the flag lookup.", "FLAG_MID", fmid)
    emit_array(out, "Third stage of the flag lookup.", "FLAG_LEAF", fleaf)
    out.append("pub(super) const CASE_LEAF_SHIFT: u32 = %d;" % CASE_LEAF)
    out.append("pub(super) const CASE_MID_SHIFT: u32 = %d;" % CASE_MID)
    out.append("/// Code points from here on have no case mappings.")
    out.append("pub(super) const CASE_LIMIT: u32 = 0x%X;" % limit)
    out.append("/// Case record entries at or above this value are "
               "`EXPANSIONS` indices, others are deltas.")
    out.append("pub(super) const EXPANSION_BASE: i32 = 0x%X;"
               % EXPANSION_BASE)
    emit_array(out, "First stage of the case mapping lookup.", "CASE_TOP",
               ctop)
    emit_array(out, "Second stage of the case mapping lookup.", "CASE_MID",
               cmid)
    emit_array(out, "Third stage of the case mapping lookup.", "CASE_LEAF",
               cleaf)
    out.append("/// `(upper, lower, title)` for each kind of case mapping.")
    out.append("#[rustfmt::skip]")
    out.append("pub(super) static CASE_RECORDS: [(i32, i32, i32); "
               f"{len(case_records)}] = [")
    line = "   "
    for r in case_records:
        item = f" ({r[0]}, {r[1]}, {r[2]}),"
        if len(line) + len(item) > 100:
            out.append(line)
            line = "   "
        line += item
    out.append(line)
    out.append("];")
    out.append("")
    out.append("/// One-to-many case mappings, padded with zeros.")
    out.append("#[rustfmt::skip]")
    out.append("pub(super) static EXPANSIONS: [[u32; 3]; "
               f"{len(expansions)}] = [")
    line = "   "
    for e in expansions:
        cps = [ord(ch) for ch in e] + [0] * (3 - len(e))
        item = " [" + ", ".join("0x%X" % c if c else "0" for c in cps) + "],"
        if len(line) + len(item) > 100:
            out.append(line)
            line = "   "
        line += item
    out.append(line)
    out.append("];")
    out.append("")
    out.append("/// FNV-1a hash of the flags of all code points, little "
               "endian `u16` each.")
    out.append("#[cfg(test)]")
    out.append("pub(super) const FLAG_HASH: u64 = 0x%016x;" % flag_hash)
    out.append("/// FNV-1a hash of the upper, lower and title mappings of "
               "all code points, each mapping")
    out.append("/// written as little endian `u32` code points and one 0xff "
               "byte.")
    out.append("#[cfg(test)]")
    out.append("pub(super) const CASE_HASH: u64 = 0x%016x;" % case_hash)
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="only verify that the checked-in file is current")
    parser.add_argument("--output", type=pathlib.Path, default=OUTPUT)
    args = parser.parse_args()

    if (sys.version_info[:2] != EXPECTED_PYTHON
            or unicodedata.unidata_version != EXPECTED_UNIDATA):
        sys.exit("error: run this with Python %d.%d (Unicode %s), not %s (%s)"
                 % (*EXPECTED_PYTHON, EXPECTED_UNIDATA,
                    sys.version.split()[0], unicodedata.unidata_version))

    text = generate()
    if args.check:
        if args.output.read_text(encoding="utf-8") != text:
            sys.exit(f"error: {args.output} is out of date")
        print(f"{args.output} is up to date")
        return
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
