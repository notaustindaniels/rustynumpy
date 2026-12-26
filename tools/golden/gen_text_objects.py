"""Text files with object and datetime dtypes: what other packages of the port have to make
possible first."""

import datetime

from golden import *
import numpy as np
import textio

g = Golden("core", "text_objects", duplicates="skip")


def load(op, source, **kwargs):
    if isinstance(source, str):
        source = ("str", source)
    fn = textio.genfromtxt if "genfromtxt" in op else textio.loadtxt
    return g.case(op, fn, source, **kwargs)


def dt(*args):
    return np.dtype(*args)


# --- objects ------------------------------------------------------------------

O = dt("O")
load("object_loadtxt", "1.5,2.5\n3.0,4.0\n5.5,6.0", dtype=O, delimiter=",", max_rows=2)
for newline in ("\n", "\r", "\r\n"):
    data = [row.replace("\n", newline) for row in ['1,"2\n"\n', '3,"4\n', '1"\n']]
    load("object_loadtxt", ("lines", data), dtype=O, delimiter=",", quotechar='"')
load("object_loadtxt", ("lines", ["1\0,2\0,3\n", "4\0,5\0,6"]), dtype=O, delimiter=",")
for name in textio.CONVERTERS:
    if name in ("array", "array0"):
        continue
    for encoding in (None, "bytes"):
        load("object_loadtxt", "15 2\n30 4", dtype=O, converters=name, encoding=encoding)
        load("object_loadtxt", "15 2\n30 4", dtype=dt([("a", int), ("b", O)]), converters=[(1, name)], encoding=encoding)
        load("object_genfromtxt", "15 2\n30 4", dtype=O, converters=[(1, name)], encoding=encoding)
        load("object_genfromtxt", "15 2\n30 4", dtype=dt([("a", int), ("b", O)]), converters=[(1, name)], encoding=encoding)
        load("object_genfromtxt", "15 2\n30 4", dtype=None, converters=[(1, name)], encoding=encoding)
load("object_genfromtxt", "1", dtype=O)
load("object_genfromtxt", "string é \u20ac", dtype=O)
load("object_genfromtxt", "1 x\n2 y", dtype=O, usemask=True)
load("object_genfromtxt", "1 2\n3 4", dtype=dt([("nest", [("idx", int), ("code", O)])]))
load("object_genfromtxt", "1 2\n3 4", dtype=dt([("idx", int), ("code", O), ("nest", [])]))
load("object_genfromtxt", "1,,3\n4,5,", delimiter=",", dtype=dt("O,i4,O"), filling_values=[None, 7, "x"], usemask=True, missing_values="4")

# --- datetimes ----------------------------------------------------------------

TIMES = ["2012-03\n2012-03\n2013-01-15", "2001-01-01T12:00 NaT\n2002 2003-05-06T07:08:09.5", "1\n2", "x", "", "2012-02-30"]
for text in TIMES:
    for code in ("M8", "M8[D]", "M8[us]", ">M8[s]", "m8", "m8[s]", "M8[D],i4"):
        load("datetime_loadtxt", text, dtype=dt(code))
        load("datetime_loadtxt", text, dtype=dt(code), max_rows=1, ndmin=2)
        load("datetime_loadtxt", text, dtype=dt(code), converters="str")
        load("datetime_genfromtxt", text, dtype=dt(code))
        load("datetime_genfromtxt", text, dtype=dt(code), converters=[(0, "str")])

g.save()
