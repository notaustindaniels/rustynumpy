"""Compare ordinary ndarray.resize calls without changing the C probe."""
import dis
import inspect
import json
import sys

import numpy as np
import layout

def local():
    value = np.zeros(2, dtype="i")
    value[1] = 10
    value.resize(5)
    return value.tolist()

def aliased():
    value = np.zeros(2, dtype="i")
    value[1] = 10
    second = value
    value.resize(5)
    return second.tolist()

def temporary():
    return np.zeros(2, dtype="i").resize(5)

def call_method():
    value = np.zeros(2, dtype="i")
    value[1] = 10
    method = value.resize
    method(5)
    return value.tolist()

def outcome(function):
    try:
        return ["returned",function()]
    except Exception as exc:
        return [type(exc).__name__, str(exc)]

def inspect_var(function, name):
    index=function.__code__.co_varnames.index(name)
    print(function.__name__, name, "local", index, "of", function.__code__.co_nlocals,file=sys.stderr)
    for ins in dis.get_instructions(function):
        if ins.argval in (name,"resize") or name in ins.argrepr:
            print(ins.offset, ins.opname, ins.argrepr, file=sys.stderr)

inspect_var(layout.check, "grow")
inspect_var(local, "value")
print(json.dumps({f.__name__:outcome(f) for f in (local,aliased,temporary,call_method)}))
