"""A value changes the size or the state of the array that it is being stored in."""

import warnings

import rustynumpy as np

warnings.simplefilter("ignore")


class Value:
    def __float__(self):
        change()
        return 7.0

    def __index__(self):
        change()
        return 7

    def __complex__(self):
        change()
        return 7j

    def __bool__(self):
        change()
        return True

    def __str__(self):
        change()
        return "7"

    def __bytes__(self):
        change()
        return b"7"

    __int__ = __index__


class Sequence:
    def __len__(self):
        change()
        return 3

    def __getitem__(self, i):
        change()
        if i > 2:
            raise IndexError
        return Value()


def by_less_memory():
    arrays[0].resize(0, refcheck=False)


def by_more_memory():
    arrays[0].resize(100_000, refcheck=False)


def by_checked_resizing():
    # The operation may be the only one that has the array.
    arrays.pop().resize(100_000)


def by_another_state():
    arrays[0].__setstate__(np.zeros(2, "i1").__reduce__()[2])


VALUES = Value, Sequence, lambda: [Value(), Value(), Value()], lambda: (Value(), Value())
STATEMENTS = """
    arrays[0][0] = v; arrays[0][-1] = v; arrays[0][...] = v; arrays[0][:3] = v; arrays[0][[0, 1, 2]] = v
    arrays[0][MASK] = v; arrays[0][1:4, None] = v; arrays[0].fill(v); arrays[0].flat[0] = v; arrays[0].flat[:3] = v
    arrays[0].flat = v; arrays[0].put([0, 1], v); np.put(arrays[0], [0], v); np.place(arrays[0], MASK, v)
    np.putmask(arrays[0], MASK, v); np.copyto(arrays[0][:3], v, casting="unsafe"); np.add.at(arrays[0], [0, 1, 2], v)
    arrays[0].setfield(v, arrays[0].dtype); arrays[0][0]["x"] = v; arrays[0][1][0] = v; arrays[0]["x"] = v
    arrays[0][["x", "y"]] = v; np.fill_diagonal(arrays[0].reshape(10, -1), v); arrays[0].searchsorted(v)
    arrays[0] + v; arrays[0] == v; arrays[0].real = v; np.nditer(arrays[0], [], ["readwrite"])[0][...] = v
    arrays[0].clip(v, v); np.where(MASK, arrays[0], v); np.insert(arrays[0], 1, v)
    arrays[0].take(v); arrays[0].repeat(v); arrays[0][v]; arrays[0][v:v]; arrays[0].reshape(v, -1); arrays[0].round(v)
    arrays[0].sum(axis=v); arrays[0].argpartition(v); arrays[0].partition(v); arrays[0].choose([v, v]); arrays[0].item(v)
"""
MASK = np.zeros(100, bool)
MASK[1:4] = True

is_armed = False


def change():
    global is_armed
    if is_armed:
        is_armed = False
        by()


count = 0
for by in by_less_memory, by_more_memory, by_checked_resizing, by_another_state:
    for dtype in "f8", "i4", "?", "c16", "f2", "S5", "U5", "T", ">f8", [("x", "f8"), ("y", "S20")], "O":
        for make in VALUES:
            for statement in STATEMENTS.replace("\n", ";").split(";"):
                if not statement.strip():
                    continue
                arrays = [np.zeros(100, dtype)]
                v = make()
                is_armed = True
                try:
                    exec(statement.strip())
                except (ArithmeticError, AttributeError, LookupError, RuntimeError, TypeError, ValueError):
                    pass
                count += not is_armed
assert count > 1000, count
print("ok")
