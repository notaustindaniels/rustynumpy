"""Which calls of ufuncs with StringDType operands belong to another module."""

from golden import Golden  # must come before numpy
import numpy as np


class Ufuncs(Golden):
    """Two StringDType operands with numbers that are not `int64` are found by a rule that
    belongs to the loops for the other strings. Such calls go to the golden file `late`, and here
    with `int64` numbers."""

    def __init__(self, late, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.late = late

    def case(self, op, fn, /, *args, **kwargs):
        def is_text(a):
            return isinstance(a, np.ndarray) and a.dtype.char == "T"

        if op == "_slice" and any(is_text(a) for a in args[1:]):
            return self.late.case("strings " + op, fn, *args, **kwargs)
        numbers = [i for i, a in enumerate(args) if np.asarray(a).dtype.kind in "iuf"]
        texts = len(args) - len(numbers)
        if op in ("multiply", "signature", "copyto", "astype") or texts > 1 and not all(is_text(a) for a in args[:texts] if a is not None):
            foreign = False
        else:
            foreign = texts > 1 and any(np.asarray(args[i]).dtype != "l" or type(args[i]) is int for i in numbers)
        # Floats are refused by the same rule, whatever the texts are.
        if foreign or any(np.asarray(args[i]).dtype.kind == "f" for i in numbers) and op.startswith("_"):
            self.late.case("strings " + op, fn, *args, **kwargs)
            args = [np.asarray(a).astype("l") if i in numbers else a for i, a in enumerate(args)]
        # NumPy reads the character after the end of an empty one.
        if op in ("_center", "_ljust", "_rjust") and is_text(args[2]) and "" in args[2].ravel().tolist():
            return
        super().case(op, fn, *args, **kwargs)
