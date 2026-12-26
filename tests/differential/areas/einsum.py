"""einsum and einsum_path, with random subscripts.

The letters stand for axes of random lengths. Some operands have letters more than once,
an ellipsis, or axes of length 1 that are broadcast. The subscripts are given as strings or as
lists. Some are damaged. Without ``optimize`` sums are the same to the last bit, so all
numbers are allowed; with it BLAS may do the work, which needs whole numbers.
"""

import values as v
from areas.products import (
    CASTING,
    DTYPES,
    any_sign_of_zeros,
    array,
    common_type,
    some_use_blas,
    types_of_operands,
)

LETTERS = "abijkxAZ"
# np.einsum(a, [0, 1]) calls the letters by number: first the upper case ones.
NUMBERS = {letter: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz".index(letter) for letter in LETTERS}


class Equation:
    """Subscripts, and the shapes of operands that they fit."""

    def __init__(self, rng):
        letters = rng.sample(LETTERS, rng.randint(1, 5))
        lengths = {letter: rng.choice([1, 2, 2, 3, 3, 4]) for letter in letters}
        if rng.random() < 0.06:
            lengths[letters[0]] = 0
        self.broadcast = v.shape(rng, rng.randint(1, 2), 3) if rng.random() < 0.3 else ()
        self.terms, self.shapes = [], []
        for _ in range(rng.choice([1, 1, 1, 2, 2, 2, 2, 3, 3, 4])):
            term = [rng.choice(letters) for _ in range(rng.choice([0, 1, 1, 2, 2, 2, 3, 3]))]
            shape = [lengths[letter] for letter in term]
            if rng.random() < 0.06 and shape and 0 not in shape:
                # An axis that is broadcast. If a letter stands for axes of length 0 and 1,
                # NumPy makes a view of elements that do not exist.
                shape[rng.randrange(len(shape))] = 1
            if self.broadcast and rng.random() < 0.8:
                at = rng.randint(0, len(term))
                shape[at:at] = v.broadcastable(rng, self.broadcast)
                term.insert(at, "...")
            self.terms.append(term)
            self.shapes.append(tuple(shape))
        self.output = None
        self.shape = None
        if rng.random() < 0.65:
            used = sorted({letter for term in self.terms for letter in term} - {"..."})
            self.output = rng.sample(used, rng.randint(0, len(used)))
            self.shape = [lengths[letter] for letter in self.output]
            if any("..." in term for term in self.terms) and rng.random() < 0.95:
                at = rng.randint(0, len(self.output))
                self.shape[at:at] = self.broadcast
                self.output.insert(at, "...")

    def text(self, rng):
        text = ",".join("".join(term) for term in self.terms)
        if self.output is not None:
            text += "->" + "".join(self.output)
        if rng.random() < 0.05:
            text = text.replace(",", rng.choice([", ", " ,"])).replace("->", rng.choice([" -> ", "- >"]))
        if rng.random() < 0.08:
            at = rng.randint(0, len(text))
            wrong = rng.choice(["", "", ".", "..", ",", "-", ">", "->", "1", "é", "_", "a", "Z", "\0"])
            text = text[:at] + wrong + text[at + rng.randint(0, 1) :]
        return text

    def arguments(self, rng, arrays):
        """The first arguments: a string and the operands, or operands and lists."""
        if rng.random() < 0.7:
            text = self.text(rng)
            subscripts = repr(text)
            if rng.random() < 0.04 and text.isascii():
                subscripts = repr(text.encode())
            if rng.random() < 0.02:
                arrays = arrays[1:] if rng.random() < 0.5 else arrays + ["1"]
            return ", ".join([subscripts, *arrays])

        def as_list(term):
            items = ["..." if letter == "..." else str(NUMBERS[letter]) for letter in term]
            if rng.random() < 0.02:
                wrong = rng.choice(["52", "-1", "'a'", "1.0", "None", "...", "np.int8(3)", "True", "51"])
                items.insert(rng.randint(0, len(items)), wrong)
            text = ", ".join(items)
            return f"[{text}]" if rng.random() < 0.9 else f"({text},)" if text else "()"

        pairs = [part for pair in zip(arrays, map(as_list, self.terms)) for part in pair]
        if self.output is not None:
            pairs.append(as_list(self.output))
        return ", ".join(pairs)


def path(rng, count):
    """The value of `optimize`."""
    explicit = ["'einsum_path'"]
    left = count
    while left > 1:
        some = rng.sample(range(left), rng.randint(2, min(left, 3)))
        explicit.append(str(tuple(some)))
        left -= len(some) - 1
    if left == count == 1:
        explicit.append("(0,)")
    return rng.choice([
        "True", "True", "'greedy'", "'optimal'", "None", "False",
        "('greedy', 10)", "('optimal', 4)", "('greedy', 0.5)",
        f"[{', '.join(explicit)}]", f"[{', '.join(explicit)}]",
        rng.choice(["'other'", "[]", "1", "['einsum_path', (0, 1)]", "('greedy',)", "(1, 2)", "['einsum_path', (5, 1)]"]),
    ])  # fmt: skip


def case(rng):
    equation = Equation(rng)
    text = call(rng, equation)
    if any(0 in shape for shape in equation.shapes):
        # NumPy adds 0 to the first element of results without elements. That usually does
        # not change the memory, but for f2 it does.
        text = text.replace("f2", "f4")
    return any_sign_of_zeros(text) if "optimize" in text else text


def call(rng, equation):
    count = len(equation.terms)
    types = types_of_operands(rng, count)
    is_path = rng.random() < 0.08
    optimize = path(rng, count) if is_path or rng.random() < 0.3 else None
    may_fail = 0.06
    if optimize and "O" in types:
        # With `optimize` matmul does some of the work, in which objects must not fail: see
        # `gufunc` in products.py.
        types = [t if t in v.NUMBERS else "O" for t in types]
        may_fail = 0
    dtype = v.dtype(rng, v.NUMBERS + ["O"]) if rng.random() < 0.3 else repr(common_type(*types).str)
    options = v.keywords(
        rng,
        dtype=(0.12, dtype),
        order=(0.1, repr(rng.choice("CFKA"))),
        casting=(0.1, rng.choice(CASTING)),
    )
    exact = optimize not in (None, "False") and (some_use_blas(types) or "dtype" in options)
    arrays = [
        v.whole(rng, dtype, shape) if exact and dtype != "O" else array(rng, dtype, shape, wrong=may_fail)
        for dtype, shape in zip(types, equation.shapes)
    ]
    arrays = [v.subclass(rng, a, len(shape)) if rng.random() < 0.02 else a
              for a, shape in zip(arrays, equation.shapes)]  # fmt: skip
    arguments = equation.arguments(rng, arrays)
    if is_path:
        return f"np.einsum_path({arguments}, optimize={optimize})"
    if optimize is not None:
        options += f", optimize={optimize}"
    if equation.shape is not None and rng.random() < 0.15:
        shape = tuple(equation.shape)
        if rng.random() < 0.08:
            shape = shape[1:] or (2,)
        dtype = common_type(*types).str.lstrip("|") if rng.random() < 0.6 else rng.choice(["c16", "O", *DTYPES])
        out = v.whole(rng, "?" if dtype == "b1" else dtype, shape, 0.3)
        if rng.random() < 0.1:
            # Memory that the result shares with an operand.
            return f"a = np.array({arrays[0]})\nnp.einsum({equation.text(rng)!r}, {', '.join(['a'] + arrays[1:])}, out=a{options})"
        return f"out = {out}\nresult = np.einsum({arguments}, out=out{options})\nresult is out"
    return f"np.einsum({arguments}{options})"
