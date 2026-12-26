"""Renames the package ``numpy`` inside NumPy's own Python files.

``vendor_numpy.py`` uses this for the package and ``numpy_tests.py`` for the test
suite, so that ``numpy/lib/_npyio_impl.py`` works as
``rustynumpy/lib/_npyio_impl.py`` and its tests test that.

Only *references* to the package change. The source is tokenised, so a reference
is recognised by what it is rather than by what it looks like:

======================================  ==========================================
``import numpy.linalg as la``           module names in ``import`` and ``from``
``numpy.ndarray``                       the name ``numpy`` in an expression
``@set_module('numpy.fft')``            a string that is one dotted name
``"ignore::numpy.exceptions.X"``        a dotted name inside a one-line string
``"module 'numpy' has no ..."``         a quoted module name inside such a string
``b"cnumpy.core.multiarray\\n..."``     the module names inside a pickle
``>>> import numpy as np``              the examples in documentation and their
                                        output
======================================  ==========================================

Everything else is text and stays as NumPy's authors wrote it: comments, the prose
of docstrings, URLs, ``NumPy``, environment variables, and the alias ``np``.

`Renamer.audit` collects what was decided about each string, for human review.
"""

import ast
import io
import pickletools
import re
import tokenize

UPSTREAM = "numpy"

# A dotted name that starts at the package. The look-behind keeps URLs
# (`//numpy.org`), paths (`/numpy.pc`), attributes and longer words out.
QUALIFIED = re.compile(r"(?<![\w/.\-])numpy(?=\.[A-Za-z_{])(?!\.(?:org|pc)\b)")
# A string that is nothing but a dotted name or an entry point (`numpy:sin`),
# possibly ending in the separator that code appends a name to.
DOTTED = re.compile(r"numpy(?!\.(?:org|pc)\b)(?:\.\w+)*(?:[.:][\w.:]*)?")
# A module name in an error message.
QUOTED = re.compile(r"(?<=\bmodule ')numpy(?=')")
# `python -m numpy.f2py`
OPTION = re.compile(r"(?<=^-m)numpy(?=\.)")
# Program text inside a string, and the references in it that the above miss.
PROGRAM = re.compile(r"(?:^|[\n;])[ \t]*(?:import|from)[ \t]+numpy\b")
STATEMENT = re.compile(
    r"(?<=\bimport )numpy\b(?![\-/])"
    r"|(?<=\bfrom )numpy\b(?![\-/])"
    r"|(?<![\w/.\-'\"])numpy(?=\.)(?!\.(?:org|pc)\b)"
)
LITERAL = re.compile(r"(?<=['\"])numpy(?=['\"])")
# A line of a doctest that Python executes.
PROMPT = re.compile(r"[ \t]*(?:>>>|\.\.\.)(?: |$)")
PICKLE = re.compile(rb"\x80[\x02-\x05]|c[\w.]+\n\w+\n")


class Renamer:
    """Renames ``numpy`` to `package`."""

    def __init__(self, package):
        if not package.isidentifier():
            raise ValueError(f"not a package name: {package!r}")
        self.package = package
        # (file, line, kind, before, after); after is None where nothing changed.
        self.audit = []

    # Python source ---------------------------------------------------------

    def source(self, text, filename="<string>", keep=()):
        """Returns Python source (or a stub file) with the package renamed.

        Nothing changes inside the pieces of source listed in `keep`, each of
        which has to occur.
        """
        if UPSTREAM not in text:
            return text
        protected = []
        for piece in keep:
            if piece not in text:
                raise ValueError(f"{filename}: nothing to keep, {piece!r} is not in it")
            protected += [found.span() for found in re.finditer(re.escape(piece), text)]
        lines = text.splitlines(keepends=True)
        starts = [0]
        for line in lines:
            starts.append(starts[-1] + len(line))

        def offset(row, column):
            return starts[row - 1] + column

        documentation, edits = self._syntax_tree(text, lines, offset)
        pickles = [(start, end) for start, end, _ in edits]
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        for token in _names(tokens):
            edits.append((offset(*token.start), offset(*token.end), self.package))
        for token in tokens:
            if token.type not in (tokenize.STRING, tokenize.FSTRING_MIDDLE):
                continue
            start, end = offset(*token.start), offset(*token.end)
            old = text[start:end]
            if UPSTREAM not in old or any(first <= start < last for first, last in pickles):
                continue
            new = self._string(old, start in documentation, token.type == tokenize.STRING)
            if new != old:
                edits.append((start, end, new))
            else:
                self._note(filename, token.start[0], old, None)

        pieces, position = [], 0
        for start, end, new in sorted(edits):
            assert start >= position, f"{filename}: overlapping edits"
            old, line = text[start:end], text.count("\n", 0, start) + 1
            if any(first <= start < last for first, last in protected):
                self._note(filename, line, old, None)
                continue
            self._note(filename, line, lines[line - 1].strip() if old == UPSTREAM else old, new)
            pieces += [text[position:start], new]
            position = end
        pieces.append(text[position:])
        return "".join(pieces)

    def _string(self, literal, is_documentation, complete):
        """Renames inside the source text of one string literal, or, if it is not
        `complete`, inside a piece of an f-string."""
        head, body, tail = "", literal, ""
        if complete:
            quote = re.match(r"[a-zA-Z]*(\"\"\"|'''|\"|')", literal)
            first, last = quote.end(), len(literal) - len(quote[1])
            head, body, tail = literal[:first], literal[first:last], literal[last:]
        if is_documentation or ("\n" in body and ">>>" in body):
            body = self.examples(body)
        elif PROGRAM.search(body):
            body = LITERAL.sub(self.package, self.statements(body))
        elif "\n" in body:
            pass  # prose
        elif DOTTED.fullmatch(body):
            body = self.package + body[len(UPSTREAM):]
        else:
            body = self.references(body)
        return head + body + tail

    def references(self, text):
        """Renames in text where any dotted name is a reference, such as an error
        message or the name of a class in the output of a program."""
        for pattern in (QUALIFIED, QUOTED, OPTION):
            text = pattern.sub(self.package, text)
        return text

    def statements(self, text):
        """Renames in program text, except for strings that are only the name: in
        examples these are data."""
        return STATEMENT.sub(self.package, self.references(text))

    def examples(self, text):
        """Renames in the examples of a docstring and in their expected output."""
        result, in_example = [], False
        for line in text.splitlines(keepends=True):
            if ">>>" in line or (in_example and PROMPT.match(line)):
                in_example = True
                line = self.statements(line)
            elif not line.strip():
                in_example = False
            elif in_example:
                line = self.references(line)
            result.append(line)
        return "".join(result)

    def _syntax_tree(self, text, lines, offset):
        """Finds what cannot be told from the tokens alone: the offsets of
        documentation strings, and edits ``(start, end, replacement)`` for bytes
        constants that are pickles."""
        documentation, pickles = set(), []

        def place(row, column):
            # Columns of the syntax tree count UTF-8 bytes.
            return offset(row, len(lines[row - 1].encode()[:column].decode()))

        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                documentation.add(place(node.lineno, node.col_offset))
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, bytes)
                and UPSTREAM.encode() in node.value
                and PICKLE.match(node.value)
            ):
                start = place(node.lineno, node.col_offset)
                end = place(node.end_lineno, node.end_col_offset)
                pickles.append((start, end, repr(self.pickle(node.value))))
        return documentation, pickles

    # Pickles ---------------------------------------------------------------

    def pickle(self, data):
        """Renames the modules that a pickle refers to. Newer pickles do that with
        ordinary strings, so every string that looks like it is taken for a module."""
        operations = list(pickletools.genops(data))
        ends = [position for _, _, position in operations[1:]] + [len(data)]
        pieces, frames, moved, size = [], [], {}, 0
        for (operation, argument, position), end in zip(operations, ends):
            piece = data[position:end]
            if operation.name == "FRAME":
                # Its length can only be corrected when all of it is known.
                frames.append((len(pieces), end, end + argument))
            elif operation.name == "GLOBAL":
                module, name = argument.split(" ")
                piece = f"c{self._module(module)}\n{name}\n".encode()
            elif isinstance(argument, str) and self._module(argument) != argument:
                piece = _pickled_string(operation.name, self._module(argument).encode())
            moved[position] = size
            pieces.append(piece)
            size += len(piece)
        moved[len(data)] = size
        for index, first, last in frames:
            pieces[index] = b"\x95" + (moved[last] - moved[first]).to_bytes(8, "little")
        return b"".join(pieces)

    def _module(self, name):
        if name == UPSTREAM or name.startswith(UPSTREAM + "."):
            return self.package + name[len(UPSTREAM):]
        return name

    def _note(self, filename, line, before, after):
        self.audit.append((filename, line, before, after))


def _pickled_string(operation, value):
    match operation:
        case "SHORT_BINUNICODE":
            return b"\x8c" + len(value).to_bytes(1, "little") + value
        case "BINUNICODE":
            return b"X" + len(value).to_bytes(4, "little") + value
        case "SHORT_BINSTRING":
            return b"U" + len(value).to_bytes(1, "little") + value
        case "STRING":
            return b"S'" + value + b"'\n"
        case "UNICODE":
            return b"V" + value + b"\n"
    raise ValueError(f"unexpected pickle operation {operation}")


def _names(tokens):
    """Yields each NAME token that refers to the package."""
    layout = (tokenize.COMMENT, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING)
    tokens = [token for token in tokens if token.type not in layout]
    # Which part of an import statement we are in, if any. What `from x import
    # numpy` binds is an attribute of x and has to keep its name.
    part, previous = None, ""
    for token, following in zip(tokens, tokens[1:]):
        starts_statement = previous in ("", ";", ":")
        if token.type == tokenize.NEWLINE or token.string == ";":
            part = None
        elif token.string in ("import", "from") and starts_statement:
            part = token.string
        elif token.string == "import" and part == "from":
            part = "names"
        elif token.type == tokenize.NAME and token.string == UPSTREAM and part != "names":
            is_keyword = following.string == "=" and previous in ("(", ",")
            if previous != "." and not is_keyword:
                yield token
        previous = "" if token.type == tokenize.NEWLINE else token.string
