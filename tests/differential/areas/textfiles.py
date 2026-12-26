"""Reading and writing of text: loadtxt, genfromtxt, savetxt, fromregex, fromstring, fromfile, tofile."""

import values as v

# What stands in a column of a table, by the kind of the column.
FIELDS = {
    "integer": ["0", "1", "-7", "12", "+3", "300", "-129", "70000", "2147483648", "99999999999999999999", "1.0", "1e2", "0x1F", "1_000", "", "5L"],
    "float": ["0", "1.5", "-2.25", "1e10", "-1E-5", ".5", "3.", "nan", "-inf", "Infinity", "1e400", "1e-400", "0x1p3", "1_0.0", "", "NaN(1)",
              "0.1", "123456789012345678901234567890", "1.7976931348623157e308", "2.5e", "1d3", "--1", "4.9e-324", "+.5e+1"],
    "complex": ["1+2j", "(1+2j)", "1.5", "-2j", "j", "1+j", "nan+infj", "1 + 2j", "1+2i", "(1", "1e3-2.5e1j", "+1j", "()", "(3)"],
    "text": ["a", "bc", "a b", "\u00e9", "\u65e5\u672c", "", "'q'", "x#y", "long text here", "1", "True", "\U0001f600", "a\0b"],
    "boolean": ["1", "0", "1", "True", "False", "true", "yes", "", "TRUE", "2"],
    "date": ["2020-01-02", "1970-01", "NaT", "2020-01-02T03:04", "x", "0", ""],
}  # fmt: skip
DTYPES = {
    "integer": ["int", "int", "'i1'", "'i2'", "'>i4'", "'u1'", "'u8'", "float", "float", "'?'", "object"],
    "float": ["float", "'f4'", "'f2'", "None", "'>f8'", "complex"],
    "complex": ["complex", "'c8'", "'>c16'"],
    "text": ["str", "'U3'", "'S2'", "'S'", "object", "'T'", "'>U4'", "'V3'", "bytes"],
    "boolean": ["bool", "'?'", "str", "int"],
    "date": ["'M8[D]'", "'M8'", "'M8[s]'", "'m8'", "'m8[s]'"],
}
DELIMITERS = [None, None, ",", ",", ",", ";", "\t", " ", "|"]
UNUSUAL_DELIMITERS = ["ab", "", "\n", "\u00e9"]
# What decides which package does the work: arrays, or something wrong.
LIKE = ["np.arange(2)", "np.zeros(2).view(Subclass)", "None", "5", "[1]"]


class Table:
    """Random text with rows and columns, and what is needed to read it."""

    def __init__(self, rng, genfromtxt=False):
        self.rng = rng
        self.genfromtxt = genfromtxt
        self.odd = rng.random() < 0.15
        self.kinds = [v.mostly(rng, ["integer", "float"], list(FIELDS), 0.3) for _ in range(rng.choice([1, 1, 2, 2, 3, 4]))]
        self.delimiter = self.option(DELIMITERS, UNUSUAL_DELIMITERS)
        self.comment = rng.choice(["#", "#", "#", "%", "//", "#!"])
        # Neither genfromtxt nor long comments go together with quotes.
        self.quote = v.mostly(rng, [None] if genfromtxt or len(self.comment) > 1 else [None, None, '"', "'"], ['"'], 0.02)
        self.damaged = rng.random() < 0.15
        self.missing = genfromtxt and rng.random() < 0.3
        self.newline = v.mostly(rng, ["\n"], ["\r\n", "\r"], 0.3)
        self.structured = False
        self.names = [v.mostly(rng, "abcAB", ["x y", "1st", "return", "file", "\u00e9", "", "a-b"], 0.4) for _ in self.kinds]

    def field(self, kind):
        rng = self.rng
        simple = 4 if kind in ("integer", "float", "complex") else 3
        if kind == "boolean" and self.genfromtxt:
            simple = 6
        text = rng.choice(FIELDS[kind] if self.damaged else FIELDS[kind][:simple])
        if self.missing and rng.random() < 0.3:
            text = rng.choice(["", "N/A", "-999", "?", "nan"])
        if self.quote and rng.random() < 0.4:
            text = self.quote + text.replace(self.quote, self.quote * 2) + rng.choice([self.quote] * 9 + [""])
        if rng.random() < 0.05:
            text = rng.choice([" ", "\t", "\u00a0", "\u2003"]) + text + rng.choice(["", " "])
        return text

    def line(self):
        rng = self.rng
        kinds = self.kinds
        if self.damaged and rng.random() < 0.1:
            kinds = kinds[1:] if rng.random() < 0.5 else kinds + kinds[:1]
        separator = self.delimiter if self.delimiter else rng.choice([" ", " ", "  ", "\t", " \t"])
        text = separator.join(self.field(kind) for kind in kinds)
        chosen = rng.random()
        if chosen < 0.05:
            return ""
        if chosen < 0.1:
            return self.comment + " remark"
        if chosen < 0.17:
            return text + rng.choice(["", " "]) + self.comment + "remark"
        if chosen < 0.2:
            return rng.choice([text + " ", " " + text, text + separator, "   "])
        return text

    def lines(self):
        lines = [self.line() for _ in range(self.rng.choice([1, 1, 2, 3, 3, 4, 6] * 2 + [0]))]
        if self.rng.random() < 0.15:
            header = (self.delimiter or " ").join(self.names)
            lines.insert(0, self.rng.choice(["", self.comment, self.comment + " "]) + header)
        return lines

    def source(self):
        """An argument to read from: a file object, a list, a generator, or the name of a file."""
        rng = self.rng
        lines = self.lines()
        text = self.newline.join(lines) + rng.choice([self.newline, self.newline, "", "\n\n"])
        encoding = v.mostly(rng, ["utf-8"], ["latin-1", "utf-16"])
        try:
            data = text.encode(encoding)
        except UnicodeEncodeError:
            data = text.encode()
        if self.odd and rng.random() < 0.2:
            # Not only lines, and an iterator that fails.
            lines.insert(rng.randint(0, len(lines)), rng.choice([5, None, b"\xff 1", "1 2\n3 4", "1\r2", ["1"], b"1"]))
            return rng.choice([repr(lines), f"map(str.strip, {lines!r})", "5", "None", "{'1': 2}", "'missing file'", "b'missing file'"])
        return rng.choice(
            [
                f"io.StringIO({text!r})",
                f"io.StringIO({text!r}, newline={rng.choice(['None', repr(''), repr(chr(10)), repr(chr(13))])})",
                f"io.BytesIO({text.encode()!r})",
                f"io.BytesIO({data!r})",
                repr(lines),
                repr([line + "\n" for line in lines]),
                repr([line.encode() for line in lines]),
                f"(line for line in {lines!r})",
                f"path({data!r})",
                f"path({text.encode()!r}, '.gz')" if rng.random() < 0.2 else f"path({text.encode()!r})",
            ]
        )

    def option(self, usual, unusual):
        """An argument: a usual one, unless this case is about unusual ones."""
        return v.mostly(self.rng, usual, unusual, 0.3 if self.odd else 0)

    def count(self, *usual):
        """A number of lines."""
        return self.option([str(n) for n in usual], ["-1", "2.5", "None", "'1'", "100", "np.int8(1)", "True", "0"])

    def dtype(self):
        rng = self.rng
        kinds = {"float" if set(self.kinds) == {"float", "integer"} else kind for kind in self.kinds}
        if rng.random() < (0.9 if len(kinds) == 1 else 0.1):
            return rng.choice(DTYPES[kinds.pop()])
        self.structured = True
        fields = [rng.choice(DTYPES[kind]) for kind in self.kinds]
        fields = ["'f8'" if field == "None" else field for field in fields]
        chosen = rng.random()
        if chosen < 0.1:
            return f"[('a', 'i4', {len(fields)})]"
        if chosen < 0.2 and len(fields) in (2, 4):
            return "'i4,f8'" if len(fields) == 2 else "[('a', [('b', 'f4'), ('c', 'S3')]), ('d', 'i4', (2,))]"
        names = "abcdefg"
        return "[" + ", ".join(f"({name!r}, {field})" for name, field in zip(names, fields)) + "]"

    def columns(self):
        """A usecols argument."""
        n = len(self.kinds)
        # One for each field of the dtype.
        wanted = n if self.structured and self.rng.random() < 0.9 else self.rng.randint(1, 3)
        some = [self.rng.randrange(-n, n) for _ in range(wanted)]
        unusual = ["None", "[]", f"np.array({some})", str(n), str([-n - 1]), "1.5", "'0'"]
        return self.option([str(some[0]) if wanted == 1 else str(some), str(some), str(tuple(some))], unusual)

    def converter(self):
        """A function for a field, as source code."""
        usual = ["float", "lambda s: len(s)", "lambda s: float(s or -1)", "lambda s: float(s.decode() if type(s) is bytes else s)"]
        if "text" in self.kinds:
            usual.append("repr")
        unusual = ["lambda s: s.upper()", "int", "lambda s: 1 / 0", "lambda s: s.strip()", "lambda s: None", "str", "'x'", "float.fromhex",
                   "lambda s: [1, 2]", "lambda s: np.array(5)", "lambda s: np.str_(s)", "lambda s: b'12'", "lambda s: '7'", "lambda s: 2**70"]  # fmt: skip
        return self.option(usual, unusual)

    def converters(self):
        n = len(self.kinds)
        column = self.option(range(n), range(-n, n + 1))
        single = f"{{{column}: {self.converter()}}}"
        every = "{" + ", ".join(f"{i}: {self.converter()}" for i in range(n)) + "}"
        return self.option([single, single, every], [self.converter(), "{'a': float}", "{}", "None"])


def loadtxt(rng):
    table = Table(rng)
    unusual_comments = ["None", "['#', '%']", "('//', '#')", "''", "b'#'", "[]", "'ab'", "5"]
    numbers = set(table.kinds) <= {"integer", "float"}
    options = {
        "dtype": (0.8 if numbers else 0.97, table.dtype()),
        "delimiter": (0.05 if table.delimiter is None else 0.97, table.option([repr(table.delimiter)], ["b','", "5", "' '"])),
        "comments": (0.05 if table.comment == "#" else 0.9, table.option([repr(table.comment)], unusual_comments)),
        "converters": (0.15, table.converters()),
        "skiprows": (0.15, table.count(0, 1, 1, 2, 5)),
        "usecols": (0.2, table.columns()),
        "unpack": (0.1, "True"),
        "ndmin": (0.15, table.option(["0", "1", "2", "2"], ["3", "None", "1.0"])),
        "encoding": (0.15, table.option(["None", "'latin1'", "'bytes'", "'utf-8'"], ["'utf-16'", "'nonsense'"])),
        "max_rows": (0.15, table.count(0, 1, 2, 3)),
        "quotechar": (0.02 if table.quote is None else 0.95, table.option([repr(table.quote)], ["''", "'ab'", "b'\"'"])),
        "like": (0.02, rng.choice(LIKE)),
    }
    return f"np.loadtxt({table.source()}{v.keywords(rng, **options)})"


def chunks(rng):
    """The function behind loadtxt, with text in pieces that begin and end anywhere."""
    table = Table(rng)
    table.odd = rng.random() < 0.05
    text = table.newline.join(table.lines()) + rng.choice([table.newline, "", "\n\n"])
    pieces = []
    while text:
        n = rng.choice([1, 1, 2, 3, 5, 10])
        pieces.append(text[:n])
        text = text[n:]
    if rng.random() < 0.1:
        pieces = [piece.encode("latin-1", "ignore") for piece in pieces]
    if table.odd and rng.random() < 0.2:
        pieces.insert(rng.randint(0, len(pieces)), rng.choice([5, None, b"\xff 1", "", b"1"]))
    if rng.random() < 0.9:
        file = f"types.SimpleNamespace(read=lambda n, pieces=iter({pieces!r}): next(pieces, ''))"
    else:
        file = table.option([f"iter({pieces!r})"], ["5", "io.StringIO('1')", "[]"])
    dtype = f"np.dtype({table.dtype()})"
    unusual = ["None", "'ab'", "''", "5", "'\\n'", "' '", "','", "'#'"]
    options = v.keywords(
        rng,
        delimiter=(0.95, table.option([repr(table.delimiter)], unusual)),
        comment=(0.3, table.option([repr(table.comment[0]), "None"], unusual)),
        quote=(0.9, table.option([repr(table.quote)], unusual)),
        imaginary_unit=(0.2, table.option(["'j'", "'i'"], unusual)),
        usecols=(0 if table.structured else 0.1, table.option([f"[{rng.randrange(len(table.kinds))}]"], ["1", "['a']", "[]", "[-9]"])),
        skiplines=(0.1, table.count(0, 1, 2)),
        max_rows=(0.1, table.count(0, 1, 2)),
        converters=(0.1, table.converters()),
        dtype=(0.99, dtype),
        encoding=(0.1, table.option(["'latin-1'", "'utf-8'", "None"], ["b'utf-8'", "'x'"])),
        filelike=(0.95 if file.startswith("iter") else 0.05, repr(not file.startswith("iter"))),
        byte_converters=(0.05, "True"),
        c_byte_converters=(0.05, "True"),
    )
    return f"np._core._multiarray_umath._load_from_filelike({file}{options})"


def genfromtxt(rng):
    table = Table(rng, genfromtxt=True)
    n = len(table.kinds)
    letters = [repr(name) for name in "abcd"[:n]]
    names = table.option(
        ["True", "True", "True", repr(", ".join(table.names)), repr(table.names), "[" + ", ".join(letters) + "]"],
        ["'a'", "'a, b, c'", "None", "'x, x, x'", "[]", "5"],
    )
    missing = table.option(
        ["'N/A'", "'N/A,?'", "('N/A', '?')", "{0: 'N/A'}", "{None: '?'}", "{'a': '-999'}"], ["-999", "b'N/A'", "{5: 'x'}"]
    )
    filling = table.option(["0", "-1.5", "(0, 7)", "{0: 5}", "np.nan", "[1, 2, 3, 4, 5]"], ["{'a': 1}", "'x'", "None", "{None: 1}"])
    options = {
        "dtype": (0.6, table.dtype() if rng.random() < 0.6 else "None"),
        "delimiter": (
            0.05 if table.delimiter is None else 0.97,
            table.option([repr(table.delimiter)], ["2", "(1, 2, 3)", "3", "b','", "(1, 'a')", "0"]),
        ),
        "comments": (0.05 if table.comment == "#" else 0.9, table.option([repr(table.comment)], ["None", "''", "b'#'"])),
        "skip_header": (0.12, table.count(0, 1, 1, 2, 5)),
        "skip_footer": (0.1, table.count(0, 1, 1, 2, 5)),
        "converters": (0.15, table.converters()),
        "missing_values": (0.6 if table.missing else 0.05, missing),
        "filling_values": (0.4 if table.missing else 0.05, filling),
        "usecols": (0.15, table.option([table.columns()], ["'a, b'", "('a',)", "'a'", "['b', 0]"])),
        "names": (0.3, names),
        "excludelist": (0.05, table.option(["['a']", "['a', 'b']", "None"], ["'a'"])),
        "deletechars": (0.05, rng.choice(["''", "'a'", "None", "'- '"])),
        "replace_space": (0.05, rng.choice(["'-'", "''", "' '"])),
        "autostrip": (0.15, "True"),
        "case_sensitive": (0.08, table.option(["False", "'upper'", "'lower'", "True"], ["'x'"])),
        "defaultfmt": (0.08, table.option(["'v%i'", "'%02i_'", "'%s'"], ["'x'", "''"])),
        "unpack": (0.1, "True"),
        "usemask": (0.2, "True"),
        "loose": (0.12, "False"),
        "invalid_raise": (0.5 if table.damaged else 0.05, "False"),
        "max_rows": (0.1, table.count(1, 2, 3)),
        "encoding": (0.15, table.option(["None", "'latin1'", "'bytes'", "'utf-8'"], ["'utf-16'", "'nonsense'"])),
        "ndmin": (0.12, table.option(["0", "1", "2", "2"], ["3"])),
        "like": (0.02, rng.choice(LIKE)),
    }
    return f"np.genfromtxt({table.source()}{v.keywords(rng, **options)})"


FORMATS = ["%d", "%.3f", "%s", "%10.2e", "%-5d|", "%g", "%05.1f", "%r", "%+d", "%.18e", "%a", "%5s"]
UNUSUAL_FORMATS = ["%x", "%c", "%i %%", "%", "a", "%d %d", "%q"]


def savetxt(rng):
    shape = v.shape(rng, v.mostly(rng, [1, 2, 2], [0, 3], 0.05), 3)
    if len(shape) == 1:
        shape = (min(shape[0], 6),)
    dtype = v.mostly(rng, v.NUMBERS, ["S3", "U3", "O", "M8[D]", "m8[s]", "i4,f8", "T"], 0.2)
    a = v.array(rng, dtype, shape) if dtype != "T" else f"np.full({shape}, 'text', 'T')"
    columns = shape[-1] if len(shape) == 2 else 1
    form = v.mostly(rng, FORMATS if dtype in v.NUMBERS else ["%s", "%r", "%5s"], UNUSUAL_FORMATS)
    if dtype == "i4,f8":
        form = "%d %.2f"
    for_each = [form] * columns
    options = v.keywords(
        rng,
        fmt=(
            0.7,
            v.mostly(
                rng,
                [repr(form), repr(form), repr(for_each), repr(tuple(for_each)), repr(" ".join(for_each))],
                [repr([form, "%s"]), "[]", "5", "None", repr(" ".join(for_each * 2)), repr([f"({form}+{form}j)"] * columns)],
            ),
        ),
        delimiter=(0.3, v.mostly(rng, ["','", "' '", "';'", "''"], ["'\u00e9'", "b','", "None"])),
        newline=(0.2, rng.choice(["'\\r\\n'", "''", "'|'", "'\\n\\n'"])),
        header=(0.2, v.mostly(rng, ["'a b'", "'two\\nlines'"], ["'\u00e9'", "'\u65e5'", "5"])),
        footer=(0.2, rng.choice(["'end'", "'two\\nlines'"])),
        comments=(0.15, v.mostly(rng, ["'%'", "''", "'# '"], ["None"])),
        encoding=(0.2, v.mostly(rng, ["'utf-8'", "'latin1'", "None"], ["'utf-16'", "'ascii'"])),
    )
    kind = rng.choice(["BytesIO", "BytesIO", "StringIO", "path"])
    if kind == "path":
        return f"f = path()\nnp.savetxt(f, {a}{options})\nopen(f, 'rb').read()"
    return f"f = io.{kind}()\nnp.savetxt(f, {a}{options})\nf.getvalue()"


def fromregex(rng):
    text = rng.choice(["1 foo\n22 bar\n-3 baz", "1.5 2 1.25 3", "a1b2c3", "x=1;y=2", "", "\u00e9 5\n\u65e5 6", "2020-01-02 7"])
    pairs = [
        (r"(\d+)\s+(\w+)", "[('n', 'i4'), ('s', 'S3')]"), (r"(-?\d+)\s+(...)", "'i4,U3'"), (r"(\d+)", "[('n', 'i8')]"), (r"\d+", "[('n', 'f8')]"),
        (r"(\w)=(\d)", "[('a', 'U2'), ('b', 'f8')]"), (r"([a-z])(\d)", "[('a', 'O'), ('b', 'i1')]"), (r"(.+) (\d)", "[('d', 'M8[D]'), ('i', 'i1')]"),
        (r"(\d+)\s+(\w+)?", "'f4,V2'"),
    ]  # fmt: skip
    pattern, dtype = rng.choice(pairs)
    if rng.random() < 0.1:
        pattern, dtype = rng.choice(["(", "()", pattern]), rng.choice(["float", "[('a', 'U2'), ('b', 'f8')]", dtype])
    is_bytes = rng.random() < 0.5
    file = f"io.BytesIO({text.encode()!r})" if is_bytes else rng.choice([f"io.StringIO({text!r})", f"path({text.encode()!r})"])
    wanted = pattern.encode() if is_bytes ^ (rng.random() < 0.05) else pattern
    encoding = rng.choice(["", "", ", encoding='utf-8'", ", encoding='latin1'"]) if file.startswith("path") else ""
    return f"np.fromregex({file}, {rng.choice([repr(wanted), f're.compile({wanted!r})'])}, {dtype}{encoding})"


SEPARATORS = [" ", " ", ",", ",", ", ", ";", " , ", "\t", "\n", "  "]
UNUSUAL_SEPARATORS = ["a", "1", "*", "ab", "0x2c", "\0", "e"]


def numbers(rng):
    """Text with numbers for fromstring and fromfile, and the other arguments."""
    kind = v.mostly(rng, ["integer", "float"], ["complex", "boolean", "date", "text"], 0.2)
    separator = v.mostly(rng, SEPARATORS, UNUSUAL_SEPARATORS)
    fields = [v.mostly(rng, FIELDS[kind][:4], FIELDS[kind], 0.1) for _ in range(rng.choice([0, 1, 2, 3, 5]))]
    text = v.mostly(rng, [separator], [separator.strip() or " ", separator + " "]).join(fields)
    if rng.random() < 0.1:
        text = rng.choice([text + separator, " " + text, text + "x", separator + text, text + "\0" + "5", text + "\n"])
    dtypes = [name for name in DTYPES[kind] if name not in ("None", "object")]
    dtype = v.mostly(rng, ["", *(f", {name}" for name in dtypes)], [", 'i4,f8'", ", 'S3'", ", object", ", 'V4'"])
    return text, f"{dtype}, sep={separator!r}"


BINARY = ["'i4'", "'u1'", "'S3'", "'f8'", "'V8'", "'i2,i2'", "'?'", "'M8[s]'", "'>i4'", "'(2,)i2'", "'c8'", "'U1'"]
UNUSUAL_BINARY = ["object", "'T'", "'S0'", "'S'", "'V'", "'(0,)i4'"]


def fromstring(rng):
    if rng.random() < 0.7:
        text, arguments = numbers(rng)
        count = v.mostly(rng, ["", "", "", ", count=2", ", count=-1"], [", count=0", ", count=100", ", count=-3", f", like={rng.choice(LIKE)}"])
        return f"np.fromstring({text!r}{arguments}{count})" if rng.random() < 0.8 else f"np.fromstring({text.encode()!r}{arguments}{count})"
    data = rng.randbytes(rng.choice([0, 4, 8, 8, 16, 16, 24, 1, 17]))
    dtype = v.mostly(rng, BINARY, UNUSUAL_BINARY)
    if rng.random() < 0.1:
        return f"np.fromstring({data!r}, {dtype})"
    count = v.mostly(rng, ["", "", "", ", count=1", ", count=-1"], [", count=0", ", count=100", ", count=-2", f", like={rng.choice(LIKE)}"])
    offset = v.mostly(rng, ["", "", "", ", offset=8"], [", offset=1", ", offset=-1", ", offset=100"])
    buffer = v.mostly(rng, [repr(data), f"bytearray({data!r})", f"memoryview({data!r})"], ["np.arange(6)", "np.arange(6)[::2]", "'text'", "5", "None"])
    return f"np.frombuffer({buffer}, {dtype}{count}{offset})"


def fromfile(rng):
    if rng.random() < 0.55:
        text, arguments = numbers(rng)
        data = text.encode()
    else:
        data = rng.randbytes(rng.choice([0, 1, 4, 8, 16, 17, 24]))
        arguments = f", {v.mostly(rng, BINARY, UNUSUAL_BINARY)}"
    options = v.keywords(
        rng,
        count=(0.3, v.mostly(rng, ["1", "2", "-1", "100"], ["0", "-5"])),
        offset=(0.02 if "sep=" in arguments else 0.2, v.mostly(rng, ["0", "1", "8"], ["-1", "100"])),
        like=(0.02, rng.choice(LIKE)),
    )
    chosen = rng.random()
    if chosen < 0.5:
        return f"np.fromfile(path({data!r}){arguments}{options})"
    if chosen < 0.95:
        # The position of the file object afterwards matters, too.
        buffering = rng.choice(["", ", buffering=0"])
        return (
            f"with open(path({data!r}), 'r+b'{buffering}) as f:\n    f.seek({rng.choice([0, 0, 1, 4])})\n"
            f"    a = np.fromfile(f{arguments}{options})\n    position = f.tell()\n    rest = f.read()\ndel f"
        )
    return f"np.fromfile({rng.choice([f'io.BytesIO({data!r})', repr('/nonexistent/file'), '5', 'None', repr(b'/nonexistent')])}{arguments})"


def tofile(rng):
    shape = v.shape(rng, largest=3)
    dtype = v.mostly(rng, v.NUMBERS, ["S3", "U3", "O", "M8[D]", "m8[s]", "i4,f8", "V4"], 0.2)
    separator = v.mostly(rng, ["", "", "''", "','", "' '", "'\\n'", "' ; '"], ["'\u00e9'", "5"], 0.05)
    forms = ["", "", "", "'%s'", "'%r'", *(["'%.2f'", "'%d'", "'%5.1e'"] if dtype in v.NUMBERS else [])]
    form = v.mostly(rng, forms, ["''", "'x'", "'%'", "'%s %s'", "5"])
    arguments = "".join(f", {argument}" for argument in (separator, separator and form) if argument)
    a = v.array(rng, dtype, shape)
    chosen = rng.random()
    if chosen < 0.6:
        return f"f = path()\n{a}.tofile(f{arguments})\nopen(f, 'rb').read()"
    if chosen < 0.95:
        mode = v.mostly(rng, ["wb", "w+b", "w", "ab"], ["rb"])
        start = "'start'" if mode == "w" else "b'start'"
        return (
            f"p = path(b'abc')\nwith open(p, {mode!r}) as f:\n    f.write({start})\n"
            f"    {a}.tofile(f{arguments})\n    position = f.tell()\ndel f\nopen(p, 'rb').read()"
        )
    return f"{a}.tofile({rng.choice(['io.BytesIO()', repr('/nonexistent/file'), '5', 'None'])}{arguments})"


def large_files(rng):
    """Files that are larger than the blocks in which they are read and written."""
    n = rng.choice([1000, 5000])
    separator = rng.choice([",", ";", " "])
    ends = rng.choice([["\n"], ["\n", "\r\n", " # comment\n", "\n\n"], ["\r"]])
    items = rng.choice(
        [
            "r.choice(['1', '-2.5', 'nan', repr(r.random()), repr(r.uniform(-1e300, 1e300))])",
            "str(r.randint(-10**9, 10**9))",
            "r.choice(['1', '0', '17', '007'])",
            "r.choice(['a', '\u00e9' * 7, '\"a, \\n b\"', '1'])",
        ]
    )
    start = f"r = random.Random({rng.randrange(1000)})\nitems = [{items} for _ in range({3 * n})]\n"
    if rng.random() < 0.3:
        dtype = rng.choice(["f8", "f4", "i8", "c16"])
        form = v.mostly(rng, ["%s", "%r", "%.3f"], ["%d"])
        write = f"np.arange({n}, dtype={dtype!r}) / 7" if dtype != "i8" else f"np.arange({n})"
        call = rng.choice([f"({write}).tofile(f, {separator!r}, {form!r})", f"np.savetxt(f, {write}, delimiter={separator!r})"])
        return f"f = path()\n{call}\nopen(f, 'rb').read()"
    start += f"text = ''.join({separator!r}.join(items[i : i + 3]) + r.choice({ends}) for i in range(0, {3 * n}, 3))\n"
    source = rng.choice(["io.StringIO(text)", "io.BytesIO(text.encode())", "path(text.encode())", "text.splitlines(True)", "iter(text.splitlines())"])
    options = "" if separator == " " else f", delimiter={separator!r}"
    function = rng.choice(["loadtxt", "loadtxt", "loadtxt", "genfromtxt", "fromfile", "fromstring"])
    if function == "loadtxt":
        options += v.keywords(
            rng,
            quotechar=(0.8 if "\\n" in items else 0.1, "'\"'"),
            dtype=(0.9 if "'a'" in items else 0.3, rng.choice(["'U'", "'S'", "'U5'", "object", "'U3,U3,U3'"] if "'a'" in items else ["'f4'", "'U'", "'i8'"])),
            skiprows=(0.1, str(rng.randint(1, n))),
            max_rows=(0.1, str(rng.randint(1, n))),
            usecols=(0.1, "(2, 0)"),
            unpack=(0.1, "True"),
            encoding=(0.2, "None"),
        )
        return f"{start}np.loadtxt({source}{options})"
    if function == "genfromtxt":
        return f"{start}np.genfromtxt({source}{options}, dtype={rng.choice(['float', 'None', 'str'])}{v.keywords(rng, max_rows=(0.2, str(n // 2)))})"
    if function == "fromstring":
        return f"{start}np.fromstring({separator!r}.join(items), sep={separator!r})"
    count = rng.choice(["", f", count={n}"])
    return f"{start}np.fromfile(path({separator!r}.join(items).encode()), sep={separator!r}{count})"


def case(rng):
    makers = [loadtxt, chunks, genfromtxt, savetxt, fromregex, fromstring, fromfile, tofile, large_files]
    text = rng.choices(makers, [8, 3, 8, 3, 1, 3, 3, 2, 0.5])[0](rng)
    imports = [name for name in ("io", "random", "re", "types") if f"{name}." in text]
    return "".join(f"import {name}\n" for name in imports) + text
