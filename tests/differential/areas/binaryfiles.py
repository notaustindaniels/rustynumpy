"""Files with arrays: save, load, savez, savez_compressed, NpzFile, np.lib.format, memmap."""

import values as v

DTYPES = [*v.NUMBERS, *v.TIMES, *v.STRINGS, "V4", "i4,f8", ">f8", ">U3", ">i4", ">M8[s]"]
STRUCTS = [
    *v.STRUCTS,
    [("\u00e9", "i4")],
    [(("title", "a"), "i4"), ("b", "S2")],
    {"names": ["a", "b"], "formats": ["i1", "i8"], "offsets": [0, 8], "itemsize": 24},
    {"names": ["b", "a"], "formats": ["i4", "i2"], "offsets": [4, 0]},
    {"names": [], "formats": []},
]
VERSIONS = ["(1, 0)", "(2, 0)", "(3, 0)", "None"]


def objects(rng):
    """Something with Python objects, which are pickled."""
    shape = v.shape(rng, largest=3)
    chosen = rng.random()
    if chosen < 0.4:
        return v.array(rng, "O", shape, 0.2)
    if chosen < 0.6:
        return f"np.zeros({shape}, [('a', 'O'), ('b', 'i1')])"
    if chosen < 0.8:
        return f"np.array({v.nested(rng, shape, lambda: repr(v.text(rng)))}, 'T')" if 0 not in shape else "np.array([], 'T')"
    return rng.choice(["None", "{'a': 1}", "np.dtype(('i4', (2,)))", "10**30", "[[1, 'a'], [None, 2.5]]"])


def array(rng, layout=0.5):
    """Something without Python objects."""
    shape = v.shape(rng, largest=3)
    chosen = rng.random()
    if chosen < 0.75:
        return v.array(rng, rng.choice(DTYPES), shape, layout)
    if chosen < 0.95:
        return f"np.zeros({shape}, {rng.choice(STRUCTS)!r})"
    return rng.choice(["[1, 2]", "5", "'text'", "np.zeros(2, np.dtype('i4', metadata={'a': 1}))", "np.float32(3)", "np.matrix([[1, 2]])"])


def written(rng, call, files=("f",)):
    """Code that writes an array with a call like `np.save({file}, {array})`, and what it wrote."""
    file = rng.choice(files) if rng.random() < 0.4 else ""
    start = "f = path(suffix='.npy')" if file else "f = io.BytesIO()"
    if rng.random() < 0.2:
        # The bytes are not the same, because the pickles contain the name of the package.
        a = objects(rng)
        result = "np.load(f, allow_pickle=True)" if file else "f.seek(0), np.load(f, allow_pickle=True)"
        if rng.random() < 0.1:
            call = "np.asanyarray({array}).dump({file})"
    else:
        a = array(rng)
        result = "open(f, 'rb').read()" if file else "f.getvalue()"
    call = call.replace("{file}", file or "f").replace("{array}", a)
    return f"{start}\n{call}\n{result}"


def save(rng):
    options = v.keywords(rng, allow_pickle=(0.2, rng.choice(["False", "True", "0"])))
    return written(rng, f"np.save({{file}}, {{array}}{options})", ["f", "f", "f", "f[:-4]", "pathlib.Path(f)"])


def load(rng):
    pickled = rng.random() < 0.15
    a = objects(rng) if pickled else array(rng)
    options = v.keywords(
        rng,
        mmap_mode=(0.3, v.mostly(rng, ["'r'", "'r+'", "'c'"], ["None", "'w+'", "'x'", "''", "'readonly'"])),
        allow_pickle=(0.9 if pickled else 0.3, v.mostly(rng, ["True"], ["False", "1"])),
        max_header_size=(0.1, rng.choice(["100", "10", "0", "None", "10000"])),
        encoding=(0.1, v.mostly(rng, ["'latin1'", "'bytes'", "'ASCII'"], ["'utf8'", "None"])),
        fix_imports=(0.05, "False"),
    )
    if "mmap_mode" in options or rng.random() < 0.3:
        name = rng.choice(["f", "f", "pathlib.Path(f)", "open(f, 'rb')"][: 3 if "mmap_mode" in options else 4])
        return f"f = path(suffix='.npy')\nnp.save(f, {a})\na = np.load({name}{options})\ntype(a.base), a.copy() if type(a) is np.memmap else a"
    result = "a" if pickled else "a, f.tell()"
    return f"f = io.BytesIO()\nnp.save(f, {a})\nf.seek(0)\na = np.load(f{options})\n{result}"


def npz(rng):
    """An archive, and everything that can be asked of it."""
    pickled = rng.random() < 0.3
    arrays = [objects(rng) if pickled and rng.random() < 0.5 else array(rng, 0.2) for _ in range(rng.choice([0, 1, 2, 3, 6]))]
    names = v.mostly(rng, [["a", "b", "c", "d", "e", "g"]], [["file", "arr_0", "\u00e9", "a.npy", "f", "allow_pickle_"]])[0:]
    named = rng.randint(0, len(arrays))
    arguments = [*arrays[named:], *(f"{name}={a}" if name.isidentifier() else f"**{{{name!r}: {a}}}" for name, a in zip(names, arrays[:named]))]
    if rng.random() < 0.1:
        arguments.append(f"allow_pickle={rng.choice(['False', 'True'])}")
    options = v.keywords(rng, allow_pickle=(0.9 if pickled else 0.1, "True"), max_header_size=(0.05, "10"), mmap_mode=(0.05, "'r'"))
    question = rng.choice(
        [
            "z.files", "[(name, z[name]) for name in z.files]", "repr(z)", "len(z), list(z), list(z.keys())", "z['arr_0']", "z['arr_0.npy']",
            "z['missing']", "z.f.arr_0", "z.f.missing", "dir(z.f)", "'arr_0' in z, 'a' in z, 'x' in z", "z.get('a', 5)", "list(z.items())",
            "[a.shape for a in z.values()]", "z.close(), z.f, z.zip, z.fid", "z.close(), z['arr_0']", "[a for a in z]", "z == z", "dict(z)",
        ]
    )  # fmt: skip
    function = rng.choice(["savez", "savez", "savez_compressed"])
    start = f"f = io.BytesIO()\nnp.{function}({', '.join(['f', *arguments])})\nf.seek(0)\n"
    if rng.random() < 0.3:
        start = f"f = path(suffix='.npz')\nnp.{function}({', '.join([rng.choice(['f', 'f[:-4]', 'pathlib.Path(f)']), *arguments])})\n"
        question = question.replace("repr(z)", "len(repr(z))")
    if rng.random() < 0.2 and not pickled:
        return start + ("f.getvalue()" if "BytesIO" in start else "open(f, 'rb').read()")
    if rng.random() < 0.3:
        return f"{start}with np.load(f{options}) as z:\n    result = {question}\ndel z\nresult"
    if rng.random() < 0.1:
        options = v.keywords(
            rng,
            own_fid=(0.3, rng.choice(["True", "False"])),
            allow_pickle=(0.5, rng.choice(["True", "False"])),
            pickle_kwargs=(0.3, "{'encoding': 'latin1'}"),
            max_header_size=(0.3, rng.choice(["10", "100"])),
        )
        return f"{start}z = np.lib.npyio.NpzFile(f{options})\nresult = {question}\ndel z\nresult"
    return f"{start}z = np.load(f{options})\nresult = {question}\ndel z\nresult"


DESCRS = [
    "'<f8'", "'<f8'", "'|i1'", "'>i4'", "'|S3'", "'<U2'", "'|O'", "'|V4'", "'<M8[s]'", "[('a', '<i4'), ('b', '|u1')]", "[('a', '<i2', (2,))]",
    "[('a', '|V3'), ('', '|V1')]", "[(('t', 'a'), '<i4')]", "('<i4', (2,))",
]  # fmt: skip
WRONG_DESCRS = ["'x'", "5", "None", "[('a',)]", "[]", "''", "'<f16'", "'T'", "[('a', '<i4'), ('a', '<i4')]", "()", "{'names': ['a'], 'formats': ['i4']}", "'<f8L'"]


def header(rng, damaged=0.4):
    """The text of a header. A damaged one may not even be an expression."""
    descr = v.mostly(rng, DESCRS, WRONG_DESCRS)
    order = v.mostly(rng, ["False", "True"], ["0", "None", "'C'"], 0.05)
    shape = v.mostly(rng, ["(2,)", "(2, 1)", "()", "(0,)", "(1, 2)", "(0, 3)"], ["(-1,)", "[2]", "2", "(2L,)", "(2.0,)", "(True,)", "(10**3,)", "(2, 2**62)", "(2, 9999999999999999999)", "None"], 0.1)
    keys = [f"'descr': {descr}", f"'fortran_order': {order}", f"'shape': {shape}"]
    if rng.random() < damaged:
        chosen = rng.random()
        if chosen < 0.2:
            keys.pop(rng.randrange(3))
        elif chosen < 0.3:
            keys.append("'extra': 1")
        elif chosen < 0.4:
            rng.shuffle(keys)
        text = "{" + ", ".join(keys) + rng.choice(["}", ", }", "", "} x", "}\n"])
        return rng.choice([text, text, "[1, 2]", "", "{'\u00e9': 1}", text.replace("'", '"'), text + " " * 100])
    return "{" + ", ".join(keys) + ", }"


def file(rng):
    """The bytes of an npy file whose header may be wrong."""
    text = header(rng, 0.15)
    version = v.mostly(rng, [(1, 0), (2, 0), (3, 0)], [(1, 1), (4, 0), (0, 0), (255, 255)])
    data = text.encode("utf8" if version >= (3, 0) else "latin1", "replace")
    data += b" " * v.mostly(rng, [0, 5], [200]) + b"\n"
    size = len(data) + v.mostly(rng, [0], [1, -1, 1000], 0.05)
    data = b"\x93NUMPY" + bytes(version) + max(size, 0).to_bytes(2 if version < (2, 0) else 4, "little") + data
    data += rng.randbytes(v.mostly(rng, [16, 16, 8, 32], [0, 1, 3, 64]))
    if rng.random() < 0.05:
        data = data[: rng.randrange(len(data))]
    if rng.random() < 0.03:
        data = rng.choice([b"", b"\x93NUMPX\x01\x00", b"PK\x03\x04", b"PK\x05\x06" + bytes(18), b"text", b"\x80\x04K\x05.", b"\x93NUMPY"])
    return data


def read(rng):
    """Files that something else has written."""
    data = file(rng)
    options = v.keywords(
        rng,
        allow_pickle=(0.3, v.mostly(rng, ["True"], ["False"])),
        max_header_size=(0.1, rng.choice(["100", "10", "300"])),
    )
    chosen = rng.random()
    if chosen < 0.4:
        return f"np.load(io.BytesIO({data!r}){options})"
    if chosen < 0.6:
        return f"np.load(path({data!r}){options}{v.keywords(rng, mmap_mode=(0.4, rng.choice([repr('r'), repr('c'), repr('r+')])))})"
    if chosen < 0.75:
        return f"f = io.BytesIO({data!r})\n[np.lib.format.read_magic(f), f.tell()]"
    if chosen < 0.9:
        function = rng.choice(["read_array_header_1_0", "read_array_header_2_0"])
        options = v.keywords(rng, max_header_size=(0.2, rng.choice(["100", "10"])))
        return f"f = io.BytesIO({data!r})\nf.seek(8)\nnp.lib.format.{function}(f{options}), f.tell()"
    pickle = v.keywords(rng, allow_pickle=(0.5, "True"), pickle_kwargs=(0.2, "{'encoding': 'latin1'}"), max_header_size=(0.1, "10"))
    return f"f = io.BytesIO({data!r})\nnp.lib.format.read_array(f{pickle}), f.tell()"


def functions(rng):
    """The functions of np.lib.format for the parts of a file."""
    a = array(rng)
    chosen = rng.random()
    if chosen < 0.25:
        options = v.keywords(
            rng,
            version=(0.8, v.mostly(rng, VERSIONS, ["(4, 0)", "(1, 1)", "5"])),
            allow_pickle=(0.2, "False"),
            pickle_kwargs=(0.1, rng.choice(["{'fix_imports': False}", "{'fix_imports': True}", "{}", "None", "{'x': 1}"])),
        )
        return written(rng, f"np.lib.format.write_array(f, np.asanyarray({{array}}){options})", [""])
    if chosen < 0.4:
        return f"np.lib.format.header_data_from_array_1_0(np.asanyarray({a}))"
    if chosen < 0.55:
        function = rng.choice(["write_array_header_1_0", "write_array_header_2_0"])
        return f"f = io.BytesIO()\nnp.lib.format.{function}(f, {header(rng, 0).replace('2L', '2')})\nf.getvalue()"
    if chosen < 0.7:
        return f"np.lib.format.descr_to_dtype({v.mostly(rng, DESCRS, WRONG_DESCRS, 0.2)})"
    if chosen < 0.85:
        dtype = rng.choice([*STRUCTS, *DTYPES, "T", "S0", "V"])
        return f"np.lib.format.dtype_to_descr(np.dtype({dtype!r}{rng.choice(['', ', align=True', ', metadata={1: 2}']) if dtype != 'T' else ''}))"
    if chosen < 0.92:
        return f"np.lib.format.magic({rng.choice([1, 2, 3, 0, 255, 256, -1])}, {rng.choice([0, 0, 1, 255, 256, -1, 1.5])})"
    if chosen < 0.96:
        return f"np.lib.format.drop_metadata(np.dtype({rng.choice(['i4', 'M8[s]', 'S3'])!r}, metadata={{'a': 1}}))"
    return f"np.lib.format.isfileobj({rng.choice(['io.BytesIO()', 'io.StringIO()', '5'])})"


def open_memmap(rng):
    dtype = rng.choice([*DTYPES, *STRUCTS])
    shape = v.shape(rng, largest=3)
    options = v.keywords(
        rng, fortran_order=(0.3, "True"), version=(0.3, v.mostly(rng, VERSIONS, ["(4, 0)"])), max_header_size=(0.05, "10")
    )
    text = f"f = path()\na = np.lib.format.open_memmap(f, mode='w+', dtype={dtype!r}, shape={v.mostly(rng, [shape], [None, 3, (-1,)], 0.05)}{options})\n"
    if rng.random() < 0.6:
        return text + "type(a), a.shape, a.dtype, a.flags.num, a.strides, a.offset, a.mode, open(f, 'rb').read()"
    mode = v.mostly(rng, ["r", "r+", "c"], ["w", "x", "rb"])
    if mode == "w":
        # The memory of a file that has become shorter cannot be read any more.
        text += "del a\n"
    return text + f"b = np.lib.format.open_memmap(f, mode={mode!r}{v.keywords(rng, max_header_size=(0.1, '20'))})\nb.copy(), b.flags.num, b.offset, b.mode"


def memmap(rng):
    dtype = rng.choice(["i4", "f8", "u1", "S3", ">i2", "i4,f8", "M8[s]", "?", "c8", "V8", "U1"])
    # The functions of NumPy do not agree about booleans that are neither 0 nor 1.
    largest = 1 if dtype == "?" else 255
    data = bytes(rng.randint(0, largest) for _ in range(rng.choice([0, 8, 16, 24, 48])))
    options = v.keywords(
        rng,
        # Objects are missing here, because NumPy takes the bytes of the file for addresses,
        # and strings without a size, because it divides by it.
        dtype=(1 if dtype == "?" else 0.8, repr(dtype)),
        mode=(0.8, v.mostly(rng, ["'r'", "'c'", "'r+'", "'w+'", "'readonly'", "'copyonwrite'"], ["'x'", "'w'", "None"])),
        offset=(0.3, v.mostly(rng, ["0", "8", "4"], ["1", "100", "-1"])),
        shape=(0.4, v.mostly(rng, ["(2,)", "2", "(2, 1)", "[1, 2]", "()", "(1, 2, 1)"], ["(100,)", "(0,)", "-1", "(-1,)", "2.5", "'a'"])),
        order=(0.2, rng.choice(["'F'", "'C'", "'A'", "'x'"])),
    )
    actions = [
        "a.copy(), a.flags.num, a.strides", "a.mode, a.offset, type(a.filename), a._mmap is None", "a[:1], type(a[:1]), type(a[0])", "a + 1", "a.sum()",
        "a[...] = a[::-1].copy()", "a.flush()", "a.view(np.ndarray)", "type(a.T), type(a.reshape(-1)), a[0].__class__", "np.sort(a)", "a.sum(axis=0)",
        "type(a.copy()), a.copy().filename", "a[a == a[0]]", "a.base.__class__", "a.max(keepdims=True)", "np.add(a, a, out=a)", "a[[0]]", "a[()]",
    ]  # fmt: skip
    # Without changing the file, only what is in the memory can differ.
    after = "del a\nopen(f, 'rb').read()" if "'w+'" in options or "'r+'" in options else "del a"
    return f"f = path({data!r})\na = np.memmap(f{options})\nresult = {rng.choice(actions).replace('a[...] = a[::-1].copy()', 'a.fill(1)')}\n{after}\nresult"


def case(rng):
    makers = [save, load, npz, read, functions, open_memmap, memmap]
    text = rng.choices(makers, [3, 4, 4, 5, 4, 2, 4])[0](rng)
    modules = [name for name in ("io", "pathlib") if f"{name}." in text]
    return "".join(f"import {name}\n" for name in modules) + text
