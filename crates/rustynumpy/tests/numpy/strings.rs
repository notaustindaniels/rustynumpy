//! `np.strings`: functions for arrays of strings.

use np::strings::{Codec, Encoding, Justify, OnError, Replace, SliceBounds, StartEnd};
use np::{Array, s, strings};
use rustynumpy as np;

/// In the order of NumPy.
fn parts(result: np::Result<strings::Partition>) -> np::Result<[Array; 3]> {
    result.map(|parts| [parts.before, parts.sep, parts.after])
}

#[test]
fn classes_of_characters() {
    let t = test!(classes_of_characters);
    let u = t.given("u = np.array(['abc', 'Abc', 'ABC', '12', 'a1', 'ab ', ' \\t', '', '½', '2²', 'Ab Cd', 'é', 'ß', '٣'])");
    let s =
        t.given("s = np.array(['abc', 'Abc', 'ABC', '12', 'a1', 'ab ', ' \\t', '', 'Ab Cd'], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.isalnum(u)", strings::isalnum(&u));
    t.check("np.strings.isalnum(s)", strings::isalnum(&s));
    t.check("np.strings.isalnum(v)", strings::isalnum(&v));
    t.check("np.strings.isalpha(u)", strings::isalpha(&u));
    t.check("np.strings.isalpha(s)", strings::isalpha(&s));
    t.check("np.strings.isdecimal(u)", strings::isdecimal(&u));
    t.check("np.strings.isdecimal(v)", strings::isdecimal(&v));
    t.fails("np.strings.isdecimal(s)", strings::isdecimal(&s));
    t.check("np.strings.isdigit(u)", strings::isdigit(&u));
    t.check("np.strings.isdigit(s)", strings::isdigit(&s));
    t.check("np.strings.islower(u)", strings::islower(&u));
    t.check("np.strings.islower(s)", strings::islower(&s));
    t.check("np.strings.isnumeric(u)", strings::isnumeric(&u));
    t.check("np.strings.isspace(u)", strings::isspace(&u));
    t.check("np.strings.isspace(s)", strings::isspace(&s));
    t.check("np.strings.istitle(u)", strings::istitle(&u));
    t.check("np.strings.istitle(s)", strings::istitle(&s));
    t.check("np.strings.isupper(u)", strings::isupper(&u));
    t.check("np.strings.isupper(s)", strings::isupper(&s));
    t.check("np.strings.str_len(u)", strings::str_len(&u));
    t.check("np.strings.str_len(s)", strings::str_len(&s));
    t.check("np.strings.str_len(v)", strings::str_len(&v));
    t.check("np.strings.str_len('')", strings::str_len(""));
    t.check(
        "np.strings.isalpha(u[:0])",
        strings::isalpha(u.get(..0).unwrap()),
    );
    t.fails("np.strings.str_len(5)", strings::str_len(5));
    t.fails(
        "np.strings.isalpha(np.arange(3))",
        strings::isalpha(np::arange(3).unwrap()),
    );
}

#[test]
fn comparisons() {
    let t = test!(comparisons);
    let u = t.given("u = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aé1']])");
    let s = t.given("s = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aa1']], 'S')");
    let v = t.given("v = u.astype('T')");
    let b = t.given("b = np.array(['abc', 'b', ''])");
    t.check("np.strings.equal(u, b)", strings::equal(&u, &b));
    t.check("np.strings.not_equal(v, b)", strings::not_equal(&v, &b));
    t.check("np.strings.less(u, b)", strings::less(&u, &b));
    t.check(
        "np.strings.less_equal(u, 'abc')",
        strings::less_equal(&u, "abc"),
    );
    t.check("np.strings.greater(u, b)", strings::greater(&u, &b));
    t.check(
        "np.strings.greater_equal(v, b)",
        strings::greater_equal(&v, &b),
    );
    t.check(
        "np.strings.equal(s, b'abc')",
        strings::equal(&s, np::array("abc").astype("S").unwrap()),
    );
    t.check("np.strings.add(u, b)", strings::add(&u, &b));
    t.check("np.strings.add(v, 'x')", strings::add(&v, "x"));
    t.check("np.strings.add('x', u)", strings::add("x", &u));
}

#[test]
fn repetitions() {
    let t = test!(repetitions);
    let u = t.given("u = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aé1']])");
    let s = t.given("s = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aa1']], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.multiply(u, 3)", strings::multiply(&u, 3));
    t.check(
        "np.strings.multiply(s, [0, 1, 2])",
        strings::multiply(&s, [0, 1, 2]),
    );
    t.check(
        "np.strings.multiply(v, [[2], [-1]])",
        strings::multiply(&v, [[2], [-1]]),
    );
    t.check(
        "np.strings.multiply('ab', [[2], [-1]])",
        strings::multiply("ab", [[2], [-1]]),
    );
    t.check("np.strings.multiply('a', -1)", strings::multiply("a", -1));
    t.fails("np.strings.multiply(u, 1.5)", strings::multiply(&u, 1.5));
    t.fails(
        "np.strings.multiply(u, [1, 2])",
        strings::multiply(&u, [1, 2]),
    );
    t.fails(
        "np.strings.multiply(u, 2**62)",
        strings::multiply(&u, 1i64 << 62),
    );
    t.fails(
        "np.strings.multiply('ab', 2**61)",
        strings::multiply("ab", 1i64 << 61),
    );
    t.fails(
        "np.strings.multiply(u[:0], 2)",
        strings::multiply(u.get(..0).unwrap(), 2),
    );
    t.check(
        "np.strings.multiply(v[:0], 2)",
        strings::multiply(v.get(..0).unwrap(), 2),
    );
    t.fails(
        "np.strings.multiply(np.arange(2), 2)",
        strings::multiply(np::arange(2).unwrap(), 2),
    );
}

#[test]
fn searches() {
    let t = test!(searches);
    let u = t.given("u = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aé1']])");
    let s = t.given("s = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aa1']], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.find(u, 'a')", strings::find(&u, "a", ()));
    t.check("np.strings.find(u, 'a', 1)", strings::find(&u, "a", 1));
    t.check(
        "np.strings.find(u, 'b', 0, -1)",
        strings::find(&u, "b", (0, -1)),
    );
    t.check(
        "np.strings.find(u, ['b', 'b', ''])",
        strings::find(&u, ["b", "b", ""], ()),
    );
    t.check("np.strings.find(s, b'a', 0, [1, 2, 3])", {
        let a = np::array("a").astype(np::bytes_).unwrap();
        strings::find(&s, a, (0, [1, 2, 3]))
    });
    t.check(
        "np.strings.find(v, 'b', [[0], [2]])",
        strings::find(&v, "b", [[0], [2]]),
    );
    t.check("np.strings.rfind(u, 'a')", strings::rfind(&u, "a", ()));
    t.check(
        "np.strings.rfind(v, 'a', 0, 2)",
        strings::rfind(&v, "a", 0..2),
    );
    t.check("np.strings.count(u, 'a')", strings::count(&u, "a", ()));
    t.check("np.strings.count(v, 'a', 1)", strings::count(&v, "a", 1..));
    t.check("np.strings.count(u, '')", strings::count(&u, "", ()));
    t.check(
        "np.strings.startswith(u, 'a')",
        strings::startswith(&u, "a", ()),
    );
    t.check(
        "np.strings.startswith(u, 'b', 1)",
        strings::startswith(&u, "b", 1),
    );
    t.check(
        "np.strings.endswith(u, ['c', 'b', ''])",
        strings::endswith(&u, ["c", "b", ""], ()),
    );
    t.check(
        "np.strings.endswith(v, 'b', 0, 2)",
        strings::endswith(&v, "b", ..2),
    );
    t.check(
        "np.strings.index(u[0, :2], 'b')",
        strings::index(u.get(s![0, :2]).unwrap(), "b", ()),
    );
    t.check("np.strings.rindex(['abab', 'b'], 'b', end=[3, 1])", {
        strings::rindex(["abab", "b"], "b", StartEnd::new().end([3, 1]))
    });
    t.fails("np.strings.index(u, 'b')", strings::index(&u, "b", ()));
    t.fails("np.strings.rindex(v, 'b')", strings::rindex(&v, "b", ()));
    t.fails("np.strings.find(u, 'b', 1.5)", strings::find(&u, "b", 1.5));
    t.fails("np.strings.find(u, 1)", strings::find(&u, 1, ()));
    t.fails(
        "np.strings.find(u, 'b', [1, 2])",
        strings::find(&u, "b", [1, 2]),
    );
    t.check(
        "np.strings.find(u[:0], 'b')",
        strings::find(u.get(..0).unwrap(), "b", ()),
    );
}

#[test]
fn strips() {
    let t = test!(strips);
    let u = t.given("u = np.array([' ab \\t', 'xabx', '\\u2003a', '  '])");
    let s = t.given("s = np.array([' ab \\t', 'xabx', '  '], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.strip(u)", strings::strip(&u, ()));
    t.check("np.strings.strip(s)", strings::strip(&s, ()));
    t.check("np.strings.strip(v)", strings::strip(&v, ()));
    t.check("np.strings.strip(u, 'x ')", strings::strip(&u, "x "));
    t.check(
        "np.strings.strip(v, ['x', 'x', '', ' '])",
        strings::strip(&v, ["x", "x", "", " "]),
    );
    t.check("np.strings.lstrip(u)", strings::lstrip(&u, ()));
    t.check("np.strings.lstrip(u, 'x')", strings::lstrip(&u, "x"));
    t.check("np.strings.rstrip(u)", strings::rstrip(&u, ()));
    t.check("np.strings.rstrip(v, 'x')", strings::rstrip(&v, "x"));
    t.fails("np.strings.strip(1)", strings::strip(1, ()));
}

#[test]
fn replacements() {
    let t = test!(replacements);
    let u = t.given("u = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aé1']])");
    let s = t.given("s = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aa1']], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check(
        "np.strings.replace(u, 'a', 'x')",
        strings::replace(&u, "a", "x", ()),
    );
    t.check(
        "np.strings.replace(u, 'a', np.array('xyz'))",
        strings::replace(&u, "a", "xyz", ()),
    );
    t.check(
        "np.strings.replace(v, 'a', 'xyz')",
        strings::replace(&v, "a", "xyz", ()),
    );
    t.check(
        "np.strings.replace(s, b'a', b'')",
        strings::replace(&s, "a", "", ()),
    );
    t.check(
        "np.strings.replace('aaaa', 'a', np.array(['bb', '']), [[1], [2], [-1], [0]])",
        strings::replace("aaaa", "a", ["bb", ""], [[1], [2], [-1], [0]]),
    );
    t.check(
        "np.strings.replace(['ab', 'b'], '', np.array('--'), count=2)",
        strings::replace(["ab", "b"], "", "--", Replace::new().count(2)),
    );
    t.fails(
        "np.strings.replace(u, 'a', 'b', 1.0)",
        strings::replace(&u, "a", "b", 1.0),
    );
    t.fails_with(
        "np.strings.replace(1, 'a', 'b')",
        strings::replace(1, "a", "b", ()), "UFuncTypeError: ufunc 'count' did not contain a loop with signature matching types (<class 'numpy.dtypes.Int64DType'>, <class 'numpy.dtypes.StrDType'>, <class 'numpy.dtypes._PyLongDType'>, <class 'numpy.dtypes._PyLongDType'>) -> None");
    t.fails(
        "np.strings.replace(u[:0], 'a', 'b')",
        strings::replace(u.get(..0).unwrap(), "a", "b", ()),
    );
}

#[test]
fn tabs() {
    let t = test!(tabs);
    let u = t.given("u = np.array(['a\\tb', '\\t', 'ab\\n\\tc', 'abcdefghi\\t.'])");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.expandtabs(u)", strings::expandtabs(&u, ()));
    t.check("np.strings.expandtabs(u, 4)", strings::expandtabs(&u, 4));
    t.check(
        "np.strings.expandtabs(u, [0, 1, 2, 3])",
        strings::expandtabs(&u, [0, 1, 2, 3]),
    );
    t.check(
        "np.strings.expandtabs(v, [[1], [5]])",
        strings::expandtabs(&v, [[1], [5]]),
    );
    t.fails(
        "np.strings.expandtabs(u, 1.5)",
        strings::expandtabs(&u, 1.5),
    );
    t.fails(
        "np.strings.expandtabs(u[:0])",
        strings::expandtabs(u.get(..0).unwrap(), ()),
    );
}

#[test]
fn widths() {
    let t = test!(widths);
    let u = t.given("u = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aé1']])");
    let s = t.given("s = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aa1']], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.center(u, 6)", strings::center(&u, 6, ()));
    t.check(
        "np.strings.center(u, [1, 4, 5], '*')",
        strings::center(&u, [1, 4, 5], "*"),
    );
    t.check("np.strings.center(s, 7, b'*')", strings::center(&s, 7, "*"));
    t.check("np.strings.center(v, 7, '*')", strings::center(&v, 7, "*"));
    t.check("np.strings.ljust(u, 6)", strings::ljust(&u, 6, ()));
    t.check("np.strings.ljust(v, 6, 'é')", strings::ljust(&v, 6, "é"));
    t.check("np.strings.rjust(u, 0)", strings::rjust(&u, 0, ()));
    t.check(
        "np.strings.rjust('ab', [[3], [5]], fillchar=['.', '-'])",
        strings::rjust("ab", [[3], [5]], Justify::new().fillchar([".", "-"])),
    );
    t.fails(
        "np.strings.center(u, 6, '**')",
        strings::center(&u, 6, "**"),
    );
    t.fails("np.strings.center(u, 6, '')", strings::center(&u, 6, ""));
    t.fails("np.strings.ljust(u, 6.0)", strings::ljust(&u, 6.0, ()));
    t.fails_with("np.strings.rjust(1, 6)", strings::rjust(1, 6, ()), "UFuncTypeError: ufunc 'str_len' did not contain a loop with signature matching types <class 'numpy.dtypes.Int64DType'> -> None");
    t.fails(
        "np.strings.rjust(u[:0], 6)",
        strings::rjust(u.get(..0).unwrap(), 6, ()),
    );
    let n = t.given("n = np.array(['5', '-5', '+1.5', '', '--1'])");
    t.check("np.strings.zfill(n, 4)", strings::zfill(&n, 4));
    t.check(
        "np.strings.zfill(n.astype('S'), 5)",
        strings::zfill(n.astype("S").unwrap(), 5),
    );
    t.check("np.strings.zfill(n.astype('T'), [[1], [5]])", {
        strings::zfill(n.astype("T").unwrap(), [[1], [5]])
    });
    t.fails("np.strings.zfill(n, 1.5)", strings::zfill(&n, 1.5));
    t.fails("np.strings.zfill(n, '5')", strings::zfill(&n, "5"));
}

#[test]
fn partitions() {
    let t = test!(partitions);
    let u = t.given("u = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aé1']])");
    let s = t.given("s = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aa1']], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check(
        "np.strings.partition(u, 'b')",
        parts(strings::partition(&u, "b")),
    );
    t.check(
        "np.strings.partition(s, b'a')",
        parts(strings::partition(&s, "a")),
    );
    t.check(
        "np.strings.partition(v, np.array('b', 'T'))",
        parts(strings::partition(&v, "b")),
    );
    t.check(
        "np.strings.partition('a-b-c', ['-', 'a', '-b-'])",
        parts(strings::partition("a-b-c", ["-", "a", "-b-"])),
    );
    t.check(
        "np.strings.rpartition(u, 'b')",
        parts(strings::rpartition(&u, "b")),
    );
    t.check(
        "np.strings.rpartition(v, np.array('a', 'T'))",
        parts(strings::rpartition(&v, "a")),
    );
    t.check(
        "np.strings.rpartition('a-b-c', ['-', 'x'])",
        parts(strings::rpartition("a-b-c", ["-", "x"])),
    );
    t.check(
        "np.strings.partition(['ab'], 'x')",
        parts(strings::partition(["ab"], "x")),
    );
    t.fails("np.strings.partition(u, '')", strings::partition(&u, ""));
    t.fails(
        "np.strings.rpartition(v, np.array('', 'T'))",
        strings::rpartition(&v, ""),
    );
    t.fails_with("np.strings.partition(1, 'a')", strings::partition(1, "a"), "UFuncTypeError: ufunc 'find' did not contain a loop with signature matching types (<class 'numpy.dtypes.Int64DType'>, <class 'numpy.dtypes.StrDType'>, <class 'numpy.dtypes._PyLongDType'>, <class 'numpy.dtypes._PyLongDType'>) -> None");
    t.fails(
        "np.strings.partition(u[:0], 'a')",
        strings::partition(u.get(..0).unwrap(), "a"),
    );
}

#[test]
fn slices() {
    let t = test!(slices);
    let u = t.given("u = np.array(['hello', 'wörld', 'ab', ''])");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.slice(u, 2)", strings::slice(&u, 2));
    t.check("np.strings.slice(u, None)", strings::slice(&u, ..));
    t.check("np.strings.slice(u, 1, None)", strings::slice(&u, 1..));
    t.check("np.strings.slice(u, 1, 3)", strings::slice(&u, 1..3));
    t.check("np.strings.slice(u, -3, -1)", strings::slice(&u, (-3, -1)));
    t.check(
        "np.strings.slice(v, 1, 4, 2)",
        strings::slice(&v, (1, 4, 2)),
    );
    t.check(
        "np.strings.slice(u, None, None, -1)",
        strings::slice(&u, s![::-1]),
    );
    t.check(
        "np.strings.slice(v, 3, None, -1)",
        strings::slice(&v, s![3::-1]),
    );
    t.check(
        "np.strings.slice(u, [0, 1, 0, 0], [5, 2, 1, 1], [1, 1, 1, 2])",
        strings::slice(&u, ([0, 1, 0, 0], [5, 2, 1, 1], [1, 1, 1, 2])),
    );
    t.check(
        "np.strings.slice(u, None, None, [[1], [-2]])",
        strings::slice(&u, SliceBounds::new().step([[1], [-2]])),
    );
    t.check("np.strings.slice(u.astype('T')[:2], np.array([1, 2]))", {
        strings::slice(v.get(..2).unwrap(), [1, 2])
    });
    t.fails(
        "np.strings.slice(u, 0, 1, 0)",
        strings::slice(&u, (0, 1, 0)),
    );
    t.fails(
        "np.strings.slice(u, 0, 1, 1.5)",
        strings::slice(&u, (0, 1, 1.5)),
    );
    t.fails("np.strings.slice(u, 0.5, 1)", strings::slice(&u, (0.5, 1)));
    t.fails_with("np.strings.slice(3, 1)", strings::slice(3, 1), "UFuncTypeError: ufunc '_slice' did not contain a loop with signature matching types (<class 'numpy.dtypes._PyLongDType'>, <class 'numpy.dtypes.Int64DType'>, <class 'numpy.dtypes.Int64DType'>, <class 'numpy.dtypes.Int64DType'>) -> None");
    let error = strings::slice(&u, s![0, 1]).unwrap_err();
    assert_eq!(error.message(), "expected one slice, like `s![1:5]`");
}

#[test]
fn cases() {
    let t = test!(cases);
    let u = t.given("u = np.array([['hello wORLD', 'ßé'], ['ǆ', 'O\\'neill 3d']])");
    let s = t.given("s = np.array(['hello wORLD', 'x-y z', ''], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.upper(u)", strings::upper(&u));
    t.check("np.strings.upper(s)", strings::upper(&s));
    t.check("np.strings.upper(v)", strings::upper(&v));
    t.check("np.strings.lower(u)", strings::lower(&u));
    t.check("np.strings.lower(s)", strings::lower(&s));
    t.check("np.strings.swapcase(u)", strings::swapcase(&u));
    t.check("np.strings.swapcase(s)", strings::swapcase(&s));
    t.check("np.strings.capitalize(u)", strings::capitalize(&u));
    t.check("np.strings.capitalize(v)", strings::capitalize(&v));
    t.check("np.strings.title(u)", strings::title(&u));
    t.check("np.strings.title(s)", strings::title(&s));
    t.check(
        "np.strings.title(u[:0])",
        strings::title(u.get(..0).unwrap()),
    );
    t.check("np.strings.upper('a')", strings::upper("a"));
    t.fails("np.strings.upper(5)", strings::upper(5));
}

#[test]
fn codecs() {
    let t = test!(codecs);
    let u = t.given("u = np.array([['aé', 'b'], ['', '€x']])");
    let b = t.given("b = np.array([[b'a\\xc3\\xa9', b'\\xffb\\xe2\\x82']])");
    let codec = |encoding, errors| Codec::new().encoding(encoding).errors(errors);
    t.check("np.strings.encode(u)", strings::encode(&u, ()));
    t.check(
        "np.strings.encode(u.astype('T'))",
        strings::encode(u.astype("T").unwrap(), ()),
    );
    t.check("np.strings.encode(u[:, 0], 'latin-1')", {
        strings::encode(u.get(s![:, 0]).unwrap(), Encoding::Latin1)
    });
    t.check("np.strings.encode(u, 'ascii', 'ignore')", {
        strings::encode(&u, codec(Encoding::Ascii, OnError::Ignore))
    });
    t.check("np.strings.encode(u, 'latin-1', 'replace')", {
        strings::encode(&u, codec(Encoding::Latin1, OnError::Replace))
    });
    t.check("np.strings.encode(u, 'ascii', 'backslashreplace')", {
        strings::encode(&u, codec(Encoding::Ascii, OnError::BackslashReplace))
    });
    t.check("np.strings.encode(u, 'ascii', 'xmlcharrefreplace')", {
        strings::encode(&u, codec(Encoding::Ascii, OnError::XmlCharRefReplace))
    });
    t.fails(
        "np.strings.encode(u, 'ascii')",
        strings::encode(&u, Encoding::Ascii),
    );
    t.fails(
        "np.strings.encode(u, 'latin-1')",
        strings::encode(&u, Encoding::Latin1),
    );
    t.fails(
        "np.strings.encode('aéé', 'ascii')",
        strings::encode("aéé", Encoding::Ascii),
    );
    t.fails("np.strings.encode(b)", strings::encode(&b, ()));
    t.fails("np.strings.encode(1)", strings::encode(1, ()));
    t.check(
        "np.strings.encode(u[:0])",
        strings::encode(u.get(..0).unwrap(), ()),
    );

    t.check(
        "np.strings.decode(b[:, 0])",
        strings::decode(b.get(s![:, 0]).unwrap(), ()),
    );
    t.check(
        "np.strings.decode(b, 'latin-1')",
        strings::decode(&b, Encoding::Latin1),
    );
    t.check("np.strings.decode(b, 'utf-8', 'ignore')", {
        strings::decode(&b, codec(Encoding::Utf8, OnError::Ignore))
    });
    t.check("np.strings.decode(b, 'utf-8', 'replace')", {
        strings::decode(&b, codec(Encoding::Utf8, OnError::Replace))
    });
    t.check("np.strings.decode(b, 'ascii', 'replace')", {
        strings::decode(&b, codec(Encoding::Ascii, OnError::Replace))
    });
    t.check("np.strings.decode(b, 'ascii', 'backslashreplace')", {
        strings::decode(&b, codec(Encoding::Ascii, OnError::BackslashReplace))
    });
    t.fails("np.strings.decode(b)", strings::decode(&b, ()));
    t.fails("np.strings.decode(b[0, 1:], 'ascii')", {
        strings::decode(b.get(s![0, 1:]).unwrap(), Encoding::Ascii)
    });
    let ends = t.given("ends = np.array([b'ab\\xe2\\x82'])");
    t.fails("np.strings.decode(ends)", strings::decode(&ends, ()));
    let middle = t.given("middle = np.array([b'\\xe2\\x82x'])");
    t.fails("np.strings.decode(middle)", strings::decode(&middle, ()));
    t.fails("np.strings.decode(u)", strings::decode(&u, ()));
    t.fails("np.strings.decode(1)", strings::decode(1, ()));
    t.check(
        "np.strings.decode(b[:0])",
        strings::decode(b.get(..0).unwrap(), ()),
    );
}

#[test]
fn translations() {
    let t = test!(translations);
    let u = t.given("u = np.array([['hello', 'world'], ['', 'é-x']])");
    let table = strings::maketrans("lé", "1e").unwrap().delete("o-");
    t.check(
        "np.strings.translate(u, str.maketrans('lé', '1e', 'o-'))",
        strings::translate(&u, &table),
    );
    t.check(
        "np.strings.translate(u.astype('T'), str.maketrans('lé', '1e', 'o-'))",
        { strings::translate(u.astype("T").unwrap(), &table) },
    );
    t.check(
        "np.strings.translate(np.array([b'hello']), bytes.maketrans(b'l', b'1'), b'o')",
        {
            let table = strings::maketrans("l", "1").unwrap().delete("o");
            strings::translate(np::array(["hello"]).astype("S").unwrap(), &table)
        },
    );
    t.fails("str.maketrans('ab', 'c')", strings::maketrans("ab", "c"));
    t.fails("np.strings.translate(1, {})", strings::translate(1, &table));
}

#[test]
fn placeholders_for_numbers() {
    let t = test!(placeholders_for_numbers);
    let any = t.given(
        "any = np.array(['%d', '%5d|', '%-5d|', '%05d', '%+d', '% d', '%+05d', '% 05d', '%.4d', \
         '%8.4d|', '%08.4d', '%-08.4d|', '%i', '%u', '%ld', '%f', '%.0f', '%#.0f', '%.12f', \
         '%10.3f|', '%-10.3f|', '%010.3f', '%+.2f', '% .1f', '%F', '%e', '%.0e', '%#.0e', '%E', \
         '%14.3e|', '%g', '%.3g', '%#g', '%#.3g', '%.0g', '%G', '%#G', '%.10g', '%s', '%12s|', \
         '%-12s|', '%.2s|', '%9.2s|', '%%', '100%% %d', '%d%%'])",
    );
    let ints = t.given("ints = np.array([[0], [7], [-42], [123456789], [-2**63]])");
    t.check("np.strings.mod(any, ints)", strings::mod_(&any, &ints));
    let floats = t.given(
        "floats = np.array([[0.0], [-0.0], [0.5], [2.5], [-1.75], [1e-5], [0.00012345], [999999.5], \
         [1234567.891], [1e22], [-1.7976931348623157e308], [5e-324]])",
    );
    t.check("np.strings.mod(any, floats)", strings::mod_(&any, &floats));
    let single = t.given("single = np.array([[0.1], [3e10]], 'f4')");
    t.check("np.strings.mod(any, single)", strings::mod_(&any, &single));
    t.check("np.strings.mod(any, True)", strings::mod_(&any, true));

    let special = t.given(
        "special = np.array(['%f', '%8.2f|', '%08.2f', '%+e', '%G', '%#g', '% F', '%-6g|', '%s'])",
    );
    let odd = t.given("odd = np.array([[np.inf], [-np.inf], [np.nan]])");
    t.check(
        "np.strings.mod(special, odd)",
        strings::mod_(&special, &odd),
    );

    let bases = t.given(
        "bases = np.array(['%x', '%X', '%o', '%#x', '%#X', '%#o', '%08x', '%#08x', '%#.6x', \
         '%-#8x|', '%+x', '%.4X'])",
    );
    t.check("np.strings.mod(bases, ints)", strings::mod_(&bases, &ints));
    let large = t.given("large = np.array([[2**64 - 1]], 'u8')");
    t.check(
        "np.strings.mod(bases, large)",
        strings::mod_(&bases, &large),
    );
    t.check("np.strings.mod(any, large)", strings::mod_(&any, &large));
}

#[test]
fn placeholders() {
    use np::strings::mod_;
    let t = test!(placeholders);
    let u = t.given("u = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aé1']])");
    let s = t.given("s = np.array([['abc', 'a1b', ''], [' ab', 'ABA', 'aa1']], 'S')");
    let v = t.given("v = u.astype('T')");
    t.check("np.strings.mod('<%5s>', u)", mod_("<%5s>", &u));
    t.check("np.strings.mod('<%-5.2s>', v)", mod_("<%-5.2s>", &v));
    t.check("np.strings.mod('<%s>', s)", mod_("<%s>", &s));
    t.check(
        "np.strings.mod(b'<%5s>', s)",
        mod_(np::array("<%5s>").astype("S").unwrap(), &s),
    );
    t.check(
        "np.strings.mod(b'%d|%%', [5, 10])",
        mod_(np::array("%d|%%").astype("S").unwrap(), [5, 10]),
    );
    t.check("np.strings.mod(np.array('%d%%', 'T'), [5, 10])", {
        mod_(np::array("%d%%").astype("T").unwrap(), [5, 10])
    });
    t.check("np.strings.mod('%c', [65, 233])", mod_("%c", [65, 233]));
    let templates = t.given("templates = np.array(['<%c', '%c'], 'T')");
    t.check("np.strings.mod(templates, 0)", mod_(&templates, 0));
    t.check(
        "np.strings.mod('%3c|', ['a', 'é'])",
        mod_("%3c|", ["a", "é"]),
    );
    t.check("np.strings.mod('%s', [1 + 2j, 3j])", {
        mod_(
            "%s",
            [np::complex128::new(1.0, 2.0), np::complex128::new(0.0, 3.0)],
        )
    });
    t.check(
        "np.strings.mod('%.1f', [1 + 2j])",
        mod_("%.1f", [np::complex128::new(1.0, 2.0)]),
    );
    let days = t.given("days = np.array(['2024-02-29', 'NaT'], 'M8[D]')");
    t.check("np.strings.mod('on %s', days)", mod_("on %s", &days));
    let spans = t.given("spans = np.array([5, -1], 'm8[h]')");
    t.check("np.strings.mod('%s', spans)", mod_("%s", &spans));
    let records = t.given("records = np.array([(1, 2.5, 'x'), (2, -1.0, 'yz')], [('n', 'i4'), ('v', 'f8'), ('s', 'U2')])");
    t.check(
        "np.strings.mod('%(s)s: %(n)03d %(v)+.1f %(n)d', records)",
        { mod_("%(s)s: %(n)03d %(v)+.1f %(n)d", &records) },
    );
    t.check("np.strings.mod('%s', records)", mod_("%s", &records));
    t.check("np.strings.mod('abc', 5)", mod_("abc", 5));
    t.check("np.strings.mod(u[:0], 5)", mod_(u.get(..0).unwrap(), 5));

    t.check(
        "np.array(['a: 1', 'b: 2'])",
        mod_("%s: %d", (["a", "b"], [1, 2])),
    );
    t.check(
        "np.array(['1.50|   2'])",
        mod_("%.*f|%*d", (2, [1.5], 4, 2)),
    );
    t.check("np.array(['3   |'])", mod_("%*d|", (-4, [3])));

    t.fails("np.strings.mod('abc', 'x')", mod_("abc", "x"));
    t.fails("np.strings.mod('%s %s', 1)", mod_("%s %s", 1));
    t.fails("np.strings.mod('%d', 'x')", mod_("%d", "x"));
    t.fails("np.strings.mod('%d', np.inf)", mod_("%d", f64::INFINITY));
    t.fails("np.strings.mod('%d', np.nan)", mod_("%d", f64::NAN));
    t.fails("np.strings.mod('%d', days)", mod_("%d", &days));
    t.fails("np.strings.mod('%x', 1.5)", mod_("%x", 1.5));
    t.fails("np.strings.mod('%o', True)", mod_("%o", true));
    t.fails("np.strings.mod('%f', 'x')", mod_("%f", "x"));
    t.fails("np.strings.mod('%i', 'a')", mod_("%i", "a"));
    t.fails("np.strings.mod('%c', 'ab')", mod_("%c", "ab"));
    t.fails("np.strings.mod('%c', -1)", mod_("%c", -1));
    t.fails("np.strings.mod('%c', 1.0)", mod_("%c", 1.0));
    t.fails("np.strings.mod('%y', 1)", mod_("%y", 1));
    t.fails("np.strings.mod('é%5é', 1)", mod_("é%5é", 1));
    t.fails("np.strings.mod('%', 1)", mod_("%", 1));
    t.fails("np.strings.mod('%5', 1)", mod_("%5", 1));
    t.fails("np.strings.mod('%(a', 1)", mod_("%(a", 1));
    t.fails_with(
        "np.strings.mod('%*d', 1)",
        mod_("%*d", 1),
        "TypeError: not enough arguments for format string",
    );
    t.fails(
        "np.strings.mod('%99999999999999999999d', 1)",
        mod_("%99999999999999999999d", 1),
    );
    t.fails(
        "np.strings.mod('%.99999999999d', 1)",
        mod_("%.99999999999d", 1),
    );
    t.fails("np.strings.mod('%(z)s', records)", mod_("%(z)s", &records));
    t.fails("np.strings.mod(5, 1)", mod_(5, 1));
    t.fails(
        "np.strings.mod(['a', 'b'], [1, 2, 3])",
        mod_(["a", "b"], [1, 2, 3]),
    );
    t.fails("'%d' % (1, 2)", mod_("%d", (1, 2)));
    t.fails("'%d %d' % (1,)", mod_("%d %d", (1,)));
    t.fails("'%(a)d' % (1, 2)", mod_("%(a)d", (1, 2)));
    t.fails_with(
        "np.strings.mod('%(a)d', 1)",
        mod_("%(a)d", 1),
        "TypeError: format requires a mapping",
    );
    let bytes = |template| np::array(template).astype("S").unwrap();
    t.fails("np.strings.mod(b'%c', 300)", mod_(bytes("%c"), 300));
    t.fails("np.strings.mod(b'%i', b'a')", mod_(bytes("%i"), bytes("a")));
    t.fails("np.strings.mod(b'%u', b'a')", mod_(bytes("%u"), bytes("a")));
    t.fails("np.strings.mod(b'%f', b'a')", mod_(bytes("%f"), bytes("a")));
    t.fails("np.strings.mod(b'a', b'a')", mod_(bytes("a"), bytes("a")));
}
