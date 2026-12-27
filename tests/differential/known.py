"""Differences between NumPy and rustynumpy that are intended.

Each entry has a pattern for the code, one for the difference that it makes, and the
reason. docs/DEVIATIONS.md explains them. Make the patterns as narrow as possible: they
hide whatever they match.
"""

import re

LONG_DOUBLES = r"(longdouble|longcomplex|clongdouble|float128|complex256|'[<>=|]?[gG]'|c32|f16\b)"

KNOWN = [
    # The comment `# exact` is for code in which the size and the precision make no difference.
    (r"(?s)^(?!.*# exact).*" + LONG_DOUBLES, r"^(?!error|message)", "long double is the same as double"),
    (LONG_DOUBLES, r"float128|complex256|f16|c32", "long double has the name of double"),
    (
        r"genfromtxt\(",
        r"^dtype: .* instead of .*(float128|<f16)|^strides: "
        r"|^warnings: \[\('RuntimeWarning', 'overflow encountered in conversion from string'\)",
        "genfromtxt tries long double for numbers that Python does not understand",
    ),
    (
        r"arange\(",
        r"^error: ValueError: Maximum allowed size exceeded, but NumPy has a result",
        "NumPy returns empty arrays if the length does not fit into an integer",
    ),
    (r"\.at\(", r"iterator write flag set is read-only", "NumPy writes to read-only arrays"),
    (
        r"__array_finalize__",
        r"^length: seen has \d+ items instead of \d+",
        "classes of arrays do not see the copies that functions make for themselves",
    ),
    (
        r"\.(real|imag) = |\.?(round|around)\(",
        r"^error: ValueError: assignment destination is read-only",
        "NumPy writes to read-only arrays without dimensions",
    ),
    (
        r"",
        r"instead of ['\"]?(SystemError|.* returned a result with an exception set)",
        "NumPy returns a result and an exception",
    ),
    (
        r"",
        r"^value: .* is (np\.\w+\()?b?'<?r[a-z.]*'\)? instead of (np\.\w+\()?b?'<?n[a-z.]*'",
        "the name of the package is not the same where a text is cut off",
    ),
    (
        r"",
        r"^dtype: .* instead of .*np\.str_\(|^(message|value): .*\b(dtype|field|KeyError)\b.* instead of .*np\.str_\(",
        "the names of fields are plain strings",
    ),
    (
        r"partition\(.*order=",
        r"^dtype: a\.dtype is .* instead of dtype\(\{'names'",
        "if it fails, NumPy leaves the array with the dtype that has the fields in another order",
    ),
    (
        r"np\.power.*-|-.*np\.power|\*\*=",
        r"^value: .* is (np\.(u?int\d+\(0\)|float\d+\(0\.0\)|False_)|'0') instead of",
        "after an error, NumPy leaves uninitialised memory in the output",
    ),
    (
        r"fromstring\(.*count=",
        r"^value: .* is np\.(\w+\((0|0\.0|0j)\)|False_) instead of",
        "if there are not enough numbers, the rest is uninitialised memory in NumPy",
    ),
    (
        r"np\.(isfinite|isinf|isnan|signbit)\((.*out=|a\[)",
        r"^value: ",
        "with a strided output, NumPy only writes some of the results if there are more than 16",
    ),
    (
        r"np\.vecmat\((?s:.)*out=",
        r"^value: (the result|out|a)\[",
        "NumPy writes products of complex numbers to the wrong places of a strided output",
    ),
    (
        r"\.at\(",
        r"instead of 'cannot reshape array of size \d+ into shape",
        "NumPy reads the shape of the operand from beside a list if it has more axes than the array",
    ),
    (
        r"(frompyfunc|vectorize)\((lambda x: )?(repr|str)\b",
        r"^(warnings: .*'|error: (none instead of )?RuntimeWarning: )"
        r"invalid value encountered in (repr|str|<lambda>|_?func) \(vectorized\)",
        "Python's repr of floats also looks at the unused half of a vector register",
    ),
    # Indexing
    (
        r"(arange|tri|_indices)\(",
        r"^error: ValueError: array is too big; .* maximum possible size\., but NumPy has a result",
        "a length that does not fit into an integer is undefined in C and gives an empty array",
    ),
    (
        r"\.flat\b",
        r"(is (a builtins\.str )?['\"]|^error: )IndexError: index (\d+) is out of bounds for size \3\b",
        "the current element of an iterator that is at the end is memory behind the array",
    ),
    (
        r"\.flat\b",
        r"ValueError: Cannot convert from specific units to generic units in NumPy datetimes or timedeltas'? "
        r"instead of '?IndexError: index -?\d+ is out of bounds",
        "NumPy goes on without a function for the cast, and crashes unless the first index is wrong",
    ),
    (
        r"(?s)'[cf]_index'.*(itviews|'ndim'|'shape')",
        r"(is \(1,\) instead of \(1(, 1)+\)|^value: .* is 1 instead of [2-9]\b)",
        "NumPy does not set the strides of the index if there is one element, but compares them",
    ),
    (
        r"(?s)'iterrange', \((\d+), \1\)\).*\breset\).*\bcopy\)",
        r"^value: ",
        "with an empty range, a copy of an iterator shows the elements in the buffers of the original",
    ),
    (
        r"diagonal\([^)]*-2147483648\)",
        r"^shape: .* is \(.*0,?\) instead of ",
        "the length of this diagonal overflows, and NumPy takes elements from outside of the array",
    ),
    (
        r"\b(take|put|choose|ravel_multi_index)\(",
        r"^(error|message): ValueError: \"?integer clipmode must be RAISE, WRAP, or CLIP .* instead of ",
        "NumPy goes on after this error, and often finds another one",
    ),
    # Objects that change the array or the iterator when they are converted
    (
        r"Index\(-?\d+, lambda: setattr\(a, 'shape'",
        r"^(value|shape|error|message|strides): ",
        "NumPy uses the old shape for one part of the index, and the new one for the rest",
    ),
    (
        r"lambda: a\.setflags\(write=False\)",
        r"\bread-only\b|^warnings: \[\] instead of |^value: a\[",
        "NumPy does not notice, or uses another message, if an array becomes read-only so late",
    ),
    (
        r"\b(take|place|putmask|put)\(.*Index\(-?\d+, lambda: a\.",
        r"^(value|type): |^error: none instead of ValueError: [\w -]+ is read-only|^flags: those of a ",
        "NumPy copies arrays with gaps before it converts the other arguments",
    ),
    (
        r"'multi_index', \(.*lambda: it\.remove_axis",
        r"Wrong number of indices",
        "NumPy ignores the last indices if an axis has been removed",
    ),
    (
        r"(f\[[^\]]*:|f\.__setitem__, .*)Index\(-?\d+, lambda: next\(f\)\)",
        r"StopIteration|'ValueError: Error setting single item of array\.' instead of ",
        "NumPy goes back to the first element before it converts a value, or the bounds of a slice",
    ),
    # Making arrays
    (
        r"(?s)rational.*\.byteswap\(",
        r"^value: .* is rational\(.*\) instead of rational\(",
        "NumPy's test type for rational numbers does not swap bytes in place",
    ),
    (
        r"(?s)(?=.*('[FAK]'|asfortranarray|require|\.T\b|transpose|swapaxes|moveaxis))"
        r"(?=.*(astype\(|dtype=|, )(np\.dtype\()?"
        r"(\((np\.\w+|'[^']*'|[a-z]\w*), [(\[]?\d|'(\d+|\([\d, ]+\))[<>=|]?[A-Za-z]\w*'))",
        r"^(value|type): ",
        "NumPy writes subarrays in one piece in Fortran order, over each other",
    ),
    (
        r"promote_types|result_type",
        r"^dtype: .*\.itemsize is \d+ instead of \d+ \((.*, \(\d+,.*), \1\)$",
        "NumPy does not change the size of a subarray dtype with its base, so that fields overlap",
    ),
    (
        r"__array_struct__",
        r"^dtype: .*\.itemsize is \d+ instead of \d+ \(dtype\('[<>]U\d+'\), dtype\('[<>]U\d+'\)\)"
        r"|^message: .*(<U\d+.* instead of .*<U\d+|unsupported format \d+w)",
        "NumPy takes the bytes of text for characters, and reads what comes after the array",
    ),
    (
        r"\.__buffer__\(\d+\)",
        r"^(error: RuntimeError: |message: .* is ')The PEP 3118 buffer has no dimensions and is smaller",
        "NumPy reads the item of a buffer that has none",
    ),
    # Arrays
    (
        r"(?s)def __array_finalize__\(self, obj\):\s+__log__\.append",
        r"^value: .*\[\d+\]\[2\]\[\d+\] is -?\d+ instead of -?\d+",
        "while NumPy transposes an array, the new one has the strides of an array without gaps",
    ),
    (
        r"(?s)(?=.*\('[^']+', ?[\d(])(?=.*(order=|, '[FAK]'|asfortran|moveaxis|transpose|\.T\b|\[::))",
        r"^value: ",
        "in Fortran order, NumPy writes elements of subarrays over each other, and not everywhere",
    ),
    (
        r"\.resize\(.*-",
        r"ValueError: '?negative dimensions not allowed'?(, but NumPy has a result$| instead of)",
        "if there is a zero before it, NumPy accepts a negative length",
    ),
    (
        r"repeat\(.*-(2 ?\*\* ?63|9223372036854775808)",
        r"^error: ValueError: negative dimensions are not allowed, but NumPy has a result",
        "NumPy multiplies with a negative number of repetitions, which can give zero",
    ),
    (
        r"\(.*(offset=.*-\d|strides=)",
        r"^(error|message): TypeError: '?buffer is too small for requested array'?(, but NumPy has a result| instead of )",
        "np.ndarray() accepts a negative offset, and any strides if the buffer is empty",
    ),
    (
        r"__array_interface__",
        r"ValueError: '?the buffer in __array_interface__ is too small for its shape and strides",
        "NumPy reads what comes after the buffer",
    ),
    (
        r"ndarray\(.*2 ?\*\* ?63|\w+\(.*strides=.*2 ?\*\* ?63",
        r"ValueError: '?strides is incompatible with shape of requested array and size of buffer",
        "the product of the strides and the shape overflows in np.ndarray()",
    ),
    (
        r"'O'|object|buf",
        r"^error: ValueError: cannot create an OBJECT array from memory buffer, but NumPy has a result",
        "np.ndarray() takes any bytes for references",
    ),
    (
        r"np\.ndarray\b",
        r"itemsize is \d+ instead of \d+ \(dtype\('<?[US]\d+'\), dtype\('<?[US]\d+'\)\)$",
        "the name of the package in the text of a class is longer",
    ),
    (
        r"np\.format_float_\w+\(.*trim=np\.",
        r"^message: TypeError: .if supplied, trim must be .* found ` +<class '",
        "the name of the package in the text of a class is longer",
    ),
    (
        r"recarray|np\.rec",
        r"^(value|message): .*dtype=\(numpy\.record, .* instead of .*dtype=\(numpy\.record, ",
        "the name of the package is longer, so that lines are broken earlier",
    ),
    (
        r"np\.(as)?matrix",
        r"^(shape: that of .* is \(\d+, \d+, \d+\)|length: .* has 3 items) instead of (\(\d+, \d+\)|2)$",
        "NumPy writes to memory behind the shapes of transposed matrices with three dimensions",
    ),
    (
        r"user_array\.container",
        r"itemsize is \d+ instead of \d+ \(dtype\('[<>]U\d+'\), dtype\('[<>]U\d+'\)\)$",
        "NumPy reads memory behind the strings of objects with __array_struct__",
    ),
    # Strings
    (
        r"char\.chararray\((\([^()]*\)|[^(),]*)(, [^(),]*){0,2}\)",
        r"^value: ",
        "a chararray without a buffer is uninitialised memory",
    ),
    (
        r"char\.chararray\([^)]*\)?, (0|False)\b",
        r"^(strides: .* instead of \(0(, 0)*,?\)$|value: .* is np\.(bytes|str)_\(b?''\) instead of)",
        "NumPy uses the strides for elements without a size for new elements with one",
    ),
    (
        r"(?s)(?=.*'>i[48]')(?=.*('T'|StringDType))"
        r"(?=.*(multiply|\) \* \(|center|just|zfill|find|index|count|swith|replace|expandtabs|slice))",
        r"",
        "NumPy ignores the byte order of integers in functions for StringDType",
    ),
    (
        r"StringDType|'T'",
        r"(?s)^message: \w+: ['\"](.*(?:string|parse) \")(.*)(\".*)['\"] instead of ['\"]\1\2.+\3['\"]$",
        "NumPy also shows the memory behind the string",
    ),
    (
        r"(?s)(?=.*('T'|StringDType))"
        r"(?=.*(\b(\w+)(\.flat|\[[^\n]*\])+ (= \3\b|[-+*]= )|np\.(place|putmask)\((\w+), [^\n]*\b\7\b))",
        r"^(value|type): .* instead of ''( |$)|(int\(\) with base 10|convert string to float): ''$",
        "NumPy loses short strings of StringDType that are copied onto themselves",
    ),
    (
        # The same through a view of the array.
        r"(?s)(?=.*(StringDType|'T'))(?=.*\bb = a(\n|[.\[]))(?=.*(\b[ab](\.flat)?\[[^\n]*\] = [ab]\b|np\.(put|putmask|copyto)\())",
        r"^value: .* instead of ''( |$)",
        "NumPy loses short strings of StringDType that are copied onto themselves",
    ),
    (
        r"(?s)(?=.*(StringDType|'T'))(?=.*\.accumulate\((\w[^,()]*)(, [^()]*)?, out=\2\))",
        r"^(value|type): ",
        "NumPy loses strings of StringDType that are copied onto themselves",
    ),
    (
        r"(?s)(StringDType|'T').*\b(nan)?cum\w+\(.*\bout=a\b(?!\[)",
        r"^value: ",
        "the same happens to the first one if a running total is written to its input",
    ),
    (
        r"(?s)multiply\(.*2 ?\*\* ?6[23]",
        r"^value: out\[.*\] is .* instead of ''( |$)",
        "NumPy removes the old string of an output before it allocates memory for the new one",
    ),
    (
        r"(?s)(?=.*argsort\(.*axis=None)(?=.*(StringDType|'T'))",
        r"^value: the result",
        "NumPy looks for the strings of a flattened copy in the memory of the original",
    ),
    (
        r"(?s)(?=.*na_object)(?=.*(unique_values|sorted=False))",
        r"^(value|type): the result\[",
        "the order of unique values depends on the address of missing ones",
    ),
    # Linear algebra
    (
        r"np\.(inf|nan)",
        r"^warnings: \[(.*)\] instead of "
        r"\[\1(?:(?:, )?\('RuntimeWarning', 'invalid value encountered in (?:dot|matmul|matvec|vecmat)'\))+\]$",
        "OpenBLAS also raises flags for numbers that are not part of the result",
    ),
    (
        r"(?s)^with np\.errstate\([^)]*\b(all|invalid)='(raise|print)'.*np\.(inf|nan)",
        r"^(error: (none|\w+Warning: .*) instead of FloatingPointError: |output: '' instead of 'Warning: )"
        r"invalid value encountered in (dot|matmul|matvec|vecmat)\b",
        "the same flags raise an exception or are printed inside of np.errstate",
    ),
    (
        r"(?s)^(?=.*np\.inf)(?=.*np\.nan)",
        r"^warnings: \[\('RuntimeWarning', 'invalid value encountered in (?:dot|matmul|matvec|vecmat)'\)\] instead of \[\]$",
        "it depends on the order of a sum whether infinities meet before one of them meets NaN",
    ),
    (
        r"(?s)np\.inf.*np\.linalg\.(inv|solve|det)\(",
        r"^error: (none instead of )?LinAlgError: Singular matrix|^value: the result.* is np\.(True|False)_ instead of",
        "infinities can turn to NaN, and OpenBLAS does not find the largest number of a column with NaN",
    ),
    # Random numbers
    (
        r"np\.ma\.a.*\n?.*\.(shuffle|permutation)\(",
        r"^value: ",
        "NumPy swaps masked elements by way of uninitialised memory",
    ),
    (
        r"\b(integers|randint)\(",
        r"^error: ValueError: Output size .* is not compatible with .*, but NumPy has a result",
        "NumPy reads bounds from arrays without elements",
    ),
    (
        r"\bout=",
        r"^error: TypeError: Supplied output must be an array, not '\w+' instead of ValueError: Supplied",
        "NumPy reads the flags of any object as if it was an array",
    ),
    (
        r"\b(PCG64(DXSM)?|MT19937|Philox|SFC64|SeedSequence|RandomState|default_rng|seed)\((None)?\)",
        r"^value: ",
        "generators without a seed are different each time",
    ),
    (r"\.ctypes\b", r"_frozen_importlib\.interface", "NumPy's class has the name of the module that imports it"),
]

_COMPILED = [(re.compile(code), re.compile(difference), why) for code, difference, why in KNOWN]


def reason(code, difference):
    """Returns why a difference is intended, or None."""
    for code_pattern, difference_pattern, why in _COMPILED:
        if code_pattern.search(code) and difference_pattern.search(difference):
            return why
    return None
