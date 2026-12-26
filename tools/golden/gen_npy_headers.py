"""Headers of `.npy` files: every kind of literal in them, right and wrong ones, and the dtypes
they describe.

Messages of `ast.literal_eval` that end in the address of an object are recorded without it.
Expressions that are valid in Python but have parts that no literal has (`a * b`, `f(x)`) are
recorded as "rejected" only.
"""

import ast
import io
import random
import re
import warnings

import golden
from golden import *
import numpy as np
import numpy.lib._format_impl as impl
from numpy.lib import format as fmt

g = Golden("core", "npy_headers", duplicates="skip")
rng = random.Random(20260301)


def clean(e):
    text = re.sub(r" object at 0x[0-9a-f]+>", " object>", str(e))
    return type(e)(text) if text != str(e) else e


def read(version, text, limit=10000):
    major = version[0]
    head = len(text).to_bytes(2 if major == 1 else 4, "little") + text
    try:
        read = {1: fmt.read_array_header_1_0, 2: fmt.read_array_header_2_0}.get(major)
        if read is None:
            return impl._read_array_header(io.BytesIO(head), version, limit)
        return read(io.BytesIO(head), limit)
    except ValueError as e:
        if type(e) is not ValueError:
            raise
        raise clean(e) from None


def rejected(version, text):
    try:
        read(version, text)
    except ValueError:
        return True


ALLOWED = (ast.Expression, ast.Constant, ast.UnaryOp, ast.UAdd, ast.USub, ast.BinOp, ast.Add,
           ast.Sub, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Load, ast.Name, ast.JoinedStr)


def is_simple(text):
    """Has the text only syntax that our parser knows?"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(text.lstrip(" \t"), mode="eval")
        except (SyntaxError, ValueError, MemoryError):
            return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if node.args or node.keywords or not isinstance(node.func, ast.Name):
                return False
        elif isinstance(node, ast.Dict) and None in node.keys:
            return False
        elif not isinstance(node, ALLOWED):
            return False
    return True


def read_repr(version, text):
    """The result as text, for dtypes that golden files have no form for."""
    shape, fortran, dtype = read(version, text)
    return shape, fortran, repr(dtype)


def recordable(version, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            golden.encode_dtype(read(version, data)[2])
        except golden.Unencodable:
            return False
        except Exception:
            pass
        return True


def header(text, versions=((1, 0),)):
    for version in versions:
        try:
            data = text.encode("latin1" if version < (3, 0) else "utf8")
        except UnicodeEncodeError:
            continue
        if is_simple(text) is False:
            g.case("rejected", rejected, version, data)
        elif not recordable(version, data):
            g.case("header_repr", read_repr, version, data)
        else:
            g.case("header", read, version, data)


BOTH = ((1, 0), (3, 0))


def full(descr="'<f8'", fortran="False", shape="(3,)"):
    return f"{{'descr': {descr}, 'fortran_order': {fortran}, 'shape': {shape}, }}  \n"


for shape in """(3L,)|(3L, 4l)|(3 L,)|(3)|[3]|(3,-1)|(2.0,)|(3,|3|()|(0x10,)|(1_0,)|(+3,)|(--3,)
(99999999999999999999,)|(3,)+(4,)|(1+2,)|(1+2j,)|(x,)|(None,)|(03,)|(0,)|(00,)|('a',)|(3j,)|(...,)
(1e400,)|set()|{1,2}|(3,)L|(3LL,)|(3L4,)|(-0,)|(  )|(3,,)|((3,),)|(0b11L, 0o17L)|(1,2,3)|(3L\t,\t4)
(3\tL,)|( 3 , 4 )|(1.L,)|(3,4,)""".replace("\n", "|").split("|"):
    header(full(shape=shape), BOTH)
header(full(shape="(3\n,4)"), BOTH)
header(full(shape="(3,#c\n 4)"), BOTH)
for fortran in ["True", "false", "0", "None", "'a'", "1==1", "1L", "True L"]:
    header(full(fortran=fortran), BOTH)

descrs = r"""'x'|'<f8' '<i4'|b'<f8'|'\x3cf8'|r'<f8'|u'<f8'|f'<f8'|None|5|[]|[('a','<f8')]|('<f8',)
[('a','<f8'),('a','<i4')]|[('','<f8')]|[('','|V4'),('a','<f8')]|[(('t','a'),'<f8')]|[('a',)]|()
[('a','<f8',(2,),3)]|[('a','<f8',2)]|[('a','<f8',(-1,))]|[(1,'<f8')]|('<f8',(3,))|('<f8',3)|'O'
('<f8','<i8')|['ab','cd']|{'ab':1}|{'ab'}|[None]|[1]|[1.5]|'i4,i4'|'<f8,'|[['a','<f8']]|'V0'|'S'
[('a',[('b','<i2')],(2,))]|'S99999999999'|[(('t','a','b'),'<f8')]|[(('t',),'<f8')]|'<é8'|'|b1'
'float64'|'datetime64[3ns]'|'<M8[xx]'|''|b''|[(b'a','<f8')]|'T'|[('a',('<f8',(2,)))]|'<i3'|'>c8'
('<f8',{'a':1})|('<f8',None)|('<f8','zz')|('<f8',[2,3])|('<f8',[('a','i4')])|('<f8',2.0)|'<f8 '
('<f8',(2.0,))|('<f8',True)|('<f8',(True,))|('<f8',('a',))|('<f8',b'<f8')|('<f8',(1099511627776,))
('<f8',1180591620717411303424)|('<f8',[])|('V8',[('a','i4')])|('S0',3)|('S',3)|('U',3)|('<f8',())
('V8',[('a','i4'),('b','i4')])|('V8',[('a','i4'),(('t','b'),'i2',(2,))])|('<f8',(3,(2,)))|('V',7)
('<f8','(3,)i2')|('V8',{'names':['a'],'formats':['<i8']})|('V8',{'a':('<i4',4)})|('V8','<f8')
('V8',{'names':['a','b'],'formats':['<i2','<i2'],'offsets':[6,0]})|('S0',(3,))|('S0',[('a','i4')])
('V12',{'names':['a','b'],'formats':['<i2','<i8'],'offsets':[0,4],'itemsize':12})|(('<f8',2),3)
('V16',{'names':['a','b'],'formats':['<i2','<i8'],'aligned':True,'titles':['t',None]})|'V'|'<U0'
[('a','<f8',())]|[('a','<f8',None)]|[('a','S',3)]|[('','|V0')]|[('','|V4')]|[('','|V4',(2,))]
[('',[('a','<i2')])]|[(('t',''),'<i2')]|[(('',''),'<i2')]|[((None,'a'),'<i2')]|[(('a','a'),'<i2')]
[(('a','b'),'<i2'),('a','<i2')]|[('f0','<i2'),('','<i2')]|[('','<i2'),('','<i2')]|{'a':'<i2'}
[('a','<i2',2,)]|[('a','O')]|[('a',[('b','O')])]|1L|('<f8',3L)|'(2,3)<i4'|'<i4,(2,)<f8'|{}|set()
[('a','<i2'),('b','')]|(('<f8',(2,)),(3,))|[('a',('<f8',2,3))]|('V4','<i4,')
[('a','|V3'),('','|V1'),('b','>u2')]|[('x','|V2147483647'),('y','|V2147483647')]|'|V2147483648'"""
for descr in re.split(r"\n|\|(?![VbO])", descrs):
    header(full(descr=descr), BOTH if "L" in descr or "\\" in descr else ((1, 0),))

texts = """|  |[]|{}|{'a':1}|{1:2,'a':3}|{'descr':1,'shape':2}|nope|{'descr': '<f8'|{'descr': '<f8'}}
'abc|'''abc|{'a':1};|  {}|\t{}|{[1]:2}|(1,2)|1|1.5|-1|1-2j|'it\\'s'|None|{1,2}|b'a'|[1,2,3|)|$|é
0777|1__0|1_|0x|0b12|1e|1.e|'\\x'|'\\u12'|'a' b'b'|{**{}}|[*(1,)]|(1 for x in y)|lambda:1|{'a' 1}
{'a':1,'a':2}|{1:1,True:2}|{'descr':'<f8','fortran_order':False,'shape':(3,),'x':1}|{'a':1 'b'}
{} #x|0L|[0L,'L',1L]|'|{'a':'b}|(]|{'a':(1]}|]|1,2|1,|{'a':1}{'b':2}|()()|[1][0]|x.y|not 1|{,}|[,]
(,)|{1:2,3}|{1,2:3}|{1:}|{:1}|{1:2,}|[1 2]|(1 2)|1 +|+|1 + + 2j|1+-2j|-1-2j|- 1|-True|True+1j|+(1)
-(1+2j)|(1)+2j|1.5+0j|1j+2j|1+2j+3j|~1|1*2j|a:=1|(a:=1)|a=1|*a|{*a}|yield|(yield)|await x|print 1
none|True|b'\\xff'|b'é'|b'a' b'\\n'|rb'\\n'|Rb'\\n'|br'\\'|r'\\'|ur'a'|'\\101\\7\\177'|'\\U00110000'
'\\ud83d\\ude00'|"a"'b'|''|''''''|1_000|1_000.0_1|1e1_0|0_7|0b1_0|0B1|0O17|0o18|0b|0b2|0xG|0x_1
0x1_|1_a|00_0|09|09.5|09j|1.|1.j|.5|.|..|...|.5.6|1.2.3|1e5|1E+5|1e+|1e-5j|1j2|1Jx|5jL|1.5L|0x1L
1L2L|1lL|{1L:2}|(\xa0)|{}!|{}?|!|`a`|a!=b|1 if 1 else 2|set( )|set(1)|frozenset()|{'a':set()}
{{}:1}|{set():1}|{(1,[2]):1}|{(1,2):1}|{[1]}|{1,[1]}|{1,1.0,True}|{1.0:1,1:2}|{b'b':1,b'a':2}
{'b':1,'a':2,'c':3}|{'a':1,b'a':2}|{1:1,None:2}|{(1,):1,(0,):2}|{2:1,1.5:2,True:3}|{1j:1,2:1}
{0.0:1,-0.0:2}|1e-400|nan|{'x':1e400}|-1e400|1e400j|(-0.0)|-0.0|-0j|1-0j|0-1j|'\\''|'"\\''|1<2|f()
'\\t\\x00\\x7f\\xa0é'|'\\ud800'|[1:2]|import x|if|{'a':if}|class|1 class|(1;2)|1;2|->|1->2|a:int
{'a'}:1|[1|(((|f'a{1}'|t'a'|'a' f'b'|1 2|'a' 1|1 'a'|[1]2|x y|\\|\\x|{\\ }|{}\\|'\\u3042\\U0001f600'
{'a':1,3:1,b'c':2}|{3:1,'a':1,'b':1}|{1:1,2:1,'a':3}|{'c':1,'a':1,3:1}|{'a':1,'c':1,'b':1,None:1}
{'a':3,'b':'x'  'y'}  |  {'a' 1}|\t{'a' 1}|{'a'\t1}|{'a' 1}   |{'a' 1}  #c|3 L L|éL|(3é,)|a\tb|0 0|L
{5:1,4:2,3:3,9:1,8:8,1:1,2:2,7:7}|{(1,2):0,(1,):0,(0,3):0,(1,1.5):0}|{(1,'a'):0,(1,2):0}|f'a|rf'a'
{1e300:0,-1e300:0,1e400:0,-1e400:0,10000000000000000000000:0,1e22:0}|[None,True,False,...]|{...:1}
{9007199254740993:0,9007199254740992.0:0,0.5:0,0:0,-0.5:0}|{1+0j:1,1:2}|{1+2j:1,1+2j:2}|set|set()L
b'\\x'|b'\\u1234'|b'\\777'|'\\'|"\\""|'''a'b''c\\'''d'''|\"\"\"a\"\"\"|'\\a\\b\\f\\n\\r\\t\\v\\"'|uR'a'|bU'a'
0xffffffffffffffffffffff|-0x8000000000000000|99999999999999999999999999|{}[|{}{|'a'.b|1.5.real"""
for text in re.split(r"\n|\|", texts):
    header(text, ((1, 0), (3, 0)))
for text in [
    r"'\d\e'", r"'\400'", r"'\777'", r"b'\400'", r"'\8'", r"'\d' '\e'", r"'''\d'''", r"'\d", r"('\d' 1)",
    r"['\d' '\e", r"['\d', 1 2, '\e']", r"[1 2 '\d']", r"['\d'] '\e'", r"['\d','\e' $]", r"f'{1}\d'",
    r"f'\d{x}\e'", r"{'\d' '\e':3L}", r"{'a' '\d'", "f'{{a}}'", "f'a}'", "f'{}'", "f'{1'", "f'{ {1}}'",
    r"f'\x'", r"r'\d'", r"'\_\400'", r"'\400\d'", "'\\\u00e9\\d'", r"'\d\x'", r"[1 '\d']", r"{'\d':3L}", r"f'\d'",
    "a\0b", "{}\0", "'\n'", "'a\\\nb'", "'\\\nabc'", "'a'\n'b'", "('a'\n'b')", "'''a\nb'''", "{}\f",
    "'''a\r\nb'''", "{}\r\n", "{}\v", "{\v}", "\\\n{}", "{\\\n}", "{ \n }\n \n", "{}\n  {}", "\n{}",
    "{'a':1}\n{'b':2}\n", "'a\\\n", "'a\\\nb", "'''a\\", "'''a\nb", "(1,\\\n2)", "1\\\n", "\\\n1",
    "\n {}", "\n{} \n", "# c\n{}", "{}\n# c", "{}\n  # c\n", "{}\n   ", "{}\n ;", "'''ab\ncd",
    "{'a':\n1,\n", "{'a':\n1,\n   ", "{'a':\n1,", "(\n]", "{'a':'''ab\ncd", "{'a':\n'b\n}",
    "{'a'  \\\n 1}", "{'a' 1}\r\n", "{'a' 1}   \n\n", "{'a' \n   1}", "\n  {'a' 1}", "{}\\\n",
    "{'a'  1  #c\n}", "{'a' 1}\n   ", "3 #c\n L", "(3 #c\n L,)", "1 # c\n\n # d\n", "\f{}", "{'a'\f1}",
    "(3L\n,)", "(3L\r\n,4)", "(3L \\\n , 4)", "{}  \n", "\t\t(3L,)\n", "(3L,\n\t4 5)",
    "(" * 50 + ")" * 50, "[" * 200 + "]" * 200, "(" * 201 + ")" * 201, "(" * 250, "-" * 50 + "1",
    "9" * 4300, "9" * 4301, "0x" + "f" * 5000, "1" + "0" * 400 + ".0", "1+" * 100 + "1", "1," * 3000,
]:
    header(text, ((1, 0), (3, 0)))
for text in ["\u20ac", "(\u200b)", "\ufeff{}", "'\u3042'", "{'\u65e5':1}"]:
    header(text, ((3, 0),))
# A `\r` alone, which `tokenize` does not take for the end of a line.
for text in ["(3L\r,)", "(3 \r 2L)", "{\r3L}", "[3L\r[]", "\r", "[1L]\r", "[1L] # c\r", " \r", "(3L,\r'a\rb')",
             "[3L,\r'a']", "[3L, 'a\r", "[1L] \\\r", "[1L]\\\r ", "[1L\r", "[1L,\r\r2]", "[1L\rL]", "[#c\r1L]"]:
    header(text, BOTH)
# Numbers with a keyword right behind them.
for text in ["1if", "[1or 2]", "[1,0x1for x in y]", "0b1and 1", "0o7in 7", "1jis 1", "1.5not",
             "1e5or 2", "1inL", "1ifx", "1forx", "1an", "1orx", "[1or", "1.if", "0xfor 1", "0for", "0or 0"]:
    header(text, ((3, 0),))
# Truth values in shapes, and shapes and dtypes that are nearly right.
for shape in ["(True,)", "(False, 3)", "(3L, True)"]:
    header(full(shape=shape), BOTH)
for descr in ["('<i4',b'x')", "('V2',b'\\2\\3')", "('<i4','')", "('<i4',b'')", "([],[[]])", "('V4',['<i4'])",
              "('S',b'')", "('V2',('<i4',()))", "('V8',('<i4',2))",
              "('V',('<i4',(2,)))", "('<f8',('a',1))", "([],b'x')"]:
    header(full(descr=descr))
for text in ["((\n'a' 'b')-1)", "((\n1)+x)", "[(\n'a')]", "(-\n+2)", "(+\n-\n1,)", "(-\n1+x)", "{{}}", "{'a',{}}", "\xe9\\", "'\xe9' \\\n",
             "{'a' 1}\n\0", "[\n1L]\0", "1L\nb\n\0\n", "{'a\n\0", "[1L\0]"]:
    header(text, BOTH)
for data in [b"{\xff'a'", b"\xe2\x82", b"{'a': '\xc3('}", b"\xed\xa0\x80"]:
    g.case("header", read, (3, 0), data)

# Random texts out of the tokens of literals.
tokens = ["{", "}", "(", ")", "[", "]", ",", ",", ":", "'a'", "'descr'", "1", "2", "-", "+", "3j", "0",
          "None", "True", "1.5", " ", "\n", "b'x'", "set()", "L", "x", "#", "'", "\t", "...", "\\", "_"]
for _ in range(6000):
    text = "".join(rng.choices(tokens, k=rng.randint(2, 9)))
    if is_simple(text) is not False:
        header(text, (rng.choice(BOTH),))
values = ["1", "-2", "'a'", "b'b'", "None", "1.5", "2j", "1+3j", "True", "(1,)", "()", "(2,'a')", "x"]
for _ in range(1500):
    items = rng.choices(values, k=rng.randint(1, 6))
    kind = rng.randrange(3)
    text = "{" + ",".join(items) + "}" if kind == 0 else "[" + ",".join(items) + "]"
    if kind == 2:
        text = "{" + ",".join(f"{v}:{i}" for i, v in enumerate(items)) + "}"
    if kind == 0 and len(set(items)) > 1:
        continue  # the order of a set is that of its hash table
    header(text)

# Lengths.
long = full(descr="'<f8'" + " " * 10000)
for limit in [9999, 10000, len(long) - 1, len(long)]:
    for text in [long, full() + " " * (10000 - len(full()))]:
        g.case("header", read, (1, 0), text.encode(), limit)
g.case("header", read, (3, 0), ("{" + " " * 10 + "}" + "#\u3042").encode(), 13)
g.case("header", read, (3, 0), ("{" + " " * 10 + "}" + "#\u3042").encode(), 14)


def raw_header(version, data):
    return fmt.read_array_header_1_0(io.BytesIO(data)) if version == 1 else \
        fmt.read_array_header_2_0(io.BytesIO(data))


for data in [b"", b"\x01", b"\x05\x00abc", b"\x00\x00", b"\x01\x02\x03", b"\xff\xff\xff\xff{}",
             b"\x02\x00\x00\x00{}"]:
    for version in (1, 2):
        g.case("raw_header", raw_header, version, data)


def magic(major, minor):
    return fmt.magic(major, minor)


for v in [(1, 0), (0, 0), (255, 255), (256, 0), (-1, 0), (0, 256), (0, -1), (-1, -1)]:
    g.case("magic", magic, *v)
for data in [b"", b"\x93NUM", b"\x93NUMPY\x01\x00", b"\x93NUMPY\x07\x09abc", b"\x93NUMPX\x01\x00",
             b"\x93NUMPY\x01"]:
    g.case("read_magic", lambda data: fmt.read_magic(io.BytesIO(data)), data)


# --- dtypes ---------------------------------------------------------------------------------

def descr(dtype):
    return repr(fmt.dtype_to_descr(dtype))


def round_trip(dtype):
    return fmt.descr_to_dtype(fmt.dtype_to_descr(dtype))


NAMES = ["a", "b", "x y", "it's", "\u00e9", "f0", "f1", "", "d\t", "\u65e5"]
BASES = ["<i2", ">f8", "S3", "U2", "?", "M8[3s]", "V4", "V0", "S0", "i1", ">c8", "m8"]


def random_dtype(depth=0):
    fields = []
    for name in rng.sample(NAMES, rng.randint(0 if depth else 1, 4)):
        base = random_dtype(depth + 1) if rng.random() < 0.2 and depth < 3 else rng.choice(BASES)
        shape = rng.choice([(), (), (), (2,), (2, 3), (1,), (0,)])
        if rng.random() < 0.15:
            name = ("title " + str(rng.randrange(10**6)), name)
        fields.append((name, base, shape))
    kind = rng.randrange(3)
    if kind == 0:
        return np.dtype(fields)
    if kind == 1:
        return np.dtype(fields, align=True)
    offset, offsets, formats = 0, [], []
    for _, base, shape in fields:
        offset += rng.choice([0, 0, 1, 3])
        offsets.append(offset)
        formats.append(np.dtype((base, shape)))
        offset += formats[-1].itemsize
    if rng.random() < 0.2:
        rng.shuffle(offsets)
    names = [f[0][1] if isinstance(f[0], tuple) else f[0] for f in fields]
    size = max([o + f.itemsize for o, f in zip(offsets, formats)], default=0) + rng.choice([0, 5])
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": size})


for dtype in [d for d in ALL_DTYPES + LONGLONGS] + [np.dtype(b) for b in BASES]:
    g.case("descr", descr, dtype)
    if not isinstance(dtype, StringDType):
        g.case("round_trip", round_trip, dtype)
for _ in range(500):
    try:
        dtype = random_dtype()
    except ValueError:  # strings without a size in an array
        continue
    g.case("descr", descr, dtype)
    g.case("round_trip", round_trip, dtype)

g.save()
