"""Golden results of `signature=` and `dtype=`: which classes do they fix?

`r` holds the classes as type characters, or the error of the call.
"""

import warnings

import golden
import numpy as np
from numpy._core import _multiarray_umath as compiled

# Errors after the signature was understood.
LATER = (np._core._exceptions.UFuncTypeError, np.exceptions.DTypePromotionError)
LATER_TEXT = ("No loop matching", "ufunc '", "numpy boolean", "The numpy boolean",
              "Converting an integer")

CLASSES = "?bBhHiIlLqQefdgFDGOSUVMm"
INSTANCES = "f4 >f4 i8 >i8 S S5 U U3 V V8 M8 M8[s] m8 m8[s] O i4,f8 >M8 u1 T".split()


def call(ufunc, **kwargs):
    try:
        with warnings.catch_warnings(action="ignore"):
            ufunc(*[1] * ufunc.nin, **kwargs)
    except LATER:
        return None
    except Exception as e:
        if str(e).startswith(LATER_TEXT):
            return None
        return f"!{type(e).__qualname__}: {e}"
    return None


def instance(text):
    return None if text == "-" else np.dtype(text)


def records():
    chars = lambda dtypes: ["-" if d is None else d.char for d in dtypes]
    for ufunc in [np.negative, np.add, np.divmod, np.modf, compiled.clip]:
        base = {"u": ufunc.__name__}
        nin, nargs = ufunc.nin, ufunc.nargs
        for text in [*CLASSES, *INSTANCES]:
            d = np.dtype(text)
            error = call(ufunc, dtype=d)
            classes = ["-"] * nin + [d.char] * ufunc.nout
            yield {**base, "dtype": text, "r": error or classes}
            for i in range(nargs):
                sig = ["-"] * nargs
                sig[i] = text
                dtypes = [instance(s) for s in sig]
                error = call(ufunc, signature=tuple(dtypes))
                yield {**base, "tuple": sig, "r": error or chars(dtypes)}
        for i in range(nin):
            # The base of all classes is as abstract as those of plain numbers.
            abstract = tuple(np.dtype if i == j else None for j in range(nargs))
            yield {**base, "abstract": i, "r": call(ufunc, signature=abstract)}
        for length in range(1, 8):
            for text in ["-", "d", ">f8"]:
                sig = [text] * length
                dtypes = [instance(s) for s in sig]
                error = call(ufunc, signature=tuple(dtypes))
                yield {**base, "tuple": sig, "r": error or chars(dtypes)}
        for text in """d dd ddd d->d dd->d ddd->d dd->dd d->dd dd-d dd>d dd-->d d->dd-> -> ->d d->
                       lb->? OO->O O->O MM->m xx->x dx->d Xd->d dd->X p->p pP->n T->T TT->T
                       aa->a SU->V SU->VO ee->ge gG->e ?->? dd->\u00e9 d\u00e9->""".split() + [""]:
            error = call(ufunc, signature=text)
            classes = [c for i, c in enumerate(text) if not nin <= i < nin + 2]
            if error is None:
                classes = [np.dtype(c).char for c in classes]
            yield {**base, "text": text, "r": error or classes}


golden.write_records("core", "ufunc_signatures", list(records()))
