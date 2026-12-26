"""What the generators of statistics, nan-functions, histograms and pad share (crates/lib/tests/statistics)."""

import inspect

from golden import Golden, Unencodable

import numpy as np

# The functions with the number of their arguments that are recorded by position.
FUNCTIONS = {
    "average": 1,
    "corrcoef": 1,
    "cov": 1,
    "median": 1,
    "percentile": 2,
    "quantile": 2,
    "nanargmax": 1,
    "nanargmin": 1,
    "nancumprod": 1,
    "nancumsum": 1,
    "nanmax": 1,
    "nanmean": 1,
    "nanmedian": 1,
    "nanmin": 1,
    "nanpercentile": 2,
    "nanprod": 1,
    "nanquantile": 2,
    "nanstd": 1,
    "nansum": 1,
    "nanvar": 1,
    "histogram": 1,
    "histogram2d": 2,
    "histogram_bin_edges": 1,
    "histogramdd": 1,
    "pad": 2,
}
ORIGINALS = {name: getattr(np, name) for name in FUNCTIONS}

METHODS = [
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "linear",
    "median_unbiased",
    "normal_unbiased",
    "lower",
    "higher",
    "midpoint",
    "nearest",
]
ESTIMATORS = ["auto", "doane", "fd", "rice", "scott", "sqrt", "stone", "sturges"]


def fill_ends(lane, width, axis, kwargs):
    """A callback for `pad`, which the test replays."""
    lane[: width[0]] = kwargs["before"] + axis
    lane[lane.size - width[1] :] = kwargs["after"] - axis


def mutated(args, kwargs):
    """The arguments that a call writes to."""
    if kwargs.get("out") is not None:
        yield "out"
    if kwargs.get("overwrite_input") and isinstance(args[0], np.ndarray):
        yield 0
    if kwargs.get("aweights") is not None and isinstance(kwargs.get("fweights"), np.ndarray):
        yield "fweights"


def late(v):
    """Which package has to bring the dtypes of an argument: "objects", "times",
    "strings" or None."""
    if isinstance(v, (list, tuple)):
        kinds = {late(item) for item in v} - {None}
        if kinds:
            return min(kinds)
        try:
            v = np.asarray(v) if not all(isinstance(item, str) for item in v) else None
        except ValueError:
            return None
    dtype = v if isinstance(v, np.dtype) else getattr(v, "dtype", None)
    kind = getattr(dtype, "kind", "")
    return {"O": "objects", "m": "times", "M": "times", "S": "strings", "U": "strings"}.get(kind)


class Recorder:
    """Records calls: `call("median raise", a, axis=0)` is `np.median(a, axis=0)` under
    `errstate(all="raise")`. If `split` is true, calls with objects and times are recorded in
    files of their own; `skip` names those that are left out."""

    def __init__(self, topic, split=False, skip=()):
        self.files = {None: Golden("lib", topic, duplicates="skip")}
        if split:
            for kind in ["objects", "times", "strings"]:
                self.files[kind] = Golden("lib", f"{topic}_{kind}", duplicates="skip")
        self.skip = skip
        self.rng = self.files[None].rng

    def __call__(self, op, *args, **kwargs):
        name, *words = op.split()
        fn = ORIGINALS[name]

        def run(*args, **kwargs):
            with np.errstate(**{"all": words[0]} if words else {"all": "warn", "under": "ignore"}):
                return fn(*args, **kwargs)

        kinds = {late(v) for v in [*args, *kwargs.values()]} - {None}
        if kinds & set(self.skip):
            return None
        file = self.files.get(min(kinds) if kinds else None)
        if file is None:
            raise ValueError(f"{op} has arguments that need {kinds}")
        try:
            return file.case(op, run, *args, mutates=tuple(mutated(args, kwargs)), **kwargs)
        except Unencodable as e:
            # Results of longdouble that a double cannot hold, and millions of bins.
            if "longdouble" not in str(e) and "too large" not in str(e):
                raise

    def callback(self, a, pad_width, **values):
        """`np.pad` with `fill_ends`."""

        def run(a, pad_width, **values):
            return ORIGINALS["pad"](a, pad_width, fill_ends, **values)

        self.files[late(a)].case("pad_by", run, a, pad_width, **values)

    def save(self):
        for file in self.files.values():
            if file.lines or file is self.files[None] and len(self.files) == 1:
                file.save()


def normalized(name, args, kwargs):
    """Arguments in the form of the recorded cases: the first ones by position, others by name."""
    bound = inspect.signature(ORIGINALS[name]).bind(*args, **kwargs)
    named = dict(bound.arguments)
    named |= named.pop("kwargs", {})
    names = list(named)[: FUNCTIONS[name]]
    return [named.pop(n) for n in names], named


def nan_values(dtype, shape, rng, share=0.2):
    """Numbers with few digits; some are NaN, some occur several times."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return rng.integers(0, 2, shape).astype(dtype)
    if dtype.kind in "iu":
        return rng.integers(0 if dtype.kind == "u" else -100, 100, shape).astype(dtype)
    if dtype.char in "gG":
        a = rng.integers(-4, 5, shape).astype(dtype)
    else:
        a = np.round(rng.normal(size=shape) * rng.choice([1, 30]), int(rng.integers(0, 4)))
        if dtype.kind == "c":
            a = a + 1j * np.round(rng.normal(size=shape), 1)
        a = np.asarray(a, dtype)
    if share:
        a = np.where(rng.random(shape) < share, np.array(np.nan, dtype), a)
    return a
