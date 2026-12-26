//! Strided inner loops for `S` and `U`, ported from
//! `_core/src/umath/string_ufuncs.cpp`, and the table of the ufuncs they
//! belong to.
//!
//! All loops have the type [`StringLoop`].  They are generic over the code
//! unit where NumPy templates over the encoding: `u8` for `S` (and for
//! unstructured void comparisons), `u32` for `U` in native byte order.

use std::cmp::Ordering;

use super::ops::{self, Justify, Side, Strip};
use super::unit::CodeUnit;
use super::writer::FieldWriter;
use crate::error::{Error, ErrorKind, Result};

/// A strided inner loop over fixed-width strings.
///
/// `args` are the operand pointers, inputs first, `dims[0]` is the number of
/// elements, `steps` the stride of each operand in bytes, and `elsizes` the
/// itemsize of each operand in bytes (NumPy's `descriptors[i]->elsize`; only
/// the entries of string operands are used).
///
/// Integers are `i64` (`isize` for the arguments of `_slice` and all integer
/// results), booleans one byte.
///
/// Like in NumPy, some loops notice an error, go on with the remaining
/// elements and report the error at the end; others stop at once.
///
/// # Safety
/// * `args`, `steps` and `elsizes` have an entry for every operand.
/// * For every `i` in `0..dims[0]`, `args[k] + i * steps[k]` is not null,
///   aligned for the element type and valid for reads (inputs) or writes
///   (outputs) of one element; string elements are `elsizes[k]` bytes long.
/// * Nothing else accesses the operands during the call.
/// * An output may only overlap an input if the overlapping elements have the
///   same index, as is the case for in-place operations.  Inputs are read
///   completely before such an output is written.
pub type StringLoop =
    unsafe fn(args: &[*mut u8], dims: &[isize], steps: &[isize], elsizes: &[usize]) -> Result<()>;

#[derive(Clone, Copy)]
struct Region {
    base: *mut u8,
    step: isize,
    size: usize,
}

impl Region {
    #[inline]
    fn at(&self, i: isize) -> *mut u8 {
        self.base.wrapping_offset(i.wrapping_mul(self.step))
    }

    /// Address range of all elements.
    fn extent(&self, n: isize) -> (usize, usize) {
        let first = self.base as usize;
        let last = self.at(n - 1) as usize;
        (first.min(last), first.max(last) + self.size)
    }

    fn overlaps(&self, i: isize, other: &Region) -> bool {
        let (a, b) = (self.at(i) as usize, other.at(i) as usize);
        a < b + other.size && b < a + self.size
    }
}

/// The operands of a loop call.
struct Operands<'a> {
    args: &'a [*mut u8],
    steps: &'a [isize],
    elsizes: &'a [usize],
    n: isize,
}

impl<'a> Operands<'a> {
    #[inline]
    fn new(args: &'a [*mut u8], dims: &[isize], steps: &'a [isize], elsizes: &'a [usize]) -> Self {
        Operands {
            args,
            steps,
            elsizes,
            n: dims[0],
        }
    }

    #[inline]
    fn region(&self, k: usize, size: usize) -> Region {
        Region {
            base: self.args[k],
            step: self.steps[k],
            size,
        }
    }

    /// String input `k` of a loop whose first output is operand `nin`.
    /// `string_out` tells whether the outputs are strings, too; other outputs
    /// are written when the inputs are no longer needed.
    fn input<T: CodeUnit>(&self, k: usize, nin: usize, string_out: bool) -> StrIn<T> {
        let region = self.region(k, self.elsizes[k]);
        let mut outputs = Vec::new();
        if string_out && self.n > 0 {
            let (low, high) = region.extent(self.n);
            for o in nin..self.args.len() {
                let out = self.region(o, self.elsizes[o]);
                let (out_low, out_high) = out.extent(self.n);
                if low < out_high && out_low < high {
                    outputs.push(out);
                }
            }
        }
        StrIn {
            region,
            outputs,
            copy: Vec::new(),
        }
    }

    #[inline]
    fn output<T: CodeUnit>(&self, k: usize) -> StrOut<T> {
        StrOut {
            region: self.region(k, self.elsizes[k]),
            unit: std::marker::PhantomData,
        }
    }

    #[inline]
    fn scalar<V>(&self, k: usize) -> Scalar<V> {
        Scalar {
            region: self.region(k, size_of::<V>()),
            value: std::marker::PhantomData,
        }
    }
}

/// A string input.
struct StrIn<T> {
    region: Region,
    /// Outputs that overlap this operand somewhere.
    outputs: Vec<Region>,
    copy: Vec<T>,
}

impl<T: CodeUnit> StrIn<T> {
    /// Element `i`.
    ///
    /// # Safety
    /// See [`StringLoop`].  If the outputs are not strings, the result must
    /// not be used after writing them.
    #[inline]
    unsafe fn get(&mut self, i: isize) -> &[T] {
        let ptr = self.region.at(i).cast::<T>().cast_const();
        // SAFETY: guaranteed by the caller.  An output element at the same
        // address is dealt with below.
        let element = unsafe { std::slice::from_raw_parts(ptr, self.region.size / size_of::<T>()) };
        if self.outputs.iter().any(|out| self.region.overlaps(i, out)) {
            self.copy.clear();
            self.copy.extend_from_slice(element);
            return &self.copy;
        }
        element
    }
}

/// A string output.
struct StrOut<T> {
    region: Region,
    unit: std::marker::PhantomData<T>,
}

impl<T: CodeUnit> StrOut<T> {
    /// # Safety
    /// See [`StringLoop`].
    #[inline]
    unsafe fn get(&self, i: isize) -> FieldWriter<'_, T> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            FieldWriter::from_raw(
                self.region.at(i).cast::<T>(),
                self.region.size / size_of::<T>(),
            )
        }
    }
}

/// An operand that is not a string.
struct Scalar<V> {
    region: Region,
    value: std::marker::PhantomData<V>,
}

impl<V: Copy> Scalar<V> {
    /// # Safety
    /// See [`StringLoop`].
    #[inline]
    unsafe fn get(&self, i: isize) -> V {
        // SAFETY: guaranteed by the caller.
        unsafe { self.region.at(i).cast::<V>().read() }
    }

    /// # Safety
    /// See [`StringLoop`].
    #[inline]
    unsafe fn set(&self, i: isize, value: V) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.region.at(i).cast::<V>().write(value) }
    }
}

/// The six rich comparisons, with the numbering of Python's `Py_LT` ...
/// `Py_GE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum CompareOp {
    /// `<`
    Lt = 0,
    /// `<=`
    Le = 1,
    /// `==`
    Eq = 2,
    /// `!=`
    Ne = 3,
    /// `>`
    Gt = 4,
    /// `>=`
    Ge = 5,
}

impl CompareOp {
    /// Converts Python's `op` argument of `tp_richcompare`.
    pub fn from_py(op: i32) -> Option<Self> {
        Some(match op {
            0 => CompareOp::Lt,
            1 => CompareOp::Le,
            2 => CompareOp::Eq,
            3 => CompareOp::Ne,
            4 => CompareOp::Gt,
            5 => CompareOp::Ge,
            _ => return None,
        })
    }

    /// Whether two operands with the given ordering satisfy the comparison.
    #[inline]
    pub fn holds(self, ordering: Ordering) -> bool {
        match self {
            CompareOp::Lt => ordering.is_lt(),
            CompareOp::Le => ordering.is_le(),
            CompareOp::Eq => ordering.is_eq(),
            CompareOp::Ne => ordering.is_ne(),
            CompareOp::Gt => ordering.is_gt(),
            CompareOp::Ge => ordering.is_ge(),
        }
    }

    /// Name of the corresponding ufunc.
    pub fn ufunc_name(self) -> &'static str {
        match self {
            CompareOp::Lt => "less",
            CompareOp::Le => "less_equal",
            CompareOp::Eq => "equal",
            CompareOp::Ne => "not_equal",
            CompareOp::Gt => "greater",
            CompareOp::Ge => "greater_equal",
        }
    }
}

macro_rules! loops {
    ($(
        $(#[$doc:meta])*
        fn $name:ident $(<$($p:ident: $bound:path),+>)? ($ops:ident) $body:block
    )*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        /// See [`StringLoop`].
        pub unsafe fn $name $(<$($p: $bound),+>)? (
            args: &[*mut u8],
            dims: &[isize],
            steps: &[isize],
            elsizes: &[usize],
        ) -> Result<()> {
            let $ops = Operands::new(args, dims, steps, elsizes);
            // SAFETY: the element accesses are covered by the contract of
            // `StringLoop`.
            unsafe { $body }
        }
    )*};
}

/// Comparison loop.  `RSTRIP` ignores trailing whitespace, which only
/// `compare_chararrays` uses.
///
/// # Safety
/// See [`StringLoop`].
#[inline]
unsafe fn compare_with<T: CodeUnit, const RSTRIP: bool>(
    ops: Operands<'_>,
    holds: impl Fn(&[T], &[T]) -> bool,
) -> Result<()> {
    let mut a = ops.input::<T>(0, 2, false);
    let mut b = ops.input::<T>(1, 2, false);
    let out = ops.scalar::<bool>(2);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `StringLoop`.
        unsafe { out.set(i, holds(a.get(i), b.get(i))) };
    }
    Ok(())
}

/// The loop for a comparison (`string_comparison_loop`).
///
/// With `rstrip`, trailing ASCII whitespace is ignored; this is what
/// `numpy.char.compare_chararrays` and `chararray` use
/// (`_umath_strings_richcompare`).  The `u8` loops without `rstrip` also serve
/// unstructured void.
pub fn comparison_loop<T: CodeUnit>(op: CompareOp, rstrip: bool) -> StringLoop {
    macro_rules! instance {
        ($rstrip:literal, $holds:expr) => {{
            unsafe fn inner<T: CodeUnit>(
                args: &[*mut u8],
                dims: &[isize],
                steps: &[isize],
                elsizes: &[usize],
            ) -> Result<()> {
                let ops = Operands::new(args, dims, steps, elsizes);
                // SAFETY: the caller upholds the contract of `StringLoop`.
                unsafe { compare_with::<T, $rstrip>(ops, $holds) }
            }
            inner::<T>
        }};
    }
    macro_rules! dispatch {
        ($rstrip:literal) => {
            match op {
                CompareOp::Lt => instance!($rstrip, |a, b| ops::compare(a, b, $rstrip).is_lt()),
                CompareOp::Le => instance!($rstrip, |a, b| ops::compare(a, b, $rstrip).is_le()),
                CompareOp::Eq => instance!($rstrip, |a, b| ops::equal(a, b, $rstrip)),
                CompareOp::Ne => instance!($rstrip, |a, b| !ops::equal(a, b, $rstrip)),
                CompareOp::Gt => instance!($rstrip, |a, b| ops::compare(a, b, $rstrip).is_gt()),
                CompareOp::Ge => instance!($rstrip, |a, b| ops::compare(a, b, $rstrip).is_ge()),
            }
        };
    }
    if rstrip {
        dispatch!(true)
    } else {
        dispatch!(false)
    }
}

/// # Safety
/// See [`StringLoop`].
#[inline]
unsafe fn unary_predicate<T: CodeUnit>(
    ops: Operands<'_>,
    predicate: impl Fn(&[T]) -> bool,
) -> Result<()> {
    let mut s = ops.input::<T>(0, 1, false);
    let out = ops.scalar::<bool>(1);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `StringLoop`.
        unsafe { out.set(i, predicate(s.get(i))) };
    }
    Ok(())
}

/// # Safety
/// See [`StringLoop`].
#[inline]
unsafe fn find_like<T: CodeUnit, V: Copy>(
    ops: Operands<'_>,
    function: impl Fn(&[T], &[T], i64, i64) -> Result<V>,
) -> Result<()> {
    let mut s = ops.input::<T>(0, 4, false);
    let mut sub = ops.input::<T>(1, 4, false);
    let start = ops.scalar::<i64>(2);
    let end = ops.scalar::<i64>(3);
    let out = ops.scalar::<V>(4);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `StringLoop`.
        unsafe {
            out.set(i, function(s.get(i), sub.get(i), start.get(i), end.get(i))?);
        }
    }
    Ok(())
}

/// # Safety
/// See [`StringLoop`].
#[inline]
unsafe fn strip_whitespace<T: CodeUnit>(ops: Operands<'_>, strip: Strip) -> Result<()> {
    let mut s = ops.input::<T>(0, 1, true);
    let out = ops.output::<T>(1);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `StringLoop`.
        unsafe { ops::strip_whitespace(s.get(i), strip, out.get(i)) };
    }
    Ok(())
}

/// # Safety
/// See [`StringLoop`].
#[inline]
unsafe fn strip_chars<T: CodeUnit>(ops: Operands<'_>, strip: Strip) -> Result<()> {
    let mut s = ops.input::<T>(0, 2, true);
    let mut chars = ops.input::<T>(1, 2, true);
    let out = ops.output::<T>(2);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `StringLoop`.
        unsafe { ops::strip_chars(s.get(i), chars.get(i), strip, out.get(i)) };
    }
    Ok(())
}

/// Error for a fill character that an `S` array cannot hold.
#[cold]
fn non_ascii_fill() -> Error {
    Error::value("non-ascii fill character is not allowed when buffer is ascii")
}

/// Converts the fill character between `S` and `U`.
#[inline]
fn convert_fill<T: CodeUnit, F: CodeUnit>(fill: &[F]) -> Result<T> {
    // Only the first character is used; the callers in Python check that
    // there is exactly one.
    let c = fill.first().map_or(0, |c| c.to_u32());
    if size_of::<T>() < size_of::<F>() && c > 0x7F {
        return Err(non_ascii_fill());
    }
    Ok(T::from_code(c))
}

/// # Safety
/// See [`StringLoop`].
#[inline]
unsafe fn pad<T: CodeUnit, F: CodeUnit>(ops: Operands<'_>, justify: Justify) -> Result<()> {
    let mut s = ops.input::<T>(0, 3, true);
    let width = ops.scalar::<i64>(1);
    let mut fill = ops.input::<F>(2, 3, true);
    let out = ops.output::<T>(3);
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `StringLoop`.
        unsafe {
            let fill = convert_fill(fill.get(i))?;
            ops::pad(s.get(i), width.get(i), fill, justify, out.get(i));
        }
    }
    Ok(())
}

/// # Safety
/// See [`StringLoop`].
#[inline]
unsafe fn partition<T: CodeUnit>(ops: Operands<'_>, side: Side) -> Result<()> {
    let mut s = ops.input::<T>(0, 3, true);
    let mut sep = ops.input::<T>(1, 3, true);
    let index = ops.scalar::<i64>(2);
    let outs = [ops.output::<T>(3), ops.output::<T>(4), ops.output::<T>(5)];
    for i in 0..ops.n {
        // SAFETY: covered by the contract of `StringLoop`.
        unsafe {
            let parts = ops::partition_index(s.get(i), sep.get(i), index.get(i), side)?;
            for (out, part) in outs.iter().zip(parts) {
                out.get(i).push_slice(part);
            }
        }
    }
    Ok(())
}

/// # Safety
/// See [`StringLoop`].
#[inline]
unsafe fn multiply<T: CodeUnit>(ops: Operands<'_>, string: usize, reps: usize) -> Result<()> {
    let mut s = ops.input::<T>(string, 2, true);
    let reps = ops.scalar::<i64>(reps);
    let out = ops.output::<T>(2);
    let mut result = Ok(());
    for i in 0..ops.n {
        // The error is set, but the loop goes on.
        // SAFETY: covered by the contract of `StringLoop`.
        if let Err(error) = unsafe { ops::multiply(s.get(i), reps.get(i), out.get(i)) } {
            result = Err(error);
        }
    }
    result
}

loops! {
    /// `str_len`: string -> `isize`.
    fn str_len_loop<T: CodeUnit>(ops) {
        let mut s = ops.input::<T>(0, 1, false);
        let out = ops.scalar::<isize>(1);
        for i in 0..ops.n {
            out.set(i, ops::str_len(s.get(i)) as isize);
        }
        Ok(())
    }

    /// `isalpha`: string -> bool.
    fn isalpha_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::isalpha) }
    /// `isalnum`: string -> bool.
    fn isalnum_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::isalnum) }
    /// `isdigit`: string -> bool.
    fn isdigit_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::isdigit) }
    /// `isspace`: string -> bool.
    fn isspace_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::isspace) }
    /// `islower`: string -> bool.
    fn islower_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::islower) }
    /// `isupper`: string -> bool.
    fn isupper_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::isupper) }
    /// `istitle`: string -> bool.
    fn istitle_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::istitle) }
    /// `isdecimal`: string -> bool; NumPy only registers it for `U`.
    fn isdecimal_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::isdecimal) }
    /// `isnumeric`: string -> bool; NumPy only registers it for `U`.
    fn isnumeric_loop<T: CodeUnit>(ops) { unary_predicate::<T>(ops, ops::isnumeric) }

    /// `add`: string, string -> string.
    fn add_loop<T: CodeUnit>(ops) {
        let mut a = ops.input::<T>(0, 2, true);
        let mut b = ops.input::<T>(1, 2, true);
        let out = ops.output::<T>(2);
        for i in 0..ops.n {
            ops::add(a.get(i), b.get(i), out.get(i));
        }
        Ok(())
    }

    /// `multiply`: string, `i64` -> string.
    fn multiply_strint_loop<T: CodeUnit>(ops) { multiply::<T>(ops, 0, 1) }
    /// `multiply`: `i64`, string -> string.
    fn multiply_intstr_loop<T: CodeUnit>(ops) { multiply::<T>(ops, 1, 0) }

    /// `find`: string, string, `i64`, `i64` -> `isize`.
    fn find_loop<T: CodeUnit>(ops) {
        find_like::<T, isize>(ops, |s, sub, start, end| Ok(ops::find(s, sub, start, end)))
    }
    /// `rfind`: string, string, `i64`, `i64` -> `isize`.
    fn rfind_loop<T: CodeUnit>(ops) {
        find_like::<T, isize>(ops, |s, sub, start, end| Ok(ops::rfind(s, sub, start, end)))
    }
    /// `index`: string, string, `i64`, `i64` -> `isize`.
    fn index_loop<T: CodeUnit>(ops) { find_like::<T, isize>(ops, ops::index) }
    /// `rindex`: string, string, `i64`, `i64` -> `isize`.
    fn rindex_loop<T: CodeUnit>(ops) { find_like::<T, isize>(ops, ops::rindex) }
    /// `count`: string, string, `i64`, `i64` -> `isize`.
    fn count_loop<T: CodeUnit>(ops) {
        find_like::<T, isize>(ops, |s, sub, start, end| Ok(ops::count(s, sub, start, end)))
    }
    /// `startswith`: string, string, `i64`, `i64` -> bool.
    fn startswith_loop<T: CodeUnit>(ops) {
        find_like::<T, bool>(ops, |s, sub, start, end| Ok(ops::startswith(s, sub, start, end)))
    }
    /// `endswith`: string, string, `i64`, `i64` -> bool.
    fn endswith_loop<T: CodeUnit>(ops) {
        find_like::<T, bool>(ops, |s, sub, start, end| Ok(ops::endswith(s, sub, start, end)))
    }

    /// `_replace`: string, string, string, `i64` -> string.
    fn replace_loop<T: CodeUnit>(ops) {
        let mut s = ops.input::<T>(0, 4, true);
        let mut old = ops.input::<T>(1, 4, true);
        let mut new = ops.input::<T>(2, 4, true);
        let count = ops.scalar::<i64>(3);
        let out = ops.output::<T>(4);
        for i in 0..ops.n {
            ops::replace(s.get(i), old.get(i), new.get(i), count.get(i), out.get(i));
        }
        Ok(())
    }

    /// `_lstrip_whitespace`: string -> string.
    fn lstrip_whitespace_loop<T: CodeUnit>(ops) { strip_whitespace::<T>(ops, Strip::Left) }
    /// `_rstrip_whitespace`: string -> string.
    fn rstrip_whitespace_loop<T: CodeUnit>(ops) { strip_whitespace::<T>(ops, Strip::Right) }
    /// `_strip_whitespace`: string -> string.
    fn strip_whitespace_loop<T: CodeUnit>(ops) { strip_whitespace::<T>(ops, Strip::Both) }
    /// `_lstrip_chars`: string, string -> string.
    fn lstrip_chars_loop<T: CodeUnit>(ops) { strip_chars::<T>(ops, Strip::Left) }
    /// `_rstrip_chars`: string, string -> string.
    fn rstrip_chars_loop<T: CodeUnit>(ops) { strip_chars::<T>(ops, Strip::Right) }
    /// `_strip_chars`: string, string -> string.
    fn strip_chars_loop<T: CodeUnit>(ops) { strip_chars::<T>(ops, Strip::Both) }

    /// `_expandtabs_length`: string, `i64` -> `isize`.
    fn expandtabs_length_loop<T: CodeUnit>(ops) {
        let mut s = ops.input::<T>(0, 2, false);
        let tabsize = ops.scalar::<i64>(1);
        let out = ops.scalar::<isize>(2);
        let mut result = Ok(());
        for i in 0..ops.n {
            // The error is set, but the loop goes on.
            let len = match ops::expandtabs_length(s.get(i), tabsize.get(i)) {
                Ok(len) => len,
                Err(error) => {
                    result = Err(error);
                    -1
                }
            };
            out.set(i, len);
        }
        result
    }

    /// `_expandtabs`: string, `i64` -> string.
    fn expandtabs_loop<T: CodeUnit>(ops) {
        let mut s = ops.input::<T>(0, 2, true);
        let tabsize = ops.scalar::<i64>(1);
        let out = ops.output::<T>(2);
        for i in 0..ops.n {
            ops::expandtabs(s.get(i), tabsize.get(i), out.get(i));
        }
        Ok(())
    }

    /// `_center`: string `T`, `i64`, string `F` -> string `T`.
    fn center_loop<T: CodeUnit, F: CodeUnit>(ops) { pad::<T, F>(ops, Justify::Center) }
    /// `_ljust`: string `T`, `i64`, string `F` -> string `T`.
    fn ljust_loop<T: CodeUnit, F: CodeUnit>(ops) { pad::<T, F>(ops, Justify::Left) }
    /// `_rjust`: string `T`, `i64`, string `F` -> string `T`.
    fn rjust_loop<T: CodeUnit, F: CodeUnit>(ops) { pad::<T, F>(ops, Justify::Right) }

    /// `_zfill`: string, `i64` -> string.
    fn zfill_loop<T: CodeUnit>(ops) {
        let mut s = ops.input::<T>(0, 2, true);
        let width = ops.scalar::<i64>(1);
        let out = ops.output::<T>(2);
        for i in 0..ops.n {
            ops::zfill(s.get(i), width.get(i), out.get(i));
        }
        Ok(())
    }

    /// `_partition_index`: string, string, `i64` -> string, string, string.
    fn partition_index_loop<T: CodeUnit>(ops) { partition::<T>(ops, Side::Front) }
    /// `_rpartition_index`: string, string, `i64` -> string, string, string.
    fn rpartition_index_loop<T: CodeUnit>(ops) { partition::<T>(ops, Side::Back) }

    /// `_slice`: string, `isize`, `isize`, `isize` -> string.
    fn slice_loop<T: CodeUnit>(ops) {
        let mut s = ops.input::<T>(0, 4, true);
        let start = ops.scalar::<isize>(1);
        let stop = ops.scalar::<isize>(2);
        let step = ops.scalar::<isize>(3);
        let out = ops.output::<T>(4);
        for i in 0..ops.n {
            ops::slice(s.get(i), start.get(i), stop.get(i), step.get(i), out.get(i))?;
        }
        Ok(())
    }
}

/// Data type of a loop operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperandKind {
    /// `S` (`NPY_STRING`)
    Bytes,
    /// `U` (`NPY_UNICODE`), native byte order
    Unicode,
    /// `T` (`NPY_VSTRING`), only used by [`crate::vstring::loops`]
    VString,
    /// `NPY_INT64`
    Int64,
    /// `NPY_UINT64`
    UInt64,
    /// `NPY_INTP`, which is also `NPY_DEFAULT_INT`
    Intp,
    /// `NPY_BOOL`
    Bool,
}

/// How a loop determines the itemsizes of its string operands: the
/// `resolve_descriptors` functions of `string_ufuncs.cpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeRule {
    /// Only inputs are strings; they are used as they are.
    Inputs,
    /// `add`: the output holds both inputs.
    Sum,
    /// The output is as wide as the first input (`_strip_*`, `_slice`).
    LikeFirst,
    /// Like `LikeFirst`, but passing `out` is an error (`_slice`).
    LikeFirstWithoutOut,
    /// The output has to be passed; the message is used if it is not.
    OutRequired(ErrorKind, &'static str),
    /// Like `OutRequired` for `_partition_index`, whose message contains the
    /// name of the loop.
    PartitionOutRequired,
}

/// One loop of a string ufunc.
#[derive(Debug, Clone, Copy)]
pub struct LoopSpec {
    /// Name of the ufunc in `numpy._core.umath`.
    pub ufunc: &'static str,
    /// Name of the ArrayMethod, which appears in some error messages.
    pub method: &'static str,
    /// Number of inputs.
    pub nin: usize,
    /// The operands, inputs first.
    pub operands: &'static [OperandKind],
    /// The itemsizes of the operands.
    pub sizes: SizeRule,
    /// The loop.
    pub inner_loop: StringLoop,
}

impl LoopSpec {
    /// Determines the itemsize of every operand from those of the given
    /// descriptors, `None` for outputs that were not passed.
    ///
    /// The errors are those NumPy raises from `resolve_descriptors`.  Loop
    /// descriptors are always in native byte order.
    ///
    /// # Panics
    /// If `given` does not have one entry for each operand.
    pub fn resolve_elsizes(&self, given: &[Option<usize>]) -> Result<Vec<usize>> {
        assert_eq!(given.len(), self.operands.len());
        let out_missing = given[self.nin..].contains(&None);
        let mut elsizes: Vec<usize> = given
            .iter()
            .zip(self.operands)
            .map(|(size, kind)| match kind {
                OperandKind::Bytes | OperandKind::Unicode | OperandKind::VString => {
                    size.unwrap_or(0)
                }
                OperandKind::Int64 | OperandKind::UInt64 => size_of::<i64>(),
                OperandKind::Intp => size_of::<isize>(),
                OperandKind::Bool => 1,
            })
            .collect();
        match self.sizes {
            SizeRule::Inputs => {}
            SizeRule::Sum => {
                elsizes[2] = add_elsize(elsizes[0], elsizes[1])?;
            }
            SizeRule::LikeFirst => elsizes[self.nin] = elsizes[0],
            SizeRule::LikeFirstWithoutOut => {
                if !out_missing {
                    return Err(Error::type_error(format!(
                        "The '{}' ufunc does not currently support the 'out' keyword",
                        self.method
                    )));
                }
                elsizes[self.nin] = elsizes[0];
            }
            SizeRule::OutRequired(kind, message) => {
                if out_missing {
                    return Err(Error::new(kind, message));
                }
            }
            SizeRule::PartitionOutRequired => {
                if out_missing {
                    return Err(Error::type_error(format!(
                        "The '{}' ufunc requires the 'out' keyword to be set. The \
                         python wrapper in numpy.strings can be used without the \
                         out keyword.",
                        self.method
                    )));
                }
            }
        }
        Ok(elsizes)
    }
}

/// Itemsize of the result of adding strings with the given itemsizes
/// (`string_addition_resolve_descriptors`).
pub fn add_elsize(elsize1: usize, elsize2: usize) -> Result<usize> {
    let length = elsize1.saturating_add(elsize2);
    // Itemsizes can be larger, but some code may still use ints.
    if length > i32::MAX as usize {
        // NumPy means to print the number of characters, but checks the wrong
        // field of the descriptor for `U`.
        return Err(Error::type_error(format!(
            "addition result string of length {length} is too large to store inside array."
        )));
    }
    Ok(length)
}

const MULTIPLY_OUT: SizeRule = SizeRule::OutRequired(
    ErrorKind::Type,
    "The 'out' kwarg is necessary when using the string multiply ufunc \
     directly. Use numpy.strings.multiply to multiply strings without \
     specifying 'out'.",
);
const REPLACE_OUT: SizeRule = SizeRule::OutRequired(ErrorKind::Value, "out kwarg should be given");
const EXPANDTABS_OUT: SizeRule = SizeRule::OutRequired(
    ErrorKind::Type,
    "The 'out' kwarg is necessary. Use numpy.strings.expandtabs without it.",
);
const PAD_OUT: SizeRule = SizeRule::OutRequired(
    ErrorKind::Type,
    "The 'out' kwarg is necessary. Use the version in numpy.strings without it.",
);
const ZFILL_OUT: SizeRule = SizeRule::OutRequired(
    ErrorKind::Type,
    "The 'out' kwarg is necessary. Use numpy.strings.zfill without it.",
);

/// All loops that `init_string_ufuncs` registers, in the same order.
pub fn loop_specs() -> Vec<LoopSpec> {
    use OperandKind::{Bool, Bytes, Int64, Intp, Unicode};

    let mut specs = Vec::new();

    for op in [
        CompareOp::Eq,
        CompareOp::Ne,
        CompareOp::Lt,
        CompareOp::Le,
        CompareOp::Gt,
        CompareOp::Ge,
    ] {
        let spec = LoopSpec {
            ufunc: op.ufunc_name(),
            method: "templated_string_comparison",
            nin: 2,
            operands: &[Bytes, Bytes, Bool],
            sizes: SizeRule::Inputs,
            inner_loop: comparison_loop::<u8>(op, false),
        };
        specs.push(spec);
        specs.push(LoopSpec {
            operands: &[Unicode, Unicode, Bool],
            inner_loop: comparison_loop::<u32>(op, false),
            ..spec
        });
    }

    // `S` in the operand list stands for the string type of the loop.
    macro_rules! add {
        (@kind $s:ident S) => { $s };
        (@kind $s:ident $other:ident) => { $other };
        (@spec $s:ident $unit:ty, $ufunc:literal, ($($i:ident)*) -> ($($o:ident)*), $sizes:expr,
         $inner:ident) => {
            specs.push(LoopSpec {
                ufunc: $ufunc,
                method: concat!("templated_string_", $ufunc),
                nin: [$(stringify!($i)),*].len(),
                operands: &[$(add!(@kind $s $i),)* $(add!(@kind $s $o),)*],
                sizes: $sizes,
                inner_loop: $inner::<$unit>,
            });
        };
        ($ufunc:literal, $i:tt -> $o:tt, $sizes:expr, $inner:ident) => {
            add!(@spec Bytes u8, $ufunc, $i -> $o, $sizes, $inner);
            add!(@spec Unicode u32, $ufunc, $i -> $o, $sizes, $inner);
        };
        (unicode $ufunc:literal, $i:tt -> $o:tt, $sizes:expr, $inner:ident) => {
            add!(@spec Unicode u32, $ufunc, $i -> $o, $sizes, $inner);
        };
    }

    use SizeRule::Inputs;
    add!("add", (S S) -> (S), SizeRule::Sum, add_loop);
    add!("multiply", (S Int64) -> (S), MULTIPLY_OUT, multiply_strint_loop);
    add!("multiply", (Int64 S) -> (S), MULTIPLY_OUT, multiply_intstr_loop);
    add!("str_len", (S) -> (Intp), Inputs, str_len_loop);
    add!("isalpha", (S) -> (Bool), Inputs, isalpha_loop);
    add!("isalnum", (S) -> (Bool), Inputs, isalnum_loop);
    add!("isdigit", (S) -> (Bool), Inputs, isdigit_loop);
    add!("isspace", (S) -> (Bool), Inputs, isspace_loop);
    add!("islower", (S) -> (Bool), Inputs, islower_loop);
    add!("isupper", (S) -> (Bool), Inputs, isupper_loop);
    add!("istitle", (S) -> (Bool), Inputs, istitle_loop);
    add!(unicode "isdecimal", (S) -> (Bool), Inputs, isdecimal_loop);
    add!(unicode "isnumeric", (S) -> (Bool), Inputs, isnumeric_loop);
    add!("find", (S S Int64 Int64) -> (Intp), Inputs, find_loop);
    add!("rfind", (S S Int64 Int64) -> (Intp), Inputs, rfind_loop);
    add!("index", (S S Int64 Int64) -> (Intp), Inputs, index_loop);
    add!("rindex", (S S Int64 Int64) -> (Intp), Inputs, rindex_loop);
    add!("count", (S S Int64 Int64) -> (Intp), Inputs, count_loop);
    add!("_replace", (S S S Int64) -> (S), REPLACE_OUT, replace_loop);
    add!("startswith", (S S Int64 Int64) -> (Bool), Inputs, startswith_loop);
    add!("endswith", (S S Int64 Int64) -> (Bool), Inputs, endswith_loop);
    let like_first = SizeRule::LikeFirst;
    add!("_lstrip_whitespace", (S) -> (S), like_first, lstrip_whitespace_loop);
    add!("_rstrip_whitespace", (S) -> (S), like_first, rstrip_whitespace_loop);
    add!("_strip_whitespace", (S) -> (S), like_first, strip_whitespace_loop);
    add!("_lstrip_chars", (S S) -> (S), like_first, lstrip_chars_loop);
    add!("_rstrip_chars", (S S) -> (S), like_first, rstrip_chars_loop);
    add!("_strip_chars", (S S) -> (S), like_first, strip_chars_loop);
    add!("_expandtabs_length", (S Int64) -> (Intp), Inputs, expandtabs_length_loop);
    add!("_expandtabs", (S Int64) -> (S), EXPANDTABS_OUT, expandtabs_loop);

    macro_rules! add_pad {
        ($ufunc:literal, $inner:ident) => {
            let spec = LoopSpec {
                ufunc: $ufunc,
                method: concat!("templated_string_", $ufunc),
                nin: 3,
                operands: &[Bytes, Int64, Bytes, Bytes],
                sizes: PAD_OUT,
                inner_loop: $inner::<u8, u8>,
            };
            specs.push(spec);
            specs.push(LoopSpec {
                operands: &[Bytes, Int64, Unicode, Bytes],
                inner_loop: $inner::<u8, u32>,
                ..spec
            });
            specs.push(LoopSpec {
                operands: &[Unicode, Int64, Unicode, Unicode],
                inner_loop: $inner::<u32, u32>,
                ..spec
            });
            specs.push(LoopSpec {
                operands: &[Unicode, Int64, Bytes, Unicode],
                inner_loop: $inner::<u32, u8>,
                ..spec
            });
        };
    }
    add_pad!("_center", center_loop);
    add_pad!("_ljust", ljust_loop);
    add_pad!("_rjust", rjust_loop);

    add!("_zfill", (S Int64) -> (S), ZFILL_OUT, zfill_loop);
    let partition_out = SizeRule::PartitionOutRequired;
    add!("_partition_index", (S S Int64) -> (S S S), partition_out, partition_index_loop);
    add!("_rpartition_index", (S S Int64) -> (S S S), partition_out, rpartition_index_loop);
    add!(
        "_slice", (S Intp Intp Intp) -> (S), SizeRule::LikeFirstWithoutOut, slice_loop
    );

    specs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every loop is compared with NumPy in `tests/reference`; this is about
    /// what the ufuncs do not use or cannot show.
    #[test]
    fn comparison_that_ignores_trailing_whitespace() {
        let a = *b"a b\tb \0c";
        let b = *b"a\0c b\0 b";
        let mut out = [false; 4];
        let mut compare = |op, rstrip| {
            let args = [
                a.as_ptr().cast_mut(),
                b.as_ptr().cast_mut(),
                out.as_mut_ptr().cast(),
            ];
            let inner_loop = comparison_loop::<u8>(op, rstrip);
            // SAFETY: arrays of four strings with two characters.
            unsafe { inner_loop(&args, &[4], &[2, 2, 1], &[2, 2, 1]).unwrap() };
            out
        };
        assert_eq!(compare(CompareOp::Eq, true), [true, false, true, false]);
        assert_eq!(compare(CompareOp::Ne, true), [false, true, false, true]);
        assert_eq!(compare(CompareOp::Lt, true), [false, true, false, true]);
        assert_eq!(compare(CompareOp::Ge, true), [true, false, true, false]);
        assert_eq!(compare(CompareOp::Eq, false), [false; 4]);
        assert_eq!(compare(CompareOp::Gt, false), [true, false, true, false]);
    }

    #[test]
    fn rich_comparisons() {
        for (i, op) in [
            "less",
            "less_equal",
            "equal",
            "not_equal",
            "greater",
            "greater_equal",
        ]
        .into_iter()
        .enumerate()
        {
            let compare = CompareOp::from_py(i as i32).unwrap();
            assert_eq!(compare as usize, i);
            assert_eq!(compare.ufunc_name(), op);
            assert_eq!(compare.holds(Ordering::Less), op.contains("less") || i == 3);
            assert_eq!(
                compare.holds(Ordering::Equal),
                op.ends_with("equal") && i != 3
            );
            assert_eq!(
                compare.holds(Ordering::Greater),
                op.contains("greater") || i == 3
            );
        }
        assert_eq!(CompareOp::from_py(6), None);
        assert_eq!(CompareOp::from_py(-1), None);
    }

    #[test]
    fn errors_do_not_stop_all_loops() {
        // `multiply` leaves the element alone and goes on.
        let s = *b"ababa\0";
        let reps = [1i64, i64::MAX, 2];
        let mut out = [b'?'; 6];
        let args = [
            s.as_ptr().cast_mut(),
            reps.as_ptr().cast_mut().cast(),
            out.as_mut_ptr(),
        ];
        // SAFETY: arrays of three elements, strings have two characters.
        let result = unsafe { multiply_strint_loop::<u8>(&args, &[3], &[2, 8, 2], &[2, 8, 2]) };
        let error = result.unwrap_err();
        assert_eq!(error.message(), "Overflow detected in string multiply");
        assert_eq!(&out, b"ab??aa");

        // `_slice` stops.
        let args = [
            s.as_ptr().cast_mut(),
            [0isize; 3].as_ptr().cast_mut().cast(),
            [1isize; 3].as_ptr().cast_mut().cast(),
            [1isize, 0, 1].as_ptr().cast_mut().cast(),
            out.as_mut_ptr(),
        ];
        // SAFETY: as above.
        let result = unsafe { slice_loop::<u8>(&args, &[3], &[2, 8, 8, 8, 2], &[2, 8, 8, 8, 2]) };
        assert_eq!(result.unwrap_err().message(), "slice step cannot be zero");
        assert_eq!(&out, b"a\0??aa");
    }

    #[test]
    fn empty_calls() {
        for spec in loop_specs() {
            let args = vec![std::ptr::dangling_mut(); spec.operands.len()];
            let steps = vec![0; spec.operands.len()];
            let elsizes = vec![8; spec.operands.len()];
            // SAFETY: there are no elements.
            unsafe { (spec.inner_loop)(&args, &[0], &steps, &elsizes) }.unwrap();
        }
    }

    #[test]
    fn sizes_of_sums() {
        let max = i32::MAX as usize;
        assert_eq!(add_elsize(max, 0), Ok(max));
        for (a, b) in [(max, 1), (usize::MAX, 1)] {
            let error = add_elsize(a, b).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Type);
        }
    }

    #[test]
    fn scalar_operands_have_the_size_of_their_type() {
        let specs = loop_specs();
        let spec = specs
            .iter()
            .find(|spec| spec.ufunc == "startswith")
            .unwrap();
        let sizes = spec.resolve_elsizes(&[Some(3), Some(2), None, None, None]);
        assert_eq!(sizes, Ok(vec![3, 2, 8, 8, 1]));
    }
}
