//! Kernels for `S` and `U` (`umath/string_ufuncs.cpp`).
//!
//! Every kernel is generic over the [`Encoding`] and the function it applies to the
//! elements, which is a closure without captures.

use std::cmp::Ordering;

use smallvec::SmallVec;

use crate::error::Result;
use crate::loops::kernel::conjure;
use crate::strings::buffer::{self, Ascii, Buffer, BufferMut, Encoding, Justify, StartPosition};
use crate::strings::buffer::{StripType, Utf32, ascii_fill_char};
use crate::ufunc::{LoopCtx, LoopFn};

/// Calls `f` with the addresses of the `N` operands of every iteration.
///
/// # Safety
/// `f` must be fine with the operands described by the arguments of a [`LoopFn`].
#[inline(always)]
unsafe fn each<const N: usize>(
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
    mut f: impl FnMut([*mut u8; N]) -> Result<()>,
) -> Result<()> {
    let mut at: [*mut u8; N] = std::array::from_fn(|i| args[i]);
    let steps: [isize; N] = std::array::from_fn(|i| steps[i]);
    for _ in 0..dims[0] {
        f(at)?;
        for (p, s) in at.iter_mut().zip(steps) {
            *p = p.wrapping_offset(s);
        }
    }
    Ok(())
}

/// The integer at `p`.
///
/// # Safety
/// `p` points to an `int64`, which may be unaligned.
#[inline(always)]
unsafe fn int(p: *mut u8) -> i64 {
    unsafe { p.cast::<i64>().read_unaligned() }
}

/// Bytes of an input that a kernel still needs after it has begun to write. NumPy
/// reads what it has just written if an input is the output, too.
type Saved = SmallVec<[u8; 64]>;

/// The string of `n` bytes at `text`, or a copy of it in `saved` if one of the outputs
/// shares memory with it.
///
/// # Safety
/// As for [`Buffer::from_raw`]; the outputs are the only memory that gets written.
#[inline(always)]
unsafe fn stable<'a, E: Encoding>(
    text: *mut u8,
    n: usize,
    outs: &[(*mut u8, usize)],
    saved: &'a mut Saved,
) -> Buffer<'a, E> {
    let from = text as usize;
    let shared = |&(p, len): &(*mut u8, usize)| (p as usize) < from + n && from < p as usize + len;
    unsafe {
        if outs.iter().any(shared) {
            saved.clear();
            saved.extend_from_slice(std::slice::from_raw_parts(text, n));
            return Buffer::from_raw(saved.as_ptr(), n);
        }
        Buffer::from_raw(text, n)
    }
}

unsafe fn compare_loop<E, F>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    E: Encoding,
    F: Fn(Buffer<'_, E>, Buffer<'_, E>) -> bool + Copy + 'static,
{
    let (n1, n2) = (ctx.dtypes[0].itemsize(), ctx.dtypes[1].itemsize());
    let f = conjure::<F>();
    unsafe {
        each(args, dims, steps, |[a, b, out]| {
            let result = f(Buffer::from_raw(a, n1), Buffer::from_raw(b, n2));
            out.cast::<bool>().write(result);
            Ok(())
        })
    }
}

/// Loop of a comparison.
fn comparison<E, F>(_: F) -> LoopFn
where
    E: Encoding,
    F: Fn(Buffer<'_, E>, Buffer<'_, E>) -> bool + Copy + 'static,
{
    compare_loop::<E, F>
}

/// The loop of the comparison ufunc `name`. With `R`, trailing whitespace does not
/// count, which only `numpy.char` asks for.
pub(crate) fn comparison_loop<E: Encoding, const R: bool>(name: &str) -> Option<LoopFn> {
    Some(match name {
        "equal" => comparison::<E, _>(|a, b| a.equal(&b, R)),
        "not_equal" => comparison::<E, _>(|a, b| !a.equal(&b, R)),
        "less" => comparison::<E, _>(|a, b| a.compare(&b, R) == Ordering::Less),
        "less_equal" => comparison::<E, _>(|a, b| a.compare(&b, R) != Ordering::Greater),
        "greater" => comparison::<E, _>(|a, b| a.compare(&b, R) == Ordering::Greater),
        "greater_equal" => comparison::<E, _>(|a, b| a.compare(&b, R) != Ordering::Less),
        _ => return None,
    })
}

unsafe fn property_loop<E, T, F>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    E: Encoding,
    F: Fn(Buffer<'_, E>) -> T + Copy + 'static,
{
    let n = ctx.dtypes[0].itemsize();
    let f = conjure::<F>();
    unsafe {
        each(args, dims, steps, |[a, out]| {
            out.cast::<T>().write_unaligned(f(Buffer::from_raw(a, n)));
            Ok(())
        })
    }
}

/// Loop of a function of one string that returns a `bool` or an `int64`.
pub(super) fn property<E, T, F>(_: F) -> LoopFn
where
    E: Encoding,
    F: Fn(Buffer<'_, E>) -> T + Copy + 'static,
{
    property_loop::<E, T, F>
}

unsafe fn search_loop<E, T, F>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    E: Encoding,
    F: Fn(Buffer<'_, E>, Buffer<'_, E>, i64, i64) -> Result<T> + Copy + 'static,
{
    let (n1, n2) = (ctx.dtypes[0].itemsize(), ctx.dtypes[1].itemsize());
    let f = conjure::<F>();
    unsafe {
        each(args, dims, steps, |[text, sub, start, end, out]| {
            let (text, sub) = (Buffer::from_raw(text, n1), Buffer::from_raw(sub, n2));
            out.cast::<T>().write_unaligned(f(text, sub, int(start), int(end))?);
            Ok(())
        })
    }
}

/// Loop of a function of a string, another one to look for, and the part to look at.
pub(super) fn search<E, T, F>(_: F) -> LoopFn
where
    E: Encoding,
    F: Fn(Buffer<'_, E>, Buffer<'_, E>, i64, i64) -> Result<T> + Copy + 'static,
{
    search_loop::<E, T, F>
}

/// `add`
pub(super) unsafe fn add<E: Encoding>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let [n1, n2, n] = [0, 1, 2].map(|i| ctx.dtypes[i].itemsize());
    let mut saved = Saved::new();
    unsafe {
        each(args, dims, steps, |[a, b, out]| {
            // The first text may already be where it belongs.
            let b = stable::<E>(b, n2, &[(out, n)], &mut saved);
            buffer::concat(Buffer::from_raw(a, n1), b, BufferMut::from_raw(out, n))?;
            Ok(())
        })
    }
}

/// `multiply`: operand `TEXT` is the string, the other input the number.
pub(super) unsafe fn multiply<E: Encoding, const TEXT: usize>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (n1, n) = (ctx.dtypes[TEXT].itemsize(), ctx.dtypes[2].itemsize());
    let mut result = Ok(());
    let mut saved = Saved::new();
    unsafe {
        each(args, dims, steps, |at: [*mut u8; 3]| {
            let (text, out) = (at[TEXT], at[2]);
            let reps = int(at[1 - TEXT]);
            let text = stable::<E>(text, n1, &[(out, n)], &mut saved);
            // Like NumPy, skip strings that are too long and fail at the end.
            if let Err(e) = buffer::multiply(text, reps, BufferMut::from_raw(out, n)) {
                result = Err(e);
            }
            Ok(())
        })?;
    }
    result
}

/// What a kernel does beyond the function that its name says.
pub(super) trait Choice: 'static {
    type Value: Copy;
    const VALUE: Self::Value;
}

/// Marker types for the constants that select a variant of a kernel.
macro_rules! choices {
    ($($name:ident: $ty:ty = $value:expr),* $(,)?) => {$(
        pub(super) struct $name;
        impl Choice for $name {
            type Value = $ty;
            const VALUE: $ty = $value;
        }
    )*};
}
choices! {
    StripLeft: StripType = StripType::Left,
    StripRight: StripType = StripType::Right,
    StripBoth: StripType = StripType::Both,
    PadCenter: Justify = Justify::Center,
    PadLeft: Justify = Justify::Left,
    PadRight: Justify = Justify::Right,
    First: StartPosition = StartPosition::Front,
    Last: StartPosition = StartPosition::Back,
}

/// `_lstrip_whitespace` and its relatives.
pub(super) unsafe fn strip_whitespace<E: Encoding, C: Choice<Value = StripType>>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (n1, n) = (ctx.dtypes[0].itemsize(), ctx.dtypes[1].itemsize());
    unsafe {
        each(args, dims, steps, |[a, out]| {
            let text = Buffer::<E>::from_raw(a, n1);
            buffer::lrstrip_whitespace(text, C::VALUE, BufferMut::from_raw(out, n))?;
            Ok(())
        })
    }
}

/// `_lstrip_chars` and its relatives.
pub(super) unsafe fn strip_chars<E: Encoding, C: Choice<Value = StripType>>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let [n1, n2, n] = [0, 1, 2].map(|i| ctx.dtypes[i].itemsize());
    unsafe {
        each(args, dims, steps, |[a, chars, out]| {
            let (text, chars) = (Buffer::<E>::from_raw(a, n1), Buffer::from_raw(chars, n2));
            buffer::lrstrip_chars(text, chars, C::VALUE, BufferMut::from_raw(out, n))?;
            Ok(())
        })
    }
}

/// `_replace`
pub(super) unsafe fn replace<E: Encoding>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let [n1, n2, n3, _, n] = [0, 1, 2, 3, 4].map(|i| ctx.dtypes[i].itemsize());
    let [mut s1, mut s2, mut s3] = [(); 3].map(|_| Saved::new());
    unsafe {
        each(args, dims, steps, |[a, old, new, count, out]| {
            let count = int(count);
            let outs = [(out, n)];
            let text = stable::<E>(a, n1, &outs, &mut s1);
            let old = stable::<E>(old, n2, &outs, &mut s2);
            let new = stable::<E>(new, n3, &outs, &mut s3);
            buffer::replace(text, old, new, count, BufferMut::from_raw(out, n))?;
            Ok(())
        })
    }
}

/// `_expandtabs_length`
pub(super) unsafe fn expandtabs_length<E: Encoding>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let n = ctx.dtypes[0].itemsize();
    unsafe {
        each(args, dims, steps, |[a, tabsize, out]| {
            let len = buffer::expandtabs_length(Buffer::<E>::from_raw(a, n), int(tabsize))?;
            out.cast::<i64>().write_unaligned(len);
            Ok(())
        })
    }
}

/// Loop of `f(text, number, out)`.
unsafe fn sized_loop<E, F>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()>
where
    E: Encoding,
    F: Fn(Buffer<'_, E>, i64, BufferMut<'_, E>) -> Result<usize> + Copy + 'static,
{
    let (n1, n) = (ctx.dtypes[0].itemsize(), ctx.dtypes[2].itemsize());
    let f = conjure::<F>();
    let mut saved = Saved::new();
    unsafe {
        each(args, dims, steps, |[a, number, out]| {
            let number = int(number);
            let text = stable::<E>(a, n1, &[(out, n)], &mut saved);
            f(text, number, BufferMut::from_raw(out, n))?;
            Ok(())
        })
    }
}

fn sized<E, F>(_: F) -> LoopFn
where
    E: Encoding,
    F: Fn(Buffer<'_, E>, i64, BufferMut<'_, E>) -> Result<usize> + Copy + 'static,
{
    sized_loop::<E, F>
}

/// `_expandtabs`
pub(super) fn expandtabs<E: Encoding>() -> LoopFn {
    sized::<E, _>(|text, tabsize, out| buffer::expandtabs(text, tabsize, out))
}

/// `_zfill`
pub(super) fn zfill<E: Encoding>() -> LoopFn {
    sized::<E, _>(|text, width, out| buffer::zfill(text, width, out))
}

/// Encodings of a text and of the character to fill it with.
pub(super) trait FillOf<E: Encoding>: Encoding {
    fn fill(code: u32) -> Result<u32> {
        Ok(code)
    }
}
impl FillOf<Ascii> for Ascii {}
impl FillOf<Utf32> for Ascii {}
impl FillOf<Utf32> for Utf32 {}
impl FillOf<Ascii> for Utf32 {
    fn fill(code: u32) -> Result<u32> {
        ascii_fill_char(code)
    }
}

/// `_center`, `_ljust` and `_rjust`
pub(super) unsafe fn pad<E: Encoding, F: FillOf<E>, C: Choice<Value = Justify>>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let [n1, _, n3, n] = [0, 1, 2, 3].map(|i| ctx.dtypes[i].itemsize());
    let mut saved = Saved::new();
    unsafe {
        each(args, dims, steps, |[a, width, fill, out]| {
            // An empty fill character reads as NUL.
            let fill = F::fill(Buffer::<F>::from_raw(fill, n3).first().unwrap_or(0))?;
            let width = int(width);
            let text = stable::<E>(a, n1, &[(out, n)], &mut saved);
            buffer::pad(text, width, fill, C::VALUE, BufferMut::from_raw(out, n))?;
            Ok(())
        })
    }
}

/// `_partition_index` and `_rpartition_index`
pub(super) unsafe fn partition<E: Encoding, C: Choice<Value = StartPosition>>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let [n1, n2, _, m1, m2, m3] = [0, 1, 2, 3, 4, 5].map(|i| ctx.dtypes[i].itemsize());
    let (mut s1, mut s2) = (Saved::new(), Saved::new());
    unsafe {
        each(args, dims, steps, |[a, sep, position, out1, out2, out3]| {
            let position = int(position);
            let outs = [(out1, m1), (out2, m2), (out3, m3)];
            let text = stable::<E>(a, n1, &outs, &mut s1);
            let sep = stable::<E>(sep, n2, &outs, &mut s2);
            let outs = outs.map(|(p, n)| BufferMut::from_raw(p, n));
            buffer::partition(text, sep, position, C::VALUE, outs)?;
            Ok(())
        })
    }
}

/// `_slice`
pub(super) unsafe fn slice<E: Encoding>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (n1, n) = (ctx.dtypes[0].itemsize(), ctx.dtypes[4].itemsize());
    unsafe {
        each(args, dims, steps, |[a, start, stop, step, out]| {
            let text = Buffer::<E>::from_raw(a, n1);
            let (start, stop, step) = (int(start), int(stop), int(step));
            buffer::slice(text, start, stop, step, BufferMut::from_raw(out, n))?;
            Ok(())
        })
    }
}
