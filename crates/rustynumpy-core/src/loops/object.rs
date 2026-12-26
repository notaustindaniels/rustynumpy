//! Loops for `object` arrays.
//!
//! Ported from the object loops of `loops.c.src` and `matmul.c.src`, `OBJECT_dot` in
//! `arraytypes.c.src`, and the functions in `funcs.inc.src`. What an operation does to an
//! object is up to the [`ObjectVTable`] of the host. All loops stop at the first error.
//!
//! Elements may be null, which counts as `None`. The old values of outputs are released.
//!
//! Everything that is asked of an object can run code that puts other objects into the arrays, so
//! an element has to be read right before it is used, and once for each use.

use super::isa::instance;
use crate::dtype::TypeNum;
use crate::error::Result;
use crate::object::{self, Compare, ObjBinary, ObjPtr, ObjUnary, ObjectVTable};
use crate::ufunc::{LoopCtx, LoopFn};
use std::ffi::c_long;
use std::mem::ManuallyDrop;

/// The loop of a ufunc other than those of the `matmul` family.
pub(super) fn get(ufunc: &str, types: &str) -> Option<LoopFn> {
    match types {
        "O->O" => unary_function(ufunc),
        "OO->O" => binary_function(ufunc).or_else(|| comparison(ufunc, false)),
        "OO->?" => comparison(ufunc, true),
        "OOO->O" if ufunc == "clip" => Some(LoopFn::Strided(clip)),
        _ => None,
    }
}

/// The names of the ufuncs that call a method of the object, and of the methods.
macro_rules! unary_methods {
    ($ufunc:expr, $($name:literal => $method:literal,)*) => {
        match $ufunc {
            $($name => Some(unary(|vtable, x, index| {
                // SAFETY: the loop passes a live object or null.
                unsafe { (vtable.unary)(ObjUnary::Method { name: $method, index }, x) }
            })),)*
            _ => None,
        }
    };
}

fn unary_function(ufunc: &str) -> Option<LoopFn> {
    /// A loop that applies one operation of the host.
    macro_rules! operation {
        ($operation:ident) => {
            // SAFETY: the loop passes a live object or null.
            unary(|vtable, x, _| unsafe { (vtable.unary)(ObjUnary::$operation, x) })
        };
    }
    Some(match ufunc {
        "positive" => operation!(Positive),
        "negative" => operation!(Negative),
        "absolute" => operation!(Absolute),
        "invert" => operation!(Invert),
        "logical_not" => operation!(LogicalNot),
        "sign" => operation!(Sign),
        "square" => operation!(Square),
        "reciprocal" => operation!(Reciprocal),
        "_ones_like" => operation!(OnesLike),
        "floor" => operation!(Floor),
        "ceil" => operation!(Ceil),
        "trunc" => operation!(Trunc),
        _ => {
            return unary_methods!(ufunc,
                "conjugate" => "conjugate",
                "degrees" => "degrees",
                "rad2deg" => "rad2deg",
                "radians" => "radians",
                "deg2rad" => "deg2rad",
                "arccos" => "arccos",
                "arccosh" => "arccosh",
                "arcsin" => "arcsin",
                "arcsinh" => "arcsinh",
                "arctan" => "arctan",
                "arctanh" => "arctanh",
                "cos" => "cos",
                "sin" => "sin",
                "tan" => "tan",
                "cosh" => "cosh",
                "sinh" => "sinh",
                "tanh" => "tanh",
                "exp" => "exp",
                "exp2" => "exp2",
                "expm1" => "expm1",
                "log" => "log",
                "log2" => "log2",
                "log10" => "log10",
                "log1p" => "log1p",
                "sqrt" => "sqrt",
                "cbrt" => "cbrt",
                "fabs" => "fabs",
                "rint" => "rint",
                "bitwise_count" => "bit_count",
            );
        }
    })
}

fn binary_function(ufunc: &str) -> Option<LoopFn> {
    /// A loop that applies one operation of the host.
    macro_rules! operation {
        ($($operation:tt)*) => {
            // SAFETY: the loop passes live objects or null.
            binary(|vtable, a, b| unsafe { (vtable.binary)(ObjBinary::$($operation)*, a, b) })
        };
    }
    Some(match ufunc {
        "add" => operation!(Add),
        "subtract" => operation!(Subtract),
        "multiply" => operation!(Multiply),
        "divide" => operation!(TrueDivide),
        "floor_divide" => operation!(FloorDivide),
        "remainder" => operation!(Remainder),
        "power" => operation!(Power),
        "left_shift" => operation!(LeftShift),
        "right_shift" => operation!(RightShift),
        "bitwise_and" => operation!(And),
        "bitwise_or" => operation!(Or),
        "bitwise_xor" => operation!(Xor),
        "logical_and" => operation!(LogicalAnd),
        "logical_or" => operation!(LogicalOr),
        "logical_xor" => operation!(LogicalXor),
        "maximum" | "fmax" => operation!(Maximum),
        "minimum" | "fmin" => operation!(Minimum),
        "gcd" => operation!(Gcd),
        "lcm" => operation!(Lcm),
        "fmod" => operation!(Method("fmod")),
        "arctan2" => operation!(Method("arctan2")),
        "hypot" => operation!(Method("hypot")),
        _ => return None,
    })
}

/// `object_get_comp_strided_loop` for the attribute `real`.
pub(super) fn real() -> LoopFn {
    // SAFETY: the loop passes a live object or null.
    unary(|vtable, x, _| unsafe { (vtable.unary)(ObjUnary::Real, x) })
}

/// `object_get_comp_strided_loop` for the attribute `imag`.
pub(super) fn imag() -> LoopFn {
    // SAFETY: the loop passes a live object or null.
    unary(|vtable, x, _| unsafe { (vtable.unary)(ObjUnary::Imag, x) })
}

/// The comparisons, which give bools or whatever the objects themselves return.
fn comparison(ufunc: &str, to_bool: bool) -> Option<LoopFn> {
    fn choose<F: Fn() -> Compare + Copy + 'static>(_: F, to_bool: bool) -> LoopFn {
        LoopFn::Strided(if to_bool {
            compare_to_bool::<F>
        } else {
            compare::<F>
        })
    }
    Some(match ufunc {
        "equal" => choose(|| Compare::Eq, to_bool),
        "not_equal" => choose(|| Compare::Ne, to_bool),
        "less" => choose(|| Compare::Lt, to_bool),
        "less_equal" => choose(|| Compare::Le, to_bool),
        "greater" => choose(|| Compare::Gt, to_bool),
        "greater_equal" => choose(|| Compare::Ge, to_bool),
        _ => return None,
    })
}

/// The loops of `matmul`, `matvec`, `vecmat` and `vecdot`.
pub(super) fn product(ufunc: &str) -> Option<LoopFn> {
    Some(LoopFn::Strided(match ufunc {
        "matmul" => matmul,
        "matvec" => matvec,
        "vecmat" => vecmat,
        "vecdot" => vecdot,
        _ => return None,
    }))
}

/// The host, with the operations that several loops need.
#[derive(Clone, Copy)]
struct Host(&'static ObjectVTable);

impl Host {
    fn get() -> Result<Host> {
        object::vtable().map(Host)
    }

    /// Takes over a new reference.
    fn own(self, ptr: ObjPtr) -> Owned {
        Owned { ptr, host: self }
    }

    /// # Safety
    /// The operands must be live objects or null.
    unsafe fn binary(self, operation: ObjBinary, a: ObjPtr, b: ObjPtr) -> Result<Owned> {
        // SAFETY: guaranteed by the caller.
        unsafe { (self.0.binary)(operation, a, b) }.map(|ptr| self.own(ptr))
    }

    /// # Safety
    /// As for [`Host::binary`].
    unsafe fn unary(self, operation: ObjUnary, a: ObjPtr) -> Result<Owned> {
        // SAFETY: guaranteed by the caller.
        unsafe { (self.0.unary)(operation, a) }.map(|ptr| self.own(ptr))
    }

    /// The host's integer 0.
    fn zero(self) -> Result<Owned> {
        let zero: c_long = 0;
        // SAFETY: the element is of the type that the dtype describes.
        let ptr = unsafe { (self.0.getitem)(&TypeNum::Long.into(), (&raw const zero).cast()) }?;
        Ok(self.own(ptr))
    }

    /// The host's `False`.
    fn no(self) -> Result<Owned> {
        let no = false;
        // SAFETY: as above.
        let ptr = unsafe { (self.0.getitem)(&TypeNum::Bool.into(), (&raw const no).cast()) }?;
        Ok(self.own(ptr))
    }
}

/// A reference that a loop has to give back or store.
struct Owned {
    ptr: ObjPtr,
    host: Host,
}

impl Owned {
    /// Stores the object in an element, and releases the one that was there.
    ///
    /// # Safety
    /// `out` must point to a reference that belongs to the array, or null.
    unsafe fn store(self, out: *mut u8) {
        let this = ManuallyDrop::new(self);
        // SAFETY: guaranteed by the caller.
        unsafe {
            let old = out.cast::<ObjPtr>().replace(this.ptr);
            if !old.is_null() {
                (this.host.0.decref)(old);
            }
        }
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: gives up a reference that belongs to this value.
        unsafe { (self.host.0.decref)(self.ptr) };
    }
}

/// The element of an object array at `ptr`.
///
/// # Safety
/// There must be one.
unsafe fn read(ptr: *const u8) -> ObjPtr {
    // SAFETY: guaranteed by the caller.
    unsafe { ptr.cast::<ObjPtr>().read() }
}

/// A loop that computes `f(host, a, i)`, where `i` counts the elements.
fn unary<F>(_: F) -> LoopFn
where
    F: Fn(&ObjectVTable, ObjPtr, usize) -> Result<ObjPtr> + Copy + 'static,
{
    LoopFn::Strided(unary_loop::<F>)
}

/// `PyUFunc_O_O` and `PyUFunc_O_O_method`
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn unary_loop<F>(
    _: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()>
where
    F: Fn(&ObjectVTable, ObjPtr, usize) -> Result<ObjPtr> + Copy + 'static,
{
    let (host, f) = (Host::get()?, instance::<F>());
    for i in 0..dims[0] {
        let at = |k: usize| args[k].wrapping_offset(i * steps[k]);
        // SAFETY: forwarded from the caller.
        unsafe {
            let value = f(host.0, read(at(0)), i as usize)?;
            host.own(value).store(at(1));
        }
    }
    Ok(())
}

/// A loop that computes `f(host, a, b)`.
fn binary<F>(_: F) -> LoopFn
where
    F: Fn(&ObjectVTable, ObjPtr, ObjPtr) -> Result<ObjPtr> + Copy + 'static,
{
    LoopFn::Strided(binary_loop::<F>)
}

/// `PyUFunc_OO_O` and `PyUFunc_OO_O_method`
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn binary_loop<F>(
    _: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()>
where
    F: Fn(&ObjectVTable, ObjPtr, ObjPtr) -> Result<ObjPtr> + Copy + 'static,
{
    let (host, f) = (Host::get()?, instance::<F>());
    for i in 0..dims[0] {
        let at = |k: usize| args[k].wrapping_offset(i * steps[k]);
        // SAFETY: forwarded from the caller.
        unsafe {
            let value = f(host.0, read(at(0)), read(at(1)))?;
            host.own(value).store(at(2));
        }
    }
    Ok(())
}

/// `OBJECT_OO_O_@kind@`, where `F` returns the comparison.
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn compare<F: Fn() -> Compare + Copy + 'static>(
    _: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    let (host, comparison) = (Host::get()?, instance::<F>()());
    for i in 0..dims[0] {
        let at = |k: usize| args[k].wrapping_offset(i * steps[k]);
        // SAFETY: forwarded from the caller.
        unsafe {
            let value = (host.0.compare)(comparison, read(at(0)), read(at(1)))?;
            host.own(value).store(at(2));
        }
    }
    Ok(())
}

/// `OBJECT_@kind@`, where `F` returns the comparison.
///
/// This asks for the truth value of what the objects return, because comparing them
/// directly to a bool regards an object as equal to itself, even if it is a NaN.
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn compare_to_bool<F: Fn() -> Compare + Copy + 'static>(
    _: &LoopCtx<'_>,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    let (host, comparison) = (Host::get()?, instance::<F>()());
    for i in 0..dims[0] {
        let at = |k: usize| args[k].wrapping_offset(i * steps[k]);
        // SAFETY: forwarded from the caller.
        unsafe {
            let value = (host.0.compare)(comparison, read(at(0)), read(at(1)))?;
            let value = host.own(value);
            at(2).cast::<bool>().write((host.0.is_true)(value.ptr)?);
        }
    }
    Ok(())
}

/// `npy_ObjectClip` for every element.
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn clip(_: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
    let host = Host::get()?;
    for i in 0..dims[0] {
        let at = |k: usize| args[k].wrapping_offset(i * steps[k]);
        // SAFETY: forwarded from the caller.
        unsafe {
            let raised = host.binary(ObjBinary::Maximum, read(at(0)), read(at(1)))?;
            host.binary(ObjBinary::Minimum, raised.ptr, read(at(2)))?
                .store(at(3));
        }
    }
    Ok(())
}

/// Adds `term` to `sum`, or starts a sum with it.
fn accumulate(host: Host, sum: Option<Owned>, term: Owned) -> Result<Option<Owned>> {
    let Some(sum) = sum else {
        return Ok(Some(term));
    };
    // SAFETY: both references are alive.
    unsafe { host.binary(ObjBinary::Add, sum.ptr, term.ptr) }.map(Some)
}

/// `OBJECT_dot`
///
/// # Safety
/// See [`DotFn`](super::dot::DotFn).
pub(super) unsafe fn dot(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) -> Result<()> {
    let host = Host::get()?;
    let mut sum = None;
    for i in 0..n as isize {
        // SAFETY: forwarded from the caller.
        let term = unsafe {
            let (x, y) = (
                read(a.wrapping_offset(i * sa)),
                read(b.wrapping_offset(i * sb)),
            );
            if x.is_null() || y.is_null() {
                host.no()?
            } else {
                host.binary(ObjBinary::Multiply, x, y)?
            }
        };
        sum = accumulate(host, sum, term)?;
    }
    // SAFETY: as above. There is nothing to release if null is replaced by null.
    unsafe {
        match sum {
            Some(sum) => sum.store(out),
            None => {
                let old = out.cast::<ObjPtr>().replace(std::ptr::null_mut());
                if !old.is_null() {
                    (host.0.decref)(old);
                }
            }
        }
    }
    Ok(())
}

/// `OBJECT_dotc`
///
/// # Safety
/// See [`DotFn`](super::dot::DotFn).
pub(super) unsafe fn dotc(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    out: *mut u8,
    n: usize,
) -> Result<()> {
    let host = Host::get()?;
    let mut sum = None;
    for i in 0..n as isize {
        // SAFETY: forwarded from the caller.
        let term = unsafe {
            let x = host.unary(ObjUnary::Conjugate, read(a.wrapping_offset(i * sa)))?;
            // Not earlier, since that may have taken elements out of the arrays.
            host.binary(ObjBinary::Multiply, x.ptr, read(b.wrapping_offset(i * sb)))?
        };
        sum = accumulate(host, sum, term)?;
    }
    let sum = sum.map_or_else(|| host.zero(), Ok)?;
    // SAFETY: as above.
    unsafe { sum.store(out) };
    Ok(())
}

/// `OBJECT_matmul`. A product that fails is the end for a matrix, but not for those that
/// follow, so the last exception is the one that NumPy raises.
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn matmul(_: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
    let host = Host::get()?;
    let mut outcome = Ok(());
    for i in 0..dims[0] {
        let args = [0, 1, 2].map(|k| args[k].wrapping_offset(i * steps[k]));
        // SAFETY: forwarded from the caller.
        let result = unsafe { matrix_product(host, args, &dims[1..], &steps[3..]) };
        if result.is_err() {
            outcome = result;
        }
    }
    outcome
}

/// `OBJECT_matmul_inner_noblas`
///
/// # Safety
/// As for [`matmul`], for one of the matrices.
unsafe fn matrix_product(
    host: Host,
    args: [*mut u8; 3],
    dims: &[isize],
    steps: &[isize],
) -> Result<()> {
    let &[m, n, p] = dims.first_chunk().expect("three core dimensions");
    let &[is1_m, is1_n, is2_n, is2_p, os_m, os_p] = steps.first_chunk().expect("six of them");
    for i in 0..m {
        for j in 0..p {
            let a = args[0].wrapping_offset(i * is1_m);
            let b = args[1].wrapping_offset(j * is2_p);
            let mut sum = None;
            for k in 0..n {
                let (a, b) = (a.wrapping_offset(k * is1_n), b.wrapping_offset(k * is2_n));
                // SAFETY: forwarded from the caller.
                let term = unsafe { host.binary(ObjBinary::Multiply, read(a), read(b))? };
                sum = accumulate(host, sum, term)?;
            }
            let sum = sum.map_or_else(|| host.zero(), Ok)?;
            // SAFETY: as above.
            unsafe { sum.store(args[2].wrapping_offset(i * os_m + j * os_p)) };
        }
    }
    Ok(())
}

/// `OBJECT_matvec`, which conjugates nothing.
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn matvec(_: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
    let &[outer, m, n] = dims.first_chunk().expect("two core dimensions");
    let &[s0, s1, s2, is1_m, is1_n, is2_n, os_m] = steps.first_chunk().expect("four of them");
    for o in 0..outer {
        for i in 0..m {
            let a = args[0].wrapping_offset(o * s0 + i * is1_m);
            let b = args[1].wrapping_offset(o * s1);
            let out = args[2].wrapping_offset(o * s2 + i * os_m);
            // SAFETY: forwarded from the caller.
            unsafe { dot(a, is1_n, b, is2_n, out, n as usize)? };
        }
    }
    Ok(())
}

/// `OBJECT_vecmat`, which conjugates the vector.
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn vecmat(_: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
    let &[outer, n, m] = dims.first_chunk().expect("two core dimensions");
    let &[s0, s1, s2, is1_n, is2_n, is2_m, os_m] = steps.first_chunk().expect("four of them");
    for o in 0..outer {
        for i in 0..m {
            let a = args[0].wrapping_offset(o * s0);
            let b = args[1].wrapping_offset(o * s1 + i * is2_m);
            let out = args[2].wrapping_offset(o * s2 + i * os_m);
            // SAFETY: forwarded from the caller.
            unsafe { dotc(a, is1_n, b, is2_n, out, n as usize)? };
        }
    }
    Ok(())
}

/// `OBJECT_vecdot`, which conjugates the first vector.
///
/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn vecdot(_: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
    let &[outer, n] = dims.first_chunk().expect("one core dimension");
    let &[s0, s1, s2, is1, is2] = steps.first_chunk().expect("two of them");
    for o in 0..outer {
        let a = args[0].wrapping_offset(o * s0);
        let b = args[1].wrapping_offset(o * s1);
        let out = args[2].wrapping_offset(o * s2);
        // SAFETY: forwarded from the caller.
        unsafe { dotc(a, is1, b, is2, out, n as usize)? };
    }
    Ok(())
}
