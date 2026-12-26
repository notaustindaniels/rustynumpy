//! Tests of whole calls. Expected values come from NumPy 2.5.3.

use super::exec::{CallArgs, Input, Outputs, prepare};
use super::literal::Literal;
use super::reduction::ReduceAxes;
use super::{Ufunc, registry, simple};
use crate::alloc::Allocated;
use crate::datetime::NAT;
use crate::dims::product;
use crate::dtype::{DType, DTypeClass, LONG_IS_64, TypeNum};
use crate::element::Element;
use crate::error::{Error, ErrorKind, Result};
use crate::flags::{Casting, Order};
use crate::match_numeric;
use crate::math::fpstatus::FpFlags;
use crate::object::{ObjPtr, testing};
use crate::raw::RawArray;
use crate::transfer::assign_array;
use crate::{errstate, warn};
use std::cell::RefCell;
use std::fmt::Display;

mod at;
mod calls;
mod extend;
mod gufuncs;
mod objects;
mod plain;
mod reductions;
mod resolution;
mod scans;

fn dt(text: &str) -> DType {
    DType::parse(text).unwrap()
}

fn find(name: &str) -> &'static Ufunc {
    registry::get(name).unwrap()
}

/// `np.array(values, dtype).reshape(shape)`. Datetimes are given as integers, and NaT as NaN.
fn array(dtype: &str, shape: &[isize], values: &[f64]) -> Allocated {
    assert_eq!(product(shape), values.len() as isize);
    if dt(dtype).num().is_datetime() {
        let tick = |&x: &f64| if x.is_nan() { NAT } else { x as i64 };
        return integers(dtype, shape, &values.iter().map(tick).collect::<Vec<_>>());
    }
    let array = Allocated::zeros(shape, dt(dtype), Order::C).unwrap();
    // SAFETY: both arrays are alive.
    unsafe { assign_array(array.raw(), &borrow(shape, values), None, Casting::Unsafe).unwrap() };
    array
}

/// Times or integers, which may be too large for [`array`].
fn integers(dtype: &str, shape: &[isize], values: &[i64]) -> Allocated {
    let array = Allocated::zeros(shape, dt(dtype), Order::C).unwrap();
    let mut target = array.raw().clone();
    target.dtype = dt(if target.dtype.is_swapped() {
        ">i8"
    } else {
        "i8"
    });
    // SAFETY: both arrays are alive.
    unsafe { assign_array(&target, &borrow(shape, values), None, Casting::Unsafe).unwrap() };
    array
}

/// An error that does not keep NumPy from computing the rest.
const OVERFLOW: &str = "OverflowError: Overflow in timedelta64 + timedelta64 addition";

/// `np.arange(n, dtype=dtype).reshape(shape)`
fn arange(dtype: &str, shape: &[isize]) -> Allocated {
    let values: Vec<f64> = (0..product(shape)).map(|i| i as f64).collect();
    array(dtype, shape, &values)
}

/// An array on memory that others own.
fn borrow<T: Element>(shape: &[isize], values: &[T]) -> RawArray {
    let data = values.as_ptr().cast_mut().cast();
    RawArray::contiguous(data, shape, DType::of::<T>(), false)
}

/// Other elements of the memory of an array. The offset and the strides count
/// elements.
fn view(array: &RawArray, offset: isize, shape: &[isize], strides: &[isize]) -> RawArray {
    let itemsize = array.itemsize() as isize;
    let strides: Vec<isize> = strides.iter().map(|stride| stride * itemsize).collect();
    let data = array.data.wrapping_offset(offset * itemsize);
    RawArray::new(data, shape, &strides, array.dtype.clone(), true)
}

/// Calls a built-in ufunc.
fn call(name: &str, inputs: &[Input<'_>]) -> Result<Allocated> {
    // SAFETY: the tests keep their arrays alive.
    unsafe { simple::call(name, inputs) }
}

fn call_with(name: &str, args: CallArgs<'_>) -> Result<Outputs> {
    // SAFETY: as above.
    unsafe { prepare(find(name), &args)?.run() }
}

/// The elements in C order.
fn elements(array: &RawArray) -> Vec<String> {
    fn read<T: Copy, D: Display>(array: &RawArray, show: impl Fn(T) -> D) -> Vec<String> {
        let native = array.dtype.to_native();
        // SAFETY: the tests keep their arrays alive.
        let copy = unsafe { crate::transfer::to_new(array, &native, Order::C).unwrap() };
        let data = copy.raw().data.cast::<T>();
        // SAFETY: the copy has this many elements next to one another.
        (0..copy.size())
            .map(|i| show(unsafe { data.add(i).read() }).to_string())
            .collect()
    }
    match array.dtype.num() {
        TypeNum::Bool => read(array, |v: u8| v != 0),
        TypeNum::Half => read(array, |v: crate::math::f16| format!("{:?}", v.to_f64())),
        TypeNum::Float => read(array, |v: f32| format!("{:?}", f64::from(v))),
        TypeNum::Double => read(array, |v: f64| format!("{v:?}")),
        TypeNum::CFloat => read(array, |v: crate::math::c64| {
            format!("{:?}{:+?}j", f64::from(v.re), f64::from(v.im))
        }),
        TypeNum::CDouble => read(array, |v: crate::math::c128| {
            format!("{:?}{:+?}j", v.re, v.im)
        }),
        TypeNum::Object => read(array, |v: ObjPtr| {
            // SAFETY: the copy holds on to its objects.
            match unsafe { testing::value(v) } {
                testing::Value::None => "None".to_string(),
                testing::Value::Bool(v) => v.to_string(),
                testing::Value::Int(v) => v.to_string(),
                testing::Value::Float(v) => format!("{v:?}"),
                testing::Value::Str(v) => v,
            }
        }),
        num if num.is_datetime() => read(array, |v: i64| match v {
            i64::MIN => "NaT".to_string(),
            v => v.to_string(),
        }),
        num => match_numeric!(num, T => read(array, |v: T| format!("{v:?}")), _ => {
            panic!("no text for {:?}", array.dtype)
        }),
    }
}

/// What the expected texts are compared with.
trait Show {
    fn show(&self) -> String;
}

impl Show for RawArray {
    fn show(&self) -> String {
        let shape: Vec<String> = self.shape.iter().map(isize::to_string).collect();
        let text = format!(
            "{}[{}] {}",
            self.dtype.typestr(),
            shape.join(","),
            elements(self).join(" ")
        );
        text.trim_end().to_string()
    }
}

impl Show for Allocated {
    fn show(&self) -> String {
        self.raw().show()
    }
}

impl<T: Show> Show for Option<T> {
    fn show(&self) -> String {
        self.as_ref().map_or("nothing".to_string(), T::show)
    }
}

impl Show for Outputs {
    fn show(&self) -> String {
        let outputs: Vec<String> = self.iter().map(Show::show).collect();
        outputs.join(" | ")
    }
}

impl Show for () {
    fn show(&self) -> String {
        "nothing".to_string()
    }
}

impl<T: Show> Show for Result<T> {
    fn show(&self) -> String {
        match self {
            Ok(value) => value.show(),
            Err(error) => describe(error),
        }
    }
}

fn show(value: impl Show) -> String {
    value.show()
}

/// Whether the text of an error says that a ufunc has no loop for a signature. As in NumPy, it
/// depends on the loops that earlier calls have found without a signature, and the tests share
/// the ufuncs.
fn says_no_loop(ufunc: &str, error: &str) -> bool {
    let for_new_types = format!(
        "TypeError: No loop matching the specified signature and casting was found for ufunc {ufunc}"
    );
    let for_known_types = format!(
        "UFuncTypeError: ufunc '{ufunc}' did not contain a loop with signature matching types "
    );
    error == for_new_types || error.starts_with(&for_known_types)
}

/// The class and the message of the Python exception.
fn describe(error: &Error) -> String {
    let class = match error.kind() {
        ErrorKind::Value => "ValueError",
        ErrorKind::Type => "TypeError",
        ErrorKind::Index => "IndexError",
        ErrorKind::Overflow => "OverflowError",
        ErrorKind::Runtime => "RuntimeError",
        ErrorKind::Axis => "AxisError",
        ErrorKind::UFunc => "UFuncTypeError",
        kind => panic!("unexpected error of kind {kind:?}: {error}"),
    };
    format!("{class}: {error}")
}

thread_local! {
    static WARNINGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// The warnings that `f` causes, including those for floating point errors.
fn warnings<T>(f: impl FnOnce() -> Result<T>) -> Vec<String> {
    let log = |text| WARNINGS.with_borrow_mut(|warnings| warnings.push(text));
    // Every test installs the same hooks, only the first of them has an effect.
    errstate::set_hook(|operation, flags| {
        let names = [
            (FpFlags::DIVIDE_BY_ZERO, "divide by zero"),
            (FpFlags::OVERFLOW, "overflow"),
            (FpFlags::UNDERFLOW, "underflow"),
            (FpFlags::INVALID, "invalid value"),
        ];
        for (flag, name) in names {
            if flags.contains(flag) {
                let text = format!("Runtime: {name} encountered in {operation}");
                WARNINGS.with_borrow_mut(|warnings| warnings.push(text));
            }
        }
        Ok(())
    });
    warn::set_hook(|kind, message| {
        let text = format!("{kind:?}: {message}");
        WARNINGS.with_borrow_mut(|warnings| warnings.push(text));
        Ok(())
    });
    WARNINGS.take();
    if let Err(error) = f() {
        log(describe(&error));
    }
    WARNINGS.take()
}
