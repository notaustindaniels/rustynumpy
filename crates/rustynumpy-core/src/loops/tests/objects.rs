//! Loops for objects. The host of [`testing`] checks that no reference is lost.

use super::run;
use crate::dtype::{DTypeClass, TypeNum};
use crate::error::{ErrorKind, Result};
use crate::loops::{dot, dotc, get};
use crate::object::ObjPtr;
use crate::object::testing::{self, Value};
use crate::ufunc::{LoopFn, registry};
use Value::{Bool, Float, Int};

fn text(text: &str) -> Value {
    Value::Str(text.into())
}

/// An object array.
struct Objects(Vec<ObjPtr>);

impl Objects {
    fn new(values: &[Value]) -> Objects {
        Objects(values.iter().cloned().map(testing::new).collect())
    }

    fn data(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast()
    }

    fn values(&self) -> Vec<Value> {
        // SAFETY: the array owns its objects.
        self.0
            .iter()
            .map(|&ptr| unsafe { testing::value(ptr) })
            .collect()
    }
}

impl Drop for Objects {
    fn drop(&mut self) {
        for &ptr in &self.0 {
            // SAFETY: as above.
            unsafe { testing::release(ptr) };
        }
    }
}

const SIZE: isize = size_of::<ObjPtr>() as isize;

/// Applies a loop to contiguous operands. The output holds other objects before, which
/// are still there after an error if the loop did not get that far.
fn apply(func: LoopFn, inputs: &[&[Value]]) -> (Result<()>, Vec<Value>) {
    let n = inputs[0].len();
    let mut inputs: Vec<Objects> = inputs.iter().map(|values| Objects::new(values)).collect();
    let mut out = Objects::new(&vec![text("old"); n]);
    let mut args: Vec<*mut u8> = inputs.iter_mut().map(Objects::data).collect();
    args.push(out.data());
    // SAFETY: all operands have `n` objects.
    let result = unsafe { run(func, &args, &[n as isize], &vec![SIZE; args.len()]) };
    (result, out.values())
}

fn values(ufunc: &str, inputs: &[&[Value]]) -> Vec<Value> {
    let types = ["O->O", "OO->O", "OOO->O"][inputs.len() - 1];
    let (result, values) = apply(get(ufunc, types).unwrap(), inputs);
    result.unwrap();
    values
}

#[test]
fn elementwise() {
    let _host = testing::install();
    assert_eq!(
        values("negative", &[&[Int(3), Float(-1.5)]]),
        [Int(-3), Float(1.5)]
    );
    assert_eq!(values("_ones_like", &[&[text("a")]]), [Int(1)]);
    assert_eq!(values("sin", &[&[Float(0.0)]]), [Float(0.0)]);
    assert_eq!(
        values("add", &[&[Int(1), text("a")], &[Int(2), text("b")]]),
        [Int(3), text("ab")]
    );
    // These return one of the operands.
    let (a, b) = ([Int(0), text("a")], [text("b"), Int(2)]);
    assert_eq!(values("logical_or", &[&a, &b]), [text("b"), text("a")]);
    assert_eq!(values("logical_and", &[&a, &b]), [Int(0), Int(2)]);
    assert_eq!(
        values("maximum", &[&[Int(1), Int(5)], &[Int(4), Int(2)]]),
        [Int(4), Int(5)]
    );
    assert_eq!(
        values("fmin", &[&[Int(1), Int(5)], &[Int(4), Int(2)]]),
        [Int(1), Int(2)]
    );
    assert_eq!(
        values(
            "clip",
            &[
                &[Int(1), Int(5), Int(9)],
                &[Int(3), Int(3), Int(3)],
                &[7; 3].map(Int)
            ]
        ),
        [Int(3), Int(5), Int(7)]
    );
}

#[test]
fn stops_at_the_first_error() {
    let _host = testing::install();
    let sin = get("sin", "O->O").unwrap();
    let (result, values) = apply(sin, &[&[Float(0.0), Int(1), Float(0.0)]]);
    let error = result.unwrap_err();
    assert_eq!(
        error.message(),
        "argument 1 which has no callable sin method"
    );
    assert_eq!(values, [Float(0.0), text("old"), text("old")]);

    let add = get("add", "OO->O").unwrap();
    let (result, values) = apply(add, &[&[Int(1), Int(1)], &[Int(1), text("a")]]);
    assert!(matches!(result.unwrap_err().kind(), ErrorKind::Type));
    assert_eq!(values, [Int(2), text("old")]);

    let clip = get("clip", "OOO->O").unwrap();
    let (result, values) = apply(clip, &[&[Int(1)], &[Int(3)], &[text("a")]]);
    assert!(result.is_err());
    assert_eq!(values, [text("old")]);
}

#[test]
fn comparisons() {
    let _host = testing::install();
    let mut a = Objects::new(&[Int(1), Float(f64::NAN), text("a")]);
    let mut b = Objects::new(&[Float(1.0), Int(0), text("b")]);
    let compare = |ufunc: &str, a: *mut u8, b: *mut u8| {
        let mut results = [false; 3];
        let func = get(ufunc, "OO->?").unwrap();
        let args = [a, b, results.as_mut_ptr().cast()];
        // SAFETY: all operands have three elements.
        unsafe { run(func, &args, &[3], &[SIZE, SIZE, 1]) }.map(|()| results)
    };
    let (pa, pb) = (a.data(), b.data());
    assert_eq!(compare("equal", pa, pb).unwrap(), [true, false, false]);
    assert_eq!(compare("less", pa, pb).unwrap(), [false, false, true]);
    assert_eq!(compare("not_equal", pa, pb).unwrap(), [false, true, true]);
    // A NaN differs from itself, even if it is the same object.
    assert_eq!(compare("equal", pa, pa).unwrap(), [true, false, true]);
    let to_object = [Int(1), text("a")];
    assert_eq!(
        values("equal", &[&to_object, &to_object]),
        [Bool(true), Bool(true)]
    );

    let (result, _) = apply(get("less", "OO->O").unwrap(), &[&[Int(1)], &[text("a")]]);
    assert!(result.is_err());
}

#[test]
fn null_counts_as_none() {
    let _host = testing::install();
    let mut a = Objects(vec![std::ptr::null_mut(); 2]);
    let mut out = Objects(vec![std::ptr::null_mut(); 2]);
    let func = get("logical_not", "O->O").unwrap();
    // SAFETY: both operands have two elements.
    unsafe { run(func, &[a.data(), out.data()], &[2], &[SIZE; 2]) }.unwrap();
    assert_eq!(out.values(), [Bool(true), Bool(true)]);
}

#[test]
fn reduction() {
    let _host = testing::install();
    let mut sum = Objects::new(&[text("a")]);
    let mut items = Objects::new(&[text("b"), text("c"), text("d")]);
    let args = [sum.data(), items.data(), sum.data()];
    // SAFETY: there are three items.
    unsafe { run(get("add", "OO->O").unwrap(), &args, &[3], &[0, SIZE, 0]) }.unwrap();
    assert_eq!(sum.values(), [text("abcd")]);
}

#[test]
fn products() {
    let _host = testing::install();
    let mut a = Objects::new(&[1, 2, 3, 4, 5, 6].map(Int));
    let mut b = Objects::new(&[1, 0, 2, -1, 3, 1].map(Int));
    let (pa, pb) = (a.data(), b.data());
    let product = |ufunc: &str, len: usize, dims: &[isize], steps: &[isize]| {
        let mut out = Objects::new(&vec![text("old"); len]);
        let steps: Vec<isize> = steps.iter().map(|step| step * SIZE).collect();
        // SAFETY: the operands have as many elements as `dims` says.
        unsafe {
            run(
                get(ufunc, "OO->O").unwrap(),
                &[pa, pb, out.data()],
                dims,
                &steps,
            )
        }
        .unwrap();
        out.values()
    };
    // [[1, 2, 3], [4, 5, 6]] times [[1, 0], [2, -1], [3, 1]]
    assert_eq!(
        product("matmul", 4, &[1, 2, 3, 2], &[0, 0, 0, 3, 1, 2, 1, 2, 1]),
        [14, 1, 32, 1].map(Int)
    );
    // [[1, 2, 3], [4, 5, 6]] times [1, 0, 2]
    assert_eq!(
        product("matvec", 2, &[1, 2, 3], &[0, 0, 0, 3, 1, 1, 1]),
        [7, 16].map(Int)
    );
    // [1, 2, 3] times [[1, 0], [2, -1], [3, 1]]
    assert_eq!(
        product("vecmat", 2, &[1, 3, 2], &[0, 0, 0, 1, 2, 1, 1]),
        [14, 1].map(Int)
    );
    // [1, 2, 3] times [1, 0, 2], and [4, 5, 6] times [-1, 3, 1]
    assert_eq!(
        product("vecdot", 2, &[2, 3], &[3, 3, 1, 1, 1]),
        [7, 17].map(Int)
    );
    // Sums of nothing.
    assert_eq!(product("matmul", 1, &[1, 1, 0, 1], &[0; 9]), [Int(0)]);
    assert_eq!(product("vecdot", 1, &[1, 0], &[0; 5]), [Int(0)]);
    assert_eq!(product("matvec", 1, &[1, 1, 0], &[0; 7]), [Value::None]);

    let object = TypeNum::Object;
    for (dot, empty) in [(dot(object), Value::None), (dotc(object), Int(0))] {
        let dot = dot.unwrap();
        let mut out = Objects::new(&[text("old")]);
        // SAFETY: three elements of each operand are in the arrays.
        unsafe { dot(pa, 2 * SIZE, pb, -SIZE, out.data(), 1) }.unwrap();
        assert_eq!(out.values(), [Int(1)]);
        // SAFETY: as above.
        unsafe { dot(pa, 2 * SIZE, pb, SIZE, out.data(), 3) }.unwrap();
        assert_eq!(out.values(), [Int(11)]);
        // SAFETY: as above.
        unsafe { dot(pa, SIZE, pb, SIZE, out.data(), 0) }.unwrap();
        assert_eq!(out.values(), [empty]);
    }
}

#[test]
fn error_in_a_product() {
    let _host = testing::install();
    let mut a = Objects::new(&[Int(1), Int(2)]);
    let mut b = Objects::new(&[Int(3), text("a")]);
    let mut out = Objects::new(&[text("old")]);
    let args = [a.data(), b.data(), out.data()];
    for (ufunc, dims, steps) in [
        (
            "matmul",
            &[1, 1, 2, 1][..],
            &[0, 0, 0, 0, SIZE, SIZE, 0, 0, 0][..],
        ),
        ("matvec", &[1, 1, 2], &[0, 0, 0, 0, SIZE, SIZE, 0]),
        ("vecmat", &[1, 2, 1], &[0, 0, 0, SIZE, SIZE, 0, 0]),
        ("vecdot", &[1, 2], &[0, 0, 0, SIZE, SIZE]),
    ] {
        // SAFETY: the operands have two elements and one.
        let result = unsafe { run(get(ufunc, "OO->O").unwrap(), &args, dims, steps) };
        assert!(result.is_err(), "{ufunc}");
        assert_eq!(out.values(), [text("old")]);
    }
}

/// An error ends the product of its matrices, but not the loop, which returns the last one.
#[test]
fn errors_in_products_of_several_matrices() {
    let _host = testing::install();
    // One fails to multiply, the last one to add.
    let mut a = Objects::new(&[text("a"), Int(1), Int(2), Int(1), text("a"), Int(1)]);
    let mut b = Objects::new(&[text("b"), Int(1), Int(3), Int(1), Int(1), Int(1)]);
    let mut out = Objects::new(&vec![text("old"); 3]);
    let args = [a.data(), b.data(), out.data()];
    let mut error = |matrices: isize| {
        let steps = [2 * SIZE, 2 * SIZE, SIZE, 0, SIZE, SIZE, 0, 0, 0];
        let func = get("matmul", "OO->O").unwrap();
        // SAFETY: there are three pairs of a row and a column with two elements.
        let result = unsafe { run(func, &args, &[matrices, 1, 2, 1], &steps) };
        result.unwrap_err().to_string()
    };
    assert_ne!(error(1), error(3));
    assert_eq!(out.values(), [text("old"), Int(7), text("old")]);
}

#[test]
fn parts() {
    let _host = testing::install();
    for (ufunc, expected) in [("real", [Int(3), text("a")]), ("imag", [Int(0), Int(0)])] {
        let method = registry::get(ufunc)
            .unwrap()
            .methods()
            .find(|method| method.classes[0] == DTypeClass::Num(TypeNum::Object))
            .unwrap();
        let (result, values) = apply(method.func.unwrap(), &[&[Int(3), text("a")]]);
        result.unwrap();
        assert_eq!(values, expected);
    }
}
