//! Generalised ufuncs.

use super::*;
use crate::ufunc::LoopFn;
use crate::ufunc::exec::{AxesList, CoreAxes};

struct Axes<'a>(&'a [&'a [i32]]);

impl AxesList for Axes<'_> {
    fn len(&self) -> Result<usize> {
        Ok(self.0.len())
    }

    fn tuple_len(&self, i: usize) -> Option<usize> {
        Some(self.0[i].len())
    }

    fn axis(&self, i: usize, k: usize) -> Result<i32> {
        Ok(self.0[i][k])
    }
}

/// Calls a ufunc on integers from 0 in arrays of the given shapes.
fn of_shapes(
    name: &str,
    shapes: [&[isize]; 2],
    axes: CoreAxes<'_>,
    keepdims: Option<bool>,
) -> String {
    let [a, b] = shapes.map(|shape| arange("i8", shape));
    let args = CallArgs {
        inputs: &[(&a).into(), (&b).into()],
        axes,
        keepdims,
        ..CallArgs::new(&[])
    };
    show(call_with(name, args))
}

#[test]
fn core_dimensions_are_matched() {
    let of =
        |name: &str, a: &[isize], b: &[isize]| of_shapes(name, [a, b], CoreAxes::Default, None);
    assert_eq!(of("matmul", &[2, 3], &[3, 2]), "<i8[2,2] 10 13 28 40");
    assert_eq!(
        of("matmul", &[2, 1, 2, 2], &[2, 2, 1]),
        "<i8[2,2,2,1] 1 3 3 13 5 7 23 33"
    );
    assert_eq!(of("vecdot", &[2, 3], &[3]), "<i8[2] 5 14");
    assert_eq!(
        of("matvec", &[2, 3], &[4, 1, 3]),
        "<i8[4,1,2] 5 14 14 50 23 86 32 122"
    );
    assert_eq!(of("vecmat", &[2], &[2, 3]), "<i8[3] 3 4 5");
    // Some dimensions of matmul are optional.
    assert_eq!(of("matmul", &[3], &[3, 2]), "<i8[2] 10 13");
    assert_eq!(of("matmul", &[2, 3], &[3]), "<i8[2] 5 14");
    assert_eq!(of("matmul", &[3], &[3]), "<i8[] 5");
    // Without elements to add up there is zero, without results nothing.
    assert_eq!(of("matmul", &[2, 0], &[0, 2]), "<i8[2,2] 0 0 0 0");
    assert_eq!(of("matmul", &[0, 2], &[2, 3]), "<i8[0,3]");
    assert_eq!(of("vecdot", &[0, 2], &[2]), "<i8[0]");

    assert_eq!(
        of("matmul", &[2, 3], &[2, 3]),
        "ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, \
         with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)"
    );
    assert_eq!(
        of("matmul", &[], &[2, 3]),
        "ValueError: matmul: Input operand 0 does not have enough dimensions (has 0, \
         gufunc core with signature (n?,k),(k,m?)->(n?,m?) requires 1)"
    );
    assert_eq!(
        of("matvec", &[2], &[2]),
        "ValueError: matvec: Input operand 0 does not have enough dimensions (has 1, \
         gufunc core with signature (m,n),(n)->(m) requires 2)"
    );
    assert_eq!(
        of("matmul", &[2, 1, 1], &[3, 1, 1]),
        "ValueError: operands could not be broadcast together with remapped shapes \
         [original->remapped]: (2,1,1)->(2,newaxis,newaxis) \
         (3,1,1)->(3,newaxis,newaxis)  and requested shape (1,1)"
    );
}

#[test]
fn axes_can_be_chosen() {
    let matmul = |a: &[isize], b: &[isize], axes: &[&[i32]]| {
        of_shapes("matmul", [a, b], CoreAxes::Axes(&Axes(axes)), None)
    };
    assert_eq!(
        matmul(&[3, 2], &[3, 2], &[&[1, 0], &[0, 1], &[0, 1]]),
        "<i8[2,2] 20 26 26 35"
    );
    assert_eq!(
        matmul(&[2, 2, 3], &[3, 1], &[&[0, 2], &[-2, -1], &[-1, 0]]),
        "<i8[1,2,2] 5 23 14 32"
    );
    assert_eq!(
        matmul(&[2, 2], &[2, 2], &[&[0, 1], &[0, 1]]),
        "ValueError: axes should be a list with an entry for all 3 inputs and outputs; \
         entries for outputs can only be omitted if none of them has core axes."
    );
    assert_eq!(
        matmul(&[2, 2], &[2, 2], &[&[0, 1], &[0, 1], &[0]]),
        "AxisError: matmul: operand 2 has 2 core dimensions, but 1 dimensions are \
         specified by axes tuple."
    );
    assert_eq!(
        matmul(&[2, 2], &[2, 2], &[&[0, 1], &[0, 2], &[0, 1]]),
        "AxisError: axis 2 is out of bounds for array of dimension 2"
    );
    assert_eq!(
        matmul(&[2, 2], &[2, 2], &[&[0, 0], &[0, 1], &[0, 1]]),
        "ValueError: axes item 0 has value 0 repeated"
    );

    let axis = |name: &str, a: &[isize], b: &[isize], axis: i32, keepdims: Option<bool>| {
        of_shapes(name, [a, b], CoreAxes::Axis(&|| Ok(axis)), keepdims)
    };
    assert_eq!(axis("vecdot", &[3, 2], &[3, 1], 0, None), "<i8[2] 10 13");
    assert_eq!(
        axis("vecdot", &[3, 2], &[3, 1], 0, Some(true)),
        "<i8[1,2] 10 13"
    );
    assert_eq!(
        axis("vecdot", &[2, 3], &[3], 1, None),
        "AxisError: axis 1 is out of bounds for array of dimension 1"
    );
    assert_eq!(
        axis("matmul", &[2, 2], &[2, 2], 0, None),
        "TypeError: matmul: axis can only be used with a single shared core dimension, \
         not with the 3 distinct ones implied by signature (n?,k),(k,m?)->(n?,m?)."
    );
    let keep = |name: &str| of_shapes(name, [&[2, 2], &[2, 2]], CoreAxes::Default, Some(true));
    assert_eq!(keep("vecdot"), "<i8[2,1] 1 13");
    assert_eq!(
        keep("matmul"),
        "TypeError: matmul does not support keepdims: its signature \
         (n?,k),(k,m?)->(n?,m?) requires output 0 to have 2 core dimensions, but \
         keepdims can only be used when all inputs have the same number of core \
         dimensions and all outputs have no core dimensions."
    );
}

#[test]
fn outputs() {
    let (a, b) = (arange("i8", &[2, 2]), arange("i8", &[2, 2]));
    let into = |shape: &[isize], dtype: &str| {
        let out = array(dtype, shape, &vec![9.0; product(shape) as usize]);
        let args = CallArgs {
            inputs: &[(&a).into(), (&b).into()],
            outputs: &[Some(&out)],
            ..CallArgs::new(&[])
        };
        match call_with("matmul", args) {
            Ok(_) => show(out),
            error => show(error),
        }
    };
    assert_eq!(into(&[2, 2], ">f4"), ">f4[2,2] 2.0 3.0 6.0 11.0");
    assert_eq!(
        into(&[2, 2], "u4"),
        "UFuncTypeError: Cannot cast ufunc 'matmul' output from dtype('int64') to \
         dtype('uint32') with casting rule 'same_kind'"
    );
    assert_eq!(
        into(&[2, 3], "i8"),
        "ValueError: matmul: Output operand 0 has a mismatch in its core dimension 1, \
         with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 3 is different from 2)"
    );
    assert_eq!(
        into(&[2], "i8"),
        "ValueError: output operand requires a reduction along dimension -1, but the \
         reduction is not enabled. The dimension size of 1 does not match the expected \
         output shape."
    );
    assert_eq!(into(&[2, 2, 2], "i8"), "<i8[2,2,2] 2 3 6 11 2 3 6 11");
    // The output is one of the inputs, which must be copied.
    let args = CallArgs {
        inputs: &[(&a).into(), (&b).into()],
        outputs: &[Some(&a)],
        ..CallArgs::new(&[])
    };
    call_with("matmul", args).unwrap();
    assert_eq!(show(a.raw().clone()), "<i8[2,2] 2 3 6 11");
}

/// These need no iterator unless something is unusual about the operands or the output.
#[test]
fn single_matrices() {
    let matmul = |a: &RawArray, b: &RawArray, order: Order| {
        let args = CallArgs {
            inputs: &[a.into(), b.into()],
            order,
            ..CallArgs::new(&[])
        };
        let result = call_with("matmul", args).unwrap().remove(0).unwrap();
        format!("{} {:?}", result.show(), &result.strides[..])
    };
    let (a, b) = (arange("f8", &[2, 3]), arange("f8", &[3, 2]));
    let big_endian = arange(">f8", &[2, 3]);
    let transposed = view(&a, 0, &[3, 2], &[1, 3]);
    let row = arange("f8", &[1, 3]);
    let empty = arange("f8", &[3, 0]);
    assert_eq!(
        matmul(&a, &b, Order::Keep),
        "<f8[2,2] 10.0 13.0 28.0 40.0 [16, 8]"
    );
    assert_eq!(
        matmul(&a, &b, Order::C),
        "<f8[2,2] 10.0 13.0 28.0 40.0 [16, 8]"
    );
    assert_eq!(
        matmul(&a, &b, Order::F),
        "<f8[2,2] 10.0 13.0 28.0 40.0 [8, 16]"
    );
    assert_eq!(
        matmul(&a, &b, Order::Any),
        "<f8[2,2] 10.0 13.0 28.0 40.0 [16, 8]"
    );
    assert_eq!(
        matmul(&a, &transposed, Order::Keep),
        "<f8[2,2] 5.0 14.0 14.0 50.0 [16, 8]"
    );
    assert_eq!(
        matmul(&transposed, &a, Order::Any),
        "<f8[3,3] 9.0 12.0 15.0 12.0 17.0 22.0 15.0 22.0 29.0 [24, 8]"
    );
    assert_eq!(
        matmul(&big_endian, &b, Order::Keep),
        "<f8[2,2] 10.0 13.0 28.0 40.0 [16, 8]"
    );
    assert_eq!(matmul(&row, &b, Order::Keep), "<f8[1,2] 10.0 13.0 [16, 8]");
    assert_eq!(matmul(&row, &b, Order::F), "<f8[1,2] 10.0 13.0 [8, 8]");
    assert_eq!(matmul(&a, &empty, Order::Keep), "<f8[2,0] [0, 0]");

    // The size of a result can be too large.
    let zeros = [0_i8; 0];
    let [tall, wide] = [[1 << 32, 0], [0, 1 << 32]].map(|shape| borrow(&shape, &zeros));
    assert_eq!(
        show(call("matmul", &[(&tall).into(), (&wide).into()])),
        "ValueError: array is too big; `arr.size * arr.dtype.itemsize` is larger than \
         the maximum possible size."
    );

    let infinite = [f64::INFINITY, f64::NEG_INFINITY];
    let a = borrow(&[1, 2], &infinite);
    let ones = borrow(&[2, 1], &[1.0, 1.0]);
    assert_eq!(
        warnings(|| call("matmul", &[(&a).into(), (&ones).into()])),
        ["Runtime: invalid value encountered in matmul"]
    );
}

/// # Safety
/// See [`Kernel`](crate::ufunc::Kernel).
unsafe fn cumulative_sum(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    for outer in 0..dims[0] {
        let mut sum = 0.0;
        for i in 0..dims[1] {
            let item = args[0].wrapping_offset(outer * steps[0] + i * steps[2]);
            let result = args[1].wrapping_offset(outer * steps[1] + i * steps[3]);
            // SAFETY: guaranteed by the caller.
            unsafe {
                sum += item.cast::<f64>().read();
                result.cast::<f64>().write(sum);
            }
        }
    }
}

#[test]
fn sizes_in_the_signature() {
    let make = |signature: &str| {
        let mut ufunc = Ufunc::new("test", 1, 1)
            .unwrap()
            .with_signature(signature)
            .unwrap();
        // SAFETY: the loop is for `f64`.
        unsafe { ufunc.add_loop(&[TypeNum::Double; 2], LoopFn::Kernel(cumulative_sum), None) };
        ufunc
    };
    let run = |ufunc: &Ufunc, shape: &[isize]| {
        let a = arange("i4", shape);
        let inputs = [(&a).into()];
        let args = CallArgs::new(&inputs);
        // SAFETY: the array is alive.
        show(prepare(ufunc, &args).and_then(|prepared| unsafe { prepared.run() }))
    };
    let mut ufunc = make("(i)->(i)");
    assert_eq!(run(&ufunc, &[2, 3]), "<f8[2,3] 0.0 1.0 3.0 3.0 7.0 12.0");
    assert_eq!(
        run(&ufunc, &[]),
        "ValueError: test: Input operand 0 does not have enough dimensions (has 0, \
         gufunc core with signature (i)->(i) requires 1)"
    );
    let fixed = make("(3)->(3)");
    assert_eq!(run(&fixed, &[3]), "<f8[3] 0.0 1.0 3.0");
    // This is what NumPy says about `cross1d`.
    assert_eq!(
        run(&fixed, &[4]),
        "ValueError: test: Input operand 0 has a mismatch in its core dimension 0, \
         with gufunc signature (3)->(3) (size 4 is different from 3)"
    );

    // A hook can look at the dimensions, and choose those that only outputs have.
    ufunc.process_core_dims = Some(|_, dims| match dims {
        [len] if *len > 3 => Err(Error::value("too long")),
        _ => Ok(()),
    });
    assert_eq!(run(&ufunc, &[4]), "ValueError: too long");
    let mut longer = make("(i)->(j)");
    assert_eq!(
        run(&longer, &[2]),
        "ValueError: test: Output operand 0 has core dimension 0 unspecified, with \
         gufunc signature (i)->(j)"
    );
    longer.process_core_dims = Some(|_, dims| {
        dims[1] = dims[0] + 1;
        Ok(())
    });
    let a = arange("f8", &[2]);
    // SAFETY: the array is alive.
    let result = unsafe {
        prepare(&longer, &CallArgs::new(&[(&a).into()]))
            .unwrap()
            .run()
    };
    assert_eq!(*result.unwrap()[0].as_ref().unwrap().shape, [3]);
}
