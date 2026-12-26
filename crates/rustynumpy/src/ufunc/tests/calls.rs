//! Element-wise calls.

use super::*;
use crate::flags::ArrayFlags;
use crate::ufunc::exec::call_number;

fn int(value: i128) -> Literal {
    Literal::int(value)
}

#[test]
fn python_scalars_adapt() {
    let add = |dtype: &str, literal: &Literal| {
        show(call(
            "add",
            &[(&arange(dtype, &[3])).into(), literal.into()],
        ))
    };
    assert_eq!(add("u1", &int(1)), "|u1[3] 1 2 3");
    assert_eq!(
        add("u1", &int(300)),
        "OverflowError: Python integer 300 out of bounds for uint8"
    );
    assert_eq!(
        add("i1", &int(-129)),
        "OverflowError: Python integer -129 out of bounds for int8"
    );
    assert_eq!(
        add("u8", &int(-1)),
        "OverflowError: Python integer -1 out of bounds for uint64"
    );
    assert_eq!(add("f2", &int(1)), "<f2[3] 1.0 2.0 3.0");
    assert_eq!(add("?", &int(2)), "<i8[3] 2 3 3");
    assert_eq!(add("i1", &Literal::float(0.5)), "<f8[3] 0.5 1.5 2.5");
    assert_eq!(add("f4", &Literal::float(0.5)), "<f4[3] 0.5 1.5 2.5");
    let complex = Literal::complex(crate::math::c128::new(0.5, -2.0));
    assert_eq!(add("f4", &complex), "<c8[3] 0.5-2.0j 1.5-2.0j 2.5-2.0j");
    assert_eq!(add("m8[s]", &int(5)), "<m8[s][3] 5 6 7");
    // The dtype of 0-d arrays matters.
    let zero_d = array("f8", &[], &[0.5]);
    let result = call("add", &[(&arange("f4", &[3])).into(), (&zero_d).into()]);
    assert_eq!(show(result), "<f8[3] 0.5 1.5 2.5");
    // There is nothing to adapt to.
    let result = call("add", &[(&int(1)).into(), (&Literal::float(0.5)).into()]);
    assert_eq!(show(result), "<f8[] 1.5");
    assert_eq!(show(call("negative", &[(&int(2)).into()])), "<i8[] -2");
    assert_eq!(
        show(call("negative", &[(&int(1 << 63)).into()])),
        "<u8[] 9223372036854775808".replace("<u8", dt("Q").typestr().as_str())
    );
}

#[test]
fn memory_layout_follows_the_inputs() {
    let a = arange("i4", &[2, 3, 4]);
    let call_in = |order: Order, a: &RawArray, b: &RawArray| {
        let args = CallArgs {
            inputs: &[a.into(), b.into()],
            order,
            ..CallArgs::new(&[])
        };
        let sum = call_with("add", args).unwrap().remove(0).unwrap();
        (sum.shape.to_vec(), sum.strides.to_vec())
    };
    let f = a.reversed();
    assert_eq!(
        call_in(Order::Keep, &f, &f),
        (vec![4, 3, 2], vec![4, 16, 48])
    );
    assert_eq!(call_in(Order::C, &f, &f), (vec![4, 3, 2], vec![24, 8, 4]));
    assert_eq!(call_in(Order::F, &a, &a), (vec![2, 3, 4], vec![4, 8, 24]));
    assert_eq!(
        call_in(Order::Any, &f, &f),
        (vec![4, 3, 2], vec![4, 16, 48])
    );
    let mixed = a.transpose(&[1, 0, 2]);
    assert_eq!(
        call_in(Order::Keep, &mixed, &mixed),
        (vec![3, 2, 4], vec![16, 48, 4])
    );
    assert_eq!(
        call_in(Order::Any, &mixed, &mixed),
        (vec![3, 2, 4], vec![32, 16, 4])
    );
    // The first operand decides if they disagree, unless it is broadcast.
    let c = arange("i4", &[4, 3, 2]);
    assert_eq!(
        call_in(Order::Keep, &f, &c),
        (vec![4, 3, 2], vec![24, 8, 4])
    );
    let row = arange("i4", &[2]);
    assert_eq!(
        call_in(Order::Keep, &row, &f),
        (vec![4, 3, 2], vec![4, 16, 48])
    );
    // Negative strides are undone, but not mirrored.
    let back = view(&a, 23, &[2, 3, 4], &[-12, -4, -1]);
    assert_eq!(
        call_in(Order::Keep, &back, &back),
        (vec![2, 3, 4], vec![48, 16, 4])
    );
}

#[test]
fn any_memory_can_be_read() {
    let a = arange("i4", &[4, 6]);
    let parts = view(&a, 22, &[2, 3], &[-12, -2]);
    let odd = view(&a, 1, &[2, 3], &[6, 2]);
    assert_eq!(
        show(call("subtract", &[(&parts).into(), (&odd).into()])),
        "<i4[2,3] 21 17 13 3 -1 -5"
    );
    let repeated = view(&a, 3, &[2, 3], &[0, 1]);
    assert_eq!(
        show(call("multiply", &[(&repeated).into(), (&odd).into()])),
        "<i4[2,3] 3 12 25 21 36 55"
    );
    // Two bytes into an item.
    let mut shifted = view(&a, 0, &[3], &[2]);
    shifted.data = shifted.data.wrapping_add(2);
    shifted.update_flags();
    assert!(!shifted.is_aligned());
    assert_eq!(
        show(call("add", &[(&shifted).into(), (&int(1)).into()])),
        "<i4[3] 65537 196609 327681"
    );
    let swapped = arange(">i2", &[3]);
    assert_eq!(
        show(call("add", &[(&swapped).into(), (&swapped).into()])),
        "<i2[3] 0 2 4"
    );
    let empty = view(&a, 0, &[2, 0], &[6, 1]);
    assert_eq!(
        show(call("add", &[(&empty).into(), (&int(1)).into()])),
        "<i4[2,0]"
    );
    let wrong = arange("i4", &[2]);
    assert_eq!(
        show(call("add", &[(&odd).into(), (&wrong).into()])),
        "ValueError: operands could not be broadcast together with shapes (2,3) (2,) "
    );
}

#[test]
fn outputs_must_fit() {
    let (a, b) = (arange("f8", &[3]), arange("i8", &[2, 1]));
    let add_into = |shape: &[isize], dtype: &str, casting: Casting| {
        let out = array(dtype, shape, &vec![9.0; product(shape) as usize]);
        let args = CallArgs {
            inputs: &[(&a).into(), (&b).into()],
            outputs: &[Some(&out)],
            casting,
            ..CallArgs::new(&[])
        };
        match call_with("add", args) {
            Ok(outputs) => {
                assert!(matches!(&outputs[..], [None]));
                show(out)
            }
            error => show(error),
        }
    };
    let same_kind = Casting::SameKind;
    assert_eq!(
        add_into(&[2, 3], "f8", same_kind),
        "<f8[2,3] 0.0 1.0 2.0 1.0 2.0 3.0"
    );
    assert_eq!(
        add_into(&[2, 3], "f4", same_kind),
        "<f4[2,3] 0.0 1.0 2.0 1.0 2.0 3.0"
    );
    assert_eq!(
        add_into(&[2, 3], "i4", Casting::Unsafe),
        "<i4[2,3] 0 1 2 1 2 3"
    );
    assert_eq!(
        add_into(&[2, 3], "i4", same_kind),
        "UFuncTypeError: Cannot cast ufunc 'add' output from dtype('float64') to \
         dtype('int32') with casting rule 'same_kind'"
    );
    assert_eq!(
        add_into(&[2, 3], "f4", Casting::Safe),
        "UFuncTypeError: Cannot cast ufunc 'add' output from dtype('float64') to \
         dtype('float32') with casting rule 'safe'"
    );
    assert_eq!(
        add_into(&[2, 3], "f8", Casting::Equiv),
        "UFuncTypeError: Cannot cast ufunc 'add' input 1 from dtype('int64') to \
         dtype('float64') with casting rule 'equiv'"
    );
    // Outputs can add dimensions, but are not broadcast themselves.
    assert_eq!(
        add_into(&[2, 2, 3], "f8", same_kind),
        "<f8[2,2,3] 0.0 1.0 2.0 1.0 2.0 3.0 0.0 1.0 2.0 1.0 2.0 3.0"
    );
    assert_eq!(
        add_into(&[1, 3], "f8", same_kind),
        "ValueError: non-broadcastable output operand with shape (1,3) doesn't match \
         the broadcast shape (2,3)"
    );
    assert_eq!(
        add_into(&[3], "f8", same_kind),
        "ValueError: non-broadcastable output operand with shape (3,) doesn't match \
         the broadcast shape (2,3)"
    );
    assert_eq!(
        add_into(&[4, 3], "f8", same_kind),
        "ValueError: operands could not be broadcast together with shapes (3,) (2,1) \
         (4,3) "
    );

    let mut read_only = arange("f8", &[3]).raw().clone();
    read_only.flags = read_only.flags.without(ArrayFlags::WRITEABLE);
    let args = CallArgs {
        inputs: &[(&a).into(), (&a).into()],
        outputs: &[Some(&read_only)],
        ..CallArgs::new(&[])
    };
    assert_eq!(
        show(call_with("add", args)),
        "ValueError: output array is read-only"
    );
}

#[test]
fn outputs_can_overlap_with_inputs() {
    // Each case has a fresh array with the numbers from 0 to 9.
    let check = |dtype: &str, inputs: [(isize, isize); 2], out: (isize, isize)| {
        let memory = arange(dtype, &[10]);
        let part = |(offset, stride)| view(&memory, offset, &[5], &[stride]);
        let (a, b, out) = (part(inputs[0]), part(inputs[1]), part(out));
        // SAFETY: the memory is alive.
        unsafe { simple::call_into("add", &[(&a).into(), (&b).into()], &out).unwrap() };
        show(memory)
    };
    assert_eq!(
        check("i8", [(0, 1), (0, 1)], (0, 1)),
        "<i8[10] 0 2 4 6 8 5 6 7 8 9"
    );
    assert_eq!(
        check("i8", [(0, 1), (0, 1)], (1, 1)),
        "<i8[10] 0 0 2 4 6 8 6 7 8 9"
    );
    assert_eq!(
        check("i8", [(1, 1), (0, 1)], (0, 1)),
        "<i8[10] 1 3 5 7 9 5 6 7 8 9"
    );
    assert_eq!(
        check("i8", [(4, -1), (0, 1)], (0, 1)),
        "<i8[10] 4 4 4 4 4 5 6 7 8 9"
    );
    assert_eq!(
        check("f4", [(0, 2), (0, 1)], (5, 1)),
        "<f4[10] 0.0 1.0 2.0 3.0 4.0 0.0 3.0 6.0 9.0 12.0"
    );
    assert_eq!(
        check(">i2", [(0, 1), (1, 2)], (1, 1)),
        ">i2[10] 0 1 4 7 10 13 6 7 8 9"
    );
}

#[test]
fn masks_protect_the_output() {
    let a = arange("i4", &[2, 3]);
    let (ten, mask) = (int(10), array("?", &[3], &[1.0, 0.0, 1.0]));
    for dtype in ["i4", "f8", ">i2"] {
        let out = array(dtype, &[2, 3], &[9.0; 6]);
        let args = CallArgs {
            inputs: &[(&a).into(), (&ten).into()],
            outputs: &[Some(&out)],
            where_: Some(&mask),
            ..CallArgs::new(&[])
        };
        call_with("multiply", args).unwrap();
        assert_eq!(elements(&out).join(" ").replace(".0", ""), "0 9 20 30 9 50");
    }
    // The mask takes part in broadcasting.
    let row = arange("i4", &[3]);
    let mask = array("?", &[2, 1], &[0.0, 1.0]);
    let args = CallArgs {
        inputs: &[(&row).into()],
        where_: Some(&mask),
        ..CallArgs::new(&[])
    };
    let result = call_with("negative", args).unwrap().remove(0).unwrap();
    assert_eq!(*result.shape, [2, 3]);
    assert_eq!(elements(&result)[3..], ["0", "-1", "-2"]);
    // A small output is not enlarged for the mask.
    let out = array("i4", &[3], &[9.0; 3]);
    let args = CallArgs {
        outputs: &[Some(&out)],
        ..args
    };
    assert_eq!(
        show(call_with("negative", args)),
        "ValueError: non-broadcastable output operand with shape (3,) doesn't match \
         the broadcast shape (2,3)"
    );
}

#[test]
fn large_arrays_are_cast_in_buffers() {
    // More than two buffers of 8192 elements.
    let n = 20_000;
    let a = arange("u2", &[n]);
    let b = arange(">f4", &[n]);
    let odd = view(&b, n - 1, &[n], &[-1]);
    let sum = call("add", &[(&a).into(), (&odd).into()]).unwrap();
    assert_eq!(sum.dtype, dt("f4"));
    assert!(elements(&sum).iter().all(|item| item == "19999.0"));
    let out = array("i8", &[n], &vec![0.0; n as usize]);
    let args = CallArgs {
        inputs: &[(&a).into(), (&b).into()],
        outputs: &[Some(&out)],
        casting: Casting::Unsafe,
        ..CallArgs::new(&[])
    };
    call_with("add", args).unwrap();
    assert!(
        elements(&out)
            .iter()
            .enumerate()
            .all(|(i, item)| *item == (2 * i).to_string())
    );
}

#[test]
fn several_outputs() {
    let a = array("f8", &[2], &[-7.5, 8.0]);
    let outputs = call_with("divmod", CallArgs::new(&[(&a).into(), (&int(3)).into()]));
    assert_eq!(show(outputs), "<f8[2] -3.0 2.0 | <f8[2] 1.5 2.0");
    let whole = array("f4", &[2], &[0.0; 2]);
    let args = CallArgs {
        inputs: &[(&a).into()],
        outputs: &[None, Some(&whole)],
        ..CallArgs::new(&[])
    };
    let mut outputs = call_with("modf", args).unwrap();
    assert!(outputs[1].is_none());
    assert_eq!(show(outputs.remove(0)), "<f8[2] -0.5 0.0");
    assert_eq!(show(whole), "<f4[2] -7.0 8.0");
    // Both results go to the same place.
    let both = array("f8", &[2], &[0.0; 2]);
    let args = CallArgs {
        inputs: &[(&a).into()],
        outputs: &[Some(&both), Some(&both)],
        ..CallArgs::new(&[])
    };
    call_with("modf", args).unwrap();
    assert_eq!(show(both), "<f8[2] -0.5 0.0");
}

#[test]
fn dtypes_can_be_demanded() {
    use DTypeClass::Num;
    let a = arange("i4", &[2]);
    let b = array("f8", &[2], &[1.5, 2.5]);
    let add = |b: Input<'_>, signature: [Option<DTypeClass>; 3], casting: Casting| {
        let args = CallArgs {
            inputs: &[(&a).into(), b],
            signature: &signature,
            casting,
            ..CallArgs::new(&[])
        };
        show(call_with("add", args))
    };
    let long = Some(Num(TypeNum::Long));
    let same_kind = Casting::SameKind;
    assert_eq!(
        add(
            (&b).into(),
            [None, None, Some(Num(TypeNum::CDouble))],
            same_kind
        ),
        "<c16[2] 1.5+0.0j 3.5+0.0j"
    );
    assert_eq!(
        add((&b).into(), [None, None, long], same_kind),
        "UFuncTypeError: Cannot cast ufunc 'add' input 1 from dtype('float64') to \
         dtype('int64') with casting rule 'same_kind'"
    );
    assert_eq!(
        add((&b).into(), [None, None, long], Casting::Unsafe),
        "<i8[2] 1 3"
    );
    assert_eq!(
        add((&Literal::float(1.5)).into(), [None, long, None], same_kind),
        "<i8[2] 1 2"
    );
    assert_eq!(
        add(
            (&a).into(),
            [Some(Num(TypeNum::Float)), long, None],
            same_kind
        ),
        "TypeError: No loop matching the specified signature and casting was found for \
         ufunc add"
    );
    assert_eq!(
        add((&a).into(), [None, None, None], Casting::No),
        "<i4[2] 0 2"
    );
}

#[test]
fn unsuitable_operands() {
    let text = Allocated::zeros(&[2], dt("U1"), Order::C).unwrap();
    let date = array("M8[s]", &[2], &[0.0, 1.0]);
    let number = arange("i8", &[2]);
    assert_eq!(
        show(call("sin", &[(&text).into()])),
        "TypeError: ufunc 'sin' not supported for the input types, and the inputs \
         could not be safely coerced to any supported types according to the casting \
         rule ''safe''"
    );
    assert_eq!(
        show(call("add", &[(&date).into(), (&date).into()])),
        "UFuncTypeError: ufunc 'add' cannot use operands with types dtype('<M8[s]') \
         and dtype('<M8[s]')"
    );
    assert_eq!(
        show(call("add", &[(&text).into(), (&number).into()])),
        "UFuncTypeError: ufunc 'add' did not contain a loop with signature matching \
         types (dtype('<U1'), dtype('int64')) -> None"
    );
    assert_eq!(
        show(call(
            "bitwise_and",
            &[(&array("f8", &[], &[1.0])).into(), (&number).into()]
        )),
        "TypeError: ufunc 'bitwise_and' not supported for the input types, and the \
         inputs could not be safely coerced to any supported types according to the \
         casting rule ''safe''"
    );
    assert_eq!(
        show(call("less", &[(&date).into(), (&number).into()])),
        "UFuncTypeError: ufunc 'less' did not contain a loop with signature matching \
         types (<class 'numpy.dtypes.DateTime64DType'>, <class \
         'numpy.dtypes.Int64DType'>) -> None"
    );
}

#[test]
fn structs_with_one_field_have_a_truth_value() {
    let zeros = |fields: &[(&str, &str)], shape: &[isize]| {
        let fields = fields.iter().map(|&(name, dtype)| (name, dt(dtype)));
        let dtype = DType::structured(fields, false).unwrap();
        Allocated::zeros(shape, dtype, Order::C).unwrap()
    };
    let flags = array("?", &[2], &[0.0, 1.0]);
    let logical_or =
        |structs: Allocated| show(call("logical_or", &[(&structs).into(), (&flags).into()]));
    let one = &[("a", "i8")];
    assert_eq!(logical_or(zeros(one, &[2])), "|b1[2] false true");
    assert_eq!(logical_or(zeros(one, &[])), "|b1[2] false true");
    let two = &[("a", "i8"), ("b", "f4")];
    assert_eq!(
        logical_or(zeros(two, &[2])),
        "TypeError: Cannot cast array data from dtype([('a', '<i8'), ('b', '<f4')]) to \
         dtype('bool') according to the rule 'unsafe'"
    );
    assert_eq!(
        logical_or(zeros(two, &[])),
        "TypeError: Cannot cast scalar from dtype([('a', '<i8'), ('b', '<f4')]) to \
         dtype('bool') according to the rule 'unsafe'"
    );
    assert_eq!(
        logical_or(zeros(two, &[2, 1])),
        "TypeError: Iterator operand 0 dtype could not be cast from dtype([('a', \
         '<i8'), ('b', '<f4')]) to dtype('bool') according to the rule 'unsafe'"
    );
}

#[test]
fn dates_are_converted_to_a_common_unit() {
    let date = array("M8[D]", &[2], &[1.0, f64::NAN]);
    let step = array("m8[h]", &[2], &[5.0, 7.0]);
    let nat = array("m8[3s]", &[1], &[2.0]);
    assert_eq!(
        show(call("add", &[(&date).into(), (&step).into()])),
        "<M8[h][2] 29 NaT"
    );
    assert_eq!(
        show(call("subtract", &[(&date).into(), (&date).into()])),
        "<m8[D][2] 0 NaT"
    );
    assert_eq!(
        show(call("divide", &[(&step).into(), (&nat).into()])),
        "<f8[2] 3000.0 4200.0"
    );
    assert_eq!(
        show(call(
            "multiply",
            &[(&step).into(), (&Literal::float(0.5)).into()]
        )),
        "<m8[h][2] 2 3"
    );
    assert_eq!(
        show(call("less", &[(&date).into(), (&date).into()])),
        "|b1[2] false false"
    );
    assert_eq!(
        show(call("maximum", &[(&step).into(), (&nat).into()])),
        "<m8[3s][2] 6000 8400"
    );
    let month = array("m8[M]", &[1], &[2.0]);
    assert_eq!(
        show(call("add", &[(&step).into(), (&month).into()])),
        "TypeError: Cannot get a common metadata divisor for Numpy datetime metadata \
         [h] and [M] because they have incompatible nonlinear base time units."
    );
}

#[test]
fn floating_point_errors_name_the_ufunc() {
    let zeros = array("f8", &[2], &[0.0, 1.0]);
    let int_zeros = arange("i4", &[2]);
    let big = array("f8", &[2], &[1e300, -1.0]);
    let divide = || call("divide", &[(&big).into(), (&zeros).into()]);
    assert_eq!(
        warnings(divide),
        ["Runtime: divide by zero encountered in divide"]
    );
    let invalid = || call("divide", &[(&zeros).into(), (&zeros).into()]);
    assert_eq!(
        warnings(invalid),
        ["Runtime: invalid value encountered in divide"]
    );
    let integers = || call("floor_divide", &[(&int_zeros).into(), (&int_zeros).into()]);
    assert_eq!(
        warnings(integers),
        ["Runtime: divide by zero encountered in floor_divide"]
    );
    let overflow = || call("multiply", &[(&big).into(), (&big).into()]);
    assert_eq!(
        warnings(overflow),
        ["Runtime: overflow encountered in multiply"]
    );
    assert_eq!(
        warnings(|| call("sqrt", &[(&big).into()])),
        ["Runtime: invalid value encountered in sqrt"]
    );
    // The cast of the result comes before the check.
    let out = array("f4", &[2], &[0.0; 2]);
    // SAFETY: the arrays are alive.
    let cast = || unsafe { simple::call_into("positive", &[(&big).into()], &out) };
    assert_eq!(
        warnings(cast),
        ["Runtime: overflow encountered in positive"]
    );
    let complex = array("c16", &[1], &[1.0]);
    let out = array("f8", &[1], &[0.0]);
    let args = CallArgs {
        inputs: &[(&complex).into()],
        outputs: &[Some(&out)],
        casting: Casting::Unsafe,
        ..CallArgs::new(&[])
    };
    assert_eq!(
        warnings(|| call_with("negative", args)),
        ["Complex: Casting complex values to real discards the imaginary part"]
    );
}

#[test]
fn arguments_are_checked() {
    let a = arange("i8", &[2]);
    assert_eq!(
        show(call_with("add", CallArgs::new(&[(&a).into()]))),
        "TypeError: add() takes from 2 to 3 positional arguments but 1 was given"
    );
    assert_eq!(
        show(call_with("negative", CallArgs::new(&[]))),
        "TypeError: negative() takes from 1 to 2 positional arguments but 0 were given"
    );
    let args = CallArgs {
        inputs: &[(&a).into(), (&a).into()],
        outputs: &[Some(&a), None],
        ..CallArgs::new(&[])
    };
    assert_eq!(
        show(call_with("add", args)),
        "ValueError: The 'out' tuple must have exactly one entry per ufunc output"
    );
    let args = CallArgs {
        inputs: &[(&a).into(), (&a).into()],
        signature: &[None; 2],
        ..CallArgs::new(&[])
    };
    assert_eq!(
        show(call_with("add", args)),
        "ValueError: a type-tuple must be specified of length 3 for ufunc 'add'"
    );
    let args = CallArgs {
        inputs: &[(&a).into(), (&a).into()],
        keepdims: Some(true),
        ..CallArgs::new(&[])
    };
    assert_eq!(
        show(call_with("add", args)),
        "TypeError: add() got an unexpected keyword argument 'keepdims'"
    );
}

#[test]
fn single_numbers_take_a_short_cut() {
    let number = |ufunc: &Ufunc, num: TypeNum| {
        let (input, mut output) = (2.25f64, 0f64);
        let (from, to) = (&raw const input, &raw mut output);
        // SAFETY: the memory is good for a number of any of the types used here.
        let is_done = unsafe { call_number(ufunc, num, from.cast(), to.cast()).unwrap() };
        is_done.then_some(output)
    };
    let sqrt = Ufunc::new("sqrt", 1, 1).unwrap();
    assert_eq!(number(&sqrt, TypeNum::Double), None);
    // Only calls that have worked before are known.
    let (float, integer) = (array("f8", &[1], &[1.0]), array("i8", &[1], &[1.0]));
    call("sqrt", &[(&float).into()]).unwrap();
    assert_eq!(number(find("sqrt"), TypeNum::Double), Some(1.5));
    assert_eq!(number(find("add"), TypeNum::Double), None);
    // The number would have to be cast.
    call("sqrt", &[(&integer).into()]).unwrap();
    assert_eq!(number(find("sqrt"), TypeNum::Long), None);
}

/// The loops for times and those for integer powers leave their errors for the end.
#[test]
fn everything_else_is_computed_after_errors() {
    const POWER: &str = "ValueError: Integers to negative integer powers are not allowed.";
    // 16 of the 40 elements fit into a buffer.
    let buffered = |name: &str, a: &RawArray, b: &RawArray, out: &str| {
        let out = integers(out, &[40], &[-5; 40]);
        let inputs = [a.into(), b.into()];
        let args = CallArgs {
            outputs: &[Some(&out)],
            buffer_size: 16,
            ..CallArgs::new(&inputs)
        };
        (show(call_with(name, args)), elements(&out))
    };
    let numbers = |dtype: &str, large: &[(usize, i64)]| {
        let mut values: Vec<i64> = (0..40).collect();
        large.iter().for_each(|&(i, value)| values[i] = value);
        integers(dtype, &[40], &values)
    };
    let expected = |error: &str, f: &dyn Fn(i64) -> i64| {
        let values: Vec<String> = (0..40).map(|i| f(i).to_string()).collect();
        (error.to_string(), values)
    };
    let one = integers("m8[s]", &[], &[1]);
    let times = numbers(">m8[s]", &[(20, i64::MAX)]);
    assert_eq!(
        buffered("add", &times, &one, "m8[s]"),
        expected(OVERFLOW, &|i| if (20..32).contains(&i) {
            -5
        } else {
            i + 1
        })
    );
    // Results that have to be cast have a buffer. It keeps what was in it.
    let sum = |i| if (18..32).contains(&i) { i - 15 } else { i + 1 };
    let times = numbers(">m8[s]", &[(18, i64::MAX)]);
    assert_eq!(
        buffered("add", &times, &one, "m8[ns]"),
        expected(OVERFLOW, &|i| sum(i) * 1_000_000_000)
    );
    // In NumPy it can have any contents at first.
    let times = numbers(">m8[s]", &[(3, i64::MAX)]);
    assert_eq!(
        buffered("add", &times, &one, "m8[ms]"),
        expected(OVERFLOW, &|i| if (3..16).contains(&i) {
            0
        } else {
            (i + 1) * 1000
        })
    );
    // A cast that fails is the end.
    let times = numbers(">m8[s]", &[(18, i64::MAX), (36, 1 << 62)]);
    assert_eq!(
        buffered("add", &times, &one, "m8[ns]"),
        expected(
            "OverflowError: Overflow when converting between datetime64 units",
            &|i| if i < 36 { sum(i) * 1_000_000_000 } else { -5 }
        )
    );
    let mut exponents = [2; 40];
    exponents[17] = -1;
    assert_eq!(
        buffered(
            "power",
            &numbers(">i8", &[]),
            &integers("i8", &[40], &exponents),
            "i8"
        ),
        expected(POWER, &|i| if (17..32).contains(&i) { -5 } else { i * i })
    );

    // Every row is computed by itself.
    let times = integers("m8[s]", &[2, 3], &[i64::MAX, 1, 2, 3, 4, 5]);
    let [left, right] = [0, 1].map(|offset| view(&times, offset, &[2, 2], &[3, 1]));
    let sums = integers("m8[s]", &[2, 3], &[0; 6]);
    let out = view(&sums, 1, &[2, 2], &[3, 1]);
    let inputs = [(&left).into(), (&right).into()];
    let args = CallArgs {
        outputs: &[Some(&out)],
        ..CallArgs::new(&inputs)
    };
    assert_eq!(show(call_with("add", args)), OVERFLOW);
    assert_eq!(show(sums), "<m8[s][2,3] 0 0 0 0 7 9");

    // So is every part that a mask leaves.
    let powers = integers("i8", &[4], &[9; 4]);
    let bases = integers("i8", &[4], &[2, 3, 4, 5]);
    let exponents = integers("i8", &[4], &[-1, 1, 3, 2]);
    let mask = array("?", &[4], &[1.0, 0.0, 1.0, 1.0]);
    let inputs = [(&bases).into(), (&exponents).into()];
    let args = CallArgs {
        outputs: &[Some(&powers)],
        where_: Some(&mask),
        ..CallArgs::new(&inputs)
    };
    assert_eq!(show(call_with("power", args)), POWER);
    assert_eq!(show(powers), "<i8[4] 9 9 64 25");
}
