//! The short cut for operands that need no conversion does what the general way does.

use super::*;
use crate::flags::ArrayFlags;
use crate::raw::View;
use crate::ufunc::plain::{PlainCall, PlainInput, call_plain};

const DTYPES: [&str; 14] = [
    "?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8", "c8", "c16",
];

fn input(array: &RawArray) -> PlainInput<'_> {
    PlainInput {
        view: View::from(array),
        class: DTypeClass::Num(array.dtype.num()),
    }
}

/// The short cut for new results.
fn plain_result(ufunc: &Ufunc, inputs: &[PlainInput<'_>]) -> Result<Option<Allocated>> {
    // SAFETY: the tests keep their arrays alive.
    Ok(match unsafe { call_plain(ufunc, inputs, None)? } {
        PlainCall::Refused => None,
        PlainCall::New(array) => Some(array),
        PlainCall::Stored => unreachable!("there was no output"),
    })
}

/// Calls a ufunc in both ways, and compares the results and the warnings. Returns whether the
/// short cut was possible.
fn compare(ufunc: &Ufunc, inputs: &[Input<'_>], plain: &[PlainInput<'_>]) -> bool {
    let args = CallArgs::new(inputs);
    let (mut expected, mut found) = (None, None);
    let expected_warnings = warnings(|| {
        // SAFETY: the arrays are alive.
        let mut outputs = unsafe { prepare(ufunc, &args)?.run()? };
        expected = outputs.remove(0);
        Ok(())
    });
    let found_warnings = warnings(|| {
        found = plain_result(ufunc, plain)?;
        Ok(())
    });
    if found.is_none() && found_warnings.is_empty() {
        return false;
    }
    assert_eq!(show(expected), show(found), "{}", ufunc.name);
    assert_eq!(expected_warnings, found_warnings, "{}", ufunc.name);
    true
}

fn simple_ufuncs() -> impl Iterator<Item = &'static Ufunc> {
    let ufuncs = registry::all().map(|(_, ufunc)| &**ufunc);
    ufuncs.filter(|ufunc| ufunc.signature.is_none() && ufunc.nout == 1)
}

#[test]
fn arrays_of_one_shape() {
    let mut count = 0;
    for ufunc in simple_ufuncs() {
        for a in DTYPES {
            let a = arange(a, &[2, 3]);
            if ufunc.nin == 1 {
                count += compare(ufunc, &[(&a).into()], &[input(a.raw())]) as usize;
            }
            if ufunc.nin != 2 {
                continue;
            }
            for b in DTYPES {
                let b = array(b, &[2, 3], &[1.0, 0.0, 3.0, 1.0, 2.0, 0.0]);
                let plain = [input(a.raw()), input(b.raw())];
                count += compare(ufunc, &[(&a).into(), (&b).into()], &plain) as usize;
            }
        }
    }
    assert!(count > 700, "only {count} calls");
}

#[test]
fn lines_and_numbers() {
    let (long, line) = (arange("f8", &[9]), array("f8", &[3], &[2.0, 0.0, -1.0]));
    let lines = [
        view(&long, 0, &[3], &[1]),
        view(&long, 1, &[3], &[3]),
        view(&long, 8, &[3], &[-2]),
        view(&long, 4, &[3], &[0]),
    ];
    let number = array("f8", &[], &[2.5]);
    let literal = Literal::float(2.5);
    for ufunc in simple_ufuncs().filter(|ufunc| ufunc.nin == 2) {
        for a in &lines {
            compare(
                ufunc,
                &[a.into(), (&line).into()],
                &[input(a), input(line.raw())],
            );
            let number = PlainInput {
                class: DTypeClass::PyFloat,
                ..input(number.raw())
            };
            compare(ufunc, &[a.into(), (&literal).into()], &[input(a), number]);
        }
    }
}

#[test]
fn everything_else_is_left_to_the_general_way() {
    let add =
        |a: &RawArray, b: &RawArray| plain_result(find("add"), &[input(a), input(b)]).unwrap();
    let (a, row) = (arange("f8", &[2, 3]), arange("f8", &[3]));
    call("add", &[(&a).into(), (&a).into()]).unwrap();
    assert!(add(&a, &a).is_some());
    // Broadcasting, another order, gaps, other dtypes, no axes at all and misaligned elements.
    assert!(add(&a, &row).is_none());
    assert!(add(&a.reversed(), &a.reversed()).is_none());
    let gaps = view(&arange("f8", &[12]), 0, &[2, 3], &[6, 2]);
    assert!(add(&gaps, &gaps).is_none());
    let (single, swapped) = (arange("f4", &[2, 3]), arange(">f8", &[2, 3]));
    assert!(add(&a, &single).is_none());
    assert!(add(&swapped, &swapped).is_none());
    let number = array("f8", &[], &[1.0]);
    assert!(add(&number, &number).is_none());
    let mut misaligned = a.raw().clone();
    misaligned.flags.set(ArrayFlags::ALIGNED, false);
    assert!(add(&misaligned, &a).is_none());
    assert_eq!(show(add(&row, &number)), "<f8[3] 1.0 2.0 3.0");
    let nothing = arange("f8", &[0]);
    assert_eq!(show(add(&nothing, &nothing)), "<f8[0]");
}

#[test]
fn outputs() {
    let (m, other) = (arange("f8", &[12]), arange("f8", &[4]));
    call("add", &[(&m).into(), (&m).into()]).unwrap();
    // `a[..] + b[..]` in memory of its own, or in that of the inputs.
    let add = |a: &RawArray, b: &RawArray, out: &RawArray| {
        // SAFETY: the arrays are alive, and only this thread uses them.
        unsafe { call_plain(find("add"), &[input(a), input(b)], Some(out.into())) }.unwrap()
    };
    let is_stored = |call| matches!(call, PlainCall::Stored);

    let part = |offset, step| view(&m, offset, &[4], &[step]);
    assert!(is_stored(add(&part(0, 1), &other, &part(4, 1))));
    assert!(is_stored(add(&part(0, 1), &other, &part(0, 1))));
    assert_eq!(
        m.show(),
        "<f8[12] 0.0 2.0 4.0 6.0 0.0 2.0 4.0 6.0 8.0 9.0 10.0 11.0"
    );
    assert!(is_stored(add(&part(11, -2), &part(11, -2), &part(11, -2))));
    assert_eq!(
        m.show(),
        "<f8[12] 0.0 2.0 4.0 6.0 0.0 4.0 4.0 12.0 8.0 18.0 10.0 22.0"
    );
    // The memory is shared in another way, or some elements of the output are the same.
    let before = m.show();
    for (a, out) in [
        (part(0, 1), part(1, 1)),
        (part(3, 1), part(0, 1)),
        (part(0, 2), part(0, 1)),
        (part(3, -1), part(0, 1)),
        (part(0, 0), part(0, 0)),
        (part(8, 1), part(0, 0)),
    ] {
        assert!(matches!(add(&a, &other, &out), PlainCall::Refused));
    }
    // Other shapes and dtypes.
    let single = arange("f4", &[4]);
    assert!(!is_stored(add(&other, &other, &single)));
    assert!(!is_stored(add(&other, &other, &arange("f8", &[1, 4]))));
    let number = array("f8", &[], &[1.0]);
    assert!(!is_stored(add(&number, &number, &number)));
    assert_eq!(m.show(), before);

    // Results that are smaller than the elements they are made of, in the same place.
    call("isnan", &[(&other).into()]).unwrap();
    let mut truth = m.raw().clone();
    truth.dtype = dt("?");
    truth.update_flags();
    // SAFETY: as above.
    let done = unsafe { call_plain(find("isnan"), &[input(&m)], Some((&truth).into())) };
    assert!(is_stored(done.unwrap()));
    assert_eq!(elements(&truth), ["false"; 12]);
}

#[test]
fn in_place_complex_products_of_one_element() {
    use crate::math::c128;

    for name in ["square", "multiply"] {
        let ufunc = find(name);
        for shape in [&[1][..], &[1, 1]] {
            let mut z = c128::new(1e200, 1e200);
            let a = RawArray::contiguous((&raw mut z).cast(), shape, dt("c16"), true);
            let inputs = [(&a).into(), (&a).into()];
            let inputs = &inputs[..ufunc.nin];
            // Resolve the method before trying the cached path.
            warnings(|| call(name, inputs));
            let plain = [input(&a), input(&a)];
            // SAFETY: z is alive and only this thread uses it.
            let result = unsafe { call_plain(ufunc, &plain[..ufunc.nin], Some((&a).into())) };
            assert!(matches!(result.unwrap(), PlainCall::Refused));
            // SAFETY: as above. The iterator must report both exceptions.
            let seen = warnings(|| unsafe { simple::call_into(name, inputs, &a) });
            assert_eq!(
                seen,
                [
                    format!("Runtime: overflow encountered in {name}"),
                    format!("Runtime: invalid value encountered in {name}"),
                ]
            );
            assert!(z.re.is_nan());
            assert_eq!(z.im, f64::INFINITY);
        }
    }
}

#[test]
fn backwards_complex_output_uses_the_same_direction_as_the_iterator() {
    use crate::math::c64;

    let mut values = [c64::new(1.1, 1.1), c64::new(3.3, -2.2), c64::new(-0.1, 0.1)];
    let a = RawArray::contiguous(values.as_mut_ptr().cast(), &[3], dt("c8"), true);
    let reversed = view(&a, 2, &[3], &[-1]);
    let expected = call("square", &[(&a).into()]).unwrap();
    // SAFETY: values is alive and these views alias exactly.
    let result = unsafe {
        call_plain(
            find("square"),
            &[input(&reversed)],
            Some((&reversed).into()),
        )
    };
    assert!(matches!(result.unwrap(), PlainCall::Stored));
    assert_eq!(elements(&a), elements(&expected));
}
