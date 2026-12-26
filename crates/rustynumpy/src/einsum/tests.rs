use super::*;
use crate::element::Element;
use crate::object::{ObjPtr, testing};
use crate::raw::strides_for;

fn array<T: Element + Copy>(shape: &[isize], elements: &[T]) -> Allocated {
    let array = Allocated::uninit(shape, DType::of::<T>(), Order::C).unwrap();
    assert_eq!(array.raw().size(), elements.len());
    // SAFETY: the array is contiguous and has this many elements.
    unsafe {
        let data = array.raw().data.cast::<T>();
        data.copy_from_nonoverlapping(elements.as_ptr(), elements.len());
    }
    array
}

/// `0.0, 1.0, …` in this shape.
fn numbers(shape: &[isize]) -> Allocated {
    let size: isize = shape.iter().product();
    array(shape, &(0..size).map(|i| i as f64).collect::<Vec<_>>())
}

/// The shape and the elements in C order.
fn values<T: Element + Copy>(array: &RawArray) -> (Vec<isize>, Vec<T>) {
    assert_eq!(array.dtype, DType::of::<T>());
    // SAFETY: the array is readable.
    let copy = unsafe { transfer::to_new(array, &array.dtype, Order::C) }.unwrap();
    let raw = copy.raw();
    // SAFETY: a contiguous array of this type.
    let elements = unsafe { std::slice::from_raw_parts(raw.data.cast::<T>(), raw.size()) };
    (raw.shape.to_vec(), elements.to_vec())
}

fn run(subscripts: &str, operands: &[&Allocated], options: Options<'_>) -> Result<Sum> {
    let operands: Vec<RawArray> = operands.iter().map(|array| array.raw().clone()).collect();
    // SAFETY: the arrays are alive.
    unsafe { einsum(subscripts.as_bytes(), &operands, options) }
}

/// The result as a new array.
fn sum<T: Element + Copy>(subscripts: &str, operands: &[&Allocated]) -> (Vec<isize>, Vec<T>) {
    match run(subscripts, operands, Options::default()).unwrap() {
        Sum::View(view) => values(&view),
        Sum::New(array) => values(array.raw()),
        Sum::Written => unreachable!("no output was given"),
    }
}

fn message(subscripts: &str, operands: &[&Allocated]) -> String {
    run(subscripts, operands, Options::default())
        .unwrap_err()
        .to_string()
}

#[test]
fn views_of_an_operand() {
    let a = numbers(&[3, 3]);
    let is_view = |subscripts: &str| {
        matches!(
            run(subscripts, &[&a], Options::default()).unwrap(),
            Sum::View(view) if view.data == a.raw().data && view.is_writeable()
        )
    };
    assert!(is_view("ii->i") && is_view("ji") && is_view("...") && is_view("a..."));
    assert!(!is_view("ii") && !is_view("ij->i"));
    assert_eq!(sum::<f64>("ii->i", &[&a]), (vec![3], vec![0.0, 4.0, 8.0]));
    let (shape, elements) = sum::<f64>("ba", &[&numbers(&[2, 3])]);
    assert_eq!(shape, [3, 2]);
    assert_eq!(elements, [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
}

#[test]
fn sums_of_products() {
    let (a, b, v) = (numbers(&[2, 3]), numbers(&[3, 2]), numbers(&[3]));
    assert_eq!(sum::<f64>("ii", &[&numbers(&[4, 4])]), (vec![], vec![30.0]));
    assert_eq!(sum::<f64>("ij->j", &[&a]), (vec![3], vec![3.0, 5.0, 7.0]));
    assert_eq!(sum::<f64>("ij->", &[&a]), (vec![], vec![15.0]));
    assert_eq!(sum::<f64>("i,i", &[&v, &v]), (vec![], vec![5.0]));
    assert_eq!(sum::<f64>("ij,j", &[&a, &v]), (vec![2], vec![5.0, 14.0]));
    let product = (vec![2, 2], vec![10.0, 13.0, 28.0, 40.0]);
    assert_eq!(sum::<f64>("ij,jk", &[&a, &b]), product);
    assert_eq!(sum::<f64>(" i j , j k -> i k ", &[&a, &b]), product);
    // Upper case letters come first.
    assert_eq!(
        sum::<f64>("a,B", &[&numbers(&[2]), &v]),
        (vec![3, 2], vec![0.0, 0.0, 0.0, 1.0, 0.0, 2.0])
    );
    assert_eq!(sum::<f64>("i,i,i", &[&v, &v, &v]), (vec![], vec![9.0]));
    assert_eq!(
        sum::<f64>("i,i,i,i->i", &[&v; 4]),
        (vec![3], vec![0.0, 1.0, 16.0])
    );
    assert_eq!(sum::<f64>("i,i,i,i", &[&v; 4]), (vec![], vec![17.0]));
}

#[test]
fn an_ellipsis_is_broadcast() {
    let (a, b) = (numbers(&[2, 1, 2, 2]), numbers(&[3, 2, 2]));
    let (shape, elements) = sum::<f64>("...ij,...jk->...ik", &[&a, &b]);
    assert_eq!(shape, [2, 3, 2, 2]);
    assert_eq!(elements[..4], [2.0, 3.0, 6.0, 11.0]);
    assert_eq!(elements[20..], [82.0, 91.0, 118.0, 131.0]);
    // Dimensions of the ellipsis are on the left if there is no output.
    let (shape, _) = sum::<f64>("a...", &[&b]);
    assert_eq!(shape, [2, 2, 3]);
}

/// One loop after the other, with as many elements as needed to get into each part of them.
#[test]
fn loops_agree_with_the_definition() {
    fn check<T: Element + Copy + PartialEq + std::fmt::Debug>(
        element: impl Fn(i64) -> T,
        product: impl Fn(&[T]) -> T,
        add: impl Fn(T, T) -> T,
    ) {
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 40] {
            let vector = |k: i64| -> Vec<T> {
                (0..n as i64)
                    .map(|i| element((i * 7 + k) % 5 - 1))
                    .collect()
            };
            let zero = element(0);
            let operands: Vec<Vec<T>> = (0..4).map(vector).collect();
            let rows: Vec<Allocated> = operands.iter().map(|v| array(&[n], v)).collect();
            // The same vectors as columns, so that they are not contiguous.
            let columns: Vec<Allocated> = operands
                .iter()
                .map(|v| {
                    let pairs: Vec<T> = v.iter().flat_map(|&x| [x, zero]).collect();
                    array(&[n, 2], &pairs)
                })
                .collect();
            let scalar = array(&[], &[element(3)]);
            for nop in 1..=4 {
                let products: Vec<T> = (0..n as usize)
                    .map(|i| product(&operands[..nop].iter().map(|v| v[i]).collect::<Vec<T>>()))
                    .collect();
                let total = products.iter().fold(zero, |sum, &x| add(sum, x));
                let letters = vec!["i"; nop].join(",");
                let rows: Vec<&Allocated> = rows[..nop].iter().collect();
                assert_eq!(
                    sum::<T>(&format!("{letters}->"), &rows),
                    (vec![], vec![total])
                );
                if nop > 1 {
                    let all = sum::<T>(&format!("{letters}->i"), &rows);
                    assert_eq!(all, (vec![n], products.clone()));
                }

                let letters = vec!["ij"; nop].join(",");
                let columns: Vec<&Allocated> = columns[..nop].iter().collect();
                let (shape, sums) = sum::<T>(&format!("{letters}->j"), &columns);
                assert_eq!((shape, sums[0]), (vec![2], total));
                if nop > 1 {
                    let (_, all) = sum::<T>(&format!("{letters}->ij"), &columns);
                    let first: Vec<T> = all.iter().step_by(2).copied().collect();
                    assert_eq!(first, products);
                }
            }
            let scaled: Vec<T> = operands[0]
                .iter()
                .map(|&x| product(&[element(3), x]))
                .collect();
            let total = scaled.iter().fold(zero, |sum, &x| add(sum, x));
            for (subscripts, operands) in [(",i", [&scalar, &rows[0]]), ("i,", [&rows[0], &scalar])]
            {
                assert_eq!(sum::<T>(subscripts, &operands), (vec![n], scaled.clone()));
                assert_eq!(
                    sum::<T>(&format!("{subscripts}->"), &operands),
                    (vec![], vec![total])
                );
            }
        }
    }
    use crate::math::{c64, c128, f16};
    check(
        |i| i as i8,
        |f| f.iter().fold(1, |p, &x| p.wrapping_mul(x)),
        i8::wrapping_add,
    );
    check(
        |i| i as u16,
        |f| f.iter().fold(1, |p, &x| p.wrapping_mul(x)),
        u16::wrapping_add,
    );
    check(|i| i as i32, |f| f.iter().product(), |a, b| a + b);
    check(|i| i as i64, |f| f.iter().product(), |a, b| a + b);
    check(
        |i| f16::from_f32(i as f32),
        |f| f16::from_f32(f.iter().map(|x| x.to_f32()).product()),
        |a, b| f16::from_f32(a.to_f32() + b.to_f32()),
    );
    check(|i| i as f32, |f| f.iter().product(), |a, b| a + b);
    check(|i| i as f64, |f| f.iter().product(), |a, b| a + b);
    let complex = |i: i64| c64::new(i as f32, 1.0 - i as f32);
    let one = c64::new(1.0, 0.0);
    check(
        |i| {
            if i == 0 {
                c64::new(0.0, 0.0)
            } else {
                complex(i)
            }
        },
        |f| f.iter().fold(one, |p, &x| p * x),
        |a, b| a + b,
    );
    check(
        |i| c128::new(i as f64, i as f64),
        |f| f.iter().fold(c128::new(1.0, 0.0), |p, &x| p * x),
        |a, b| a + b,
    );
    check(|i| i != 0, |f| f.iter().all(|&x| x), |a, b| a | b);
}

#[test]
fn sums_are_rounded_like_by_numpy() {
    // Reference values from NumPy 2.5.3 on x86-64.
    let numbers: Vec<f64> = (1..=100).map(|i| 1.0 / i as f64).collect();
    let a = array(&[100], &numbers);
    assert_eq!(sum::<f64>("i->", &[&a]).1, [5.187377517639618]);
    assert_eq!(sum::<f64>("i,i", &[&a, &a]).1, [1.6349839001848925]);
    assert_eq!(sum::<f64>("i,i,i", &[&a, &a, &a]).1, [1.2020074006596781]);
    let numbers: Vec<f32> = numbers.iter().map(|&x| x as f32).collect();
    let a = array(&[100], &numbers);
    assert_eq!(sum::<f32>("i->", &[&a]).1, [5.1873775]);
    assert_eq!(sum::<f32>("i,i", &[&a, &a]).1, [1.634984]);
}

#[test]
fn conversions_and_outputs() {
    let (a, b) = (numbers(&[2, 3]), array(&[3], &[1i32, 2, 3]));
    assert_eq!(sum::<f64>("ij,j", &[&a, &b]), (vec![2], vec![8.0, 26.0]));

    let out = array(&[2], &[0i64; 2]);
    let options = Options {
        out: Some(out.raw()),
        ..Default::default()
    };
    let error = run(
        "ij->i",
        &[&a],
        Options {
            dtype: Some(&DType::of::<i64>()),
            ..options
        },
    );
    assert_eq!(
        error.unwrap_err().to_string(),
        "Iterator operand 0 dtype could not be cast from dtype('float64') to dtype('int64') \
         according to the rule 'safe'"
    );
    let unsafe_casting = Options {
        casting: Casting::Unsafe,
        ..options
    };
    assert!(matches!(
        run("ij->i", &[&a], unsafe_casting),
        Ok(Sum::Written)
    ));
    assert_eq!(values::<i64>(out.raw()).1, [3, 12]);

    // The output overlaps an operand.
    let square = numbers(&[2, 2]);
    let options = Options {
        out: Some(square.raw()),
        ..Default::default()
    };
    run("ij,jk->ik", &[&square, &square], options).unwrap();
    assert_eq!(values::<f64>(square.raw()).1, [2.0, 3.0, 6.0, 11.0]);
    assert_eq!(
        run("ij->", &[&square], options).unwrap_err().to_string(),
        "out parameter does not have the correct number of dimensions, has 2 but should have 0"
    );
}

#[test]
fn memory_order_of_the_result() {
    let a = numbers(&[2, 3]);
    let strides = |order| {
        let options = Options {
            order,
            ..Default::default()
        };
        match run("ij,ij->ij", &[&a, &a], options).unwrap() {
            Sum::New(array) => array.raw().strides.to_vec(),
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(
        strides(Order::Keep),
        strides_for(&[2, 3], 8, Order::C).to_vec()
    );
    assert_eq!(
        strides(Order::F),
        strides_for(&[2, 3], 8, Order::F).to_vec()
    );
}

#[test]
fn objects_are_multiplied_and_added_by_the_host() {
    let _host = testing::install();
    let objects = |values: &[i64]| {
        let numbers = array(&[values.len() as isize], values);
        // SAFETY: the array is readable.
        unsafe {
            transfer::to_new(
                numbers.raw(),
                &DType::builtin(crate::TypeNum::Object),
                Order::C,
            )
        }
        .unwrap()
    };
    let (a, b) = (objects(&[1, 2, 3]), objects(&[4, 5, 6]));
    let Sum::New(total) = run("i,i", &[&a, &b], Options::default()).unwrap() else {
        panic!("a new array expected")
    };
    // SAFETY: the array has one element, which is an object.
    let total = unsafe { testing::value(total.raw().data.cast::<ObjPtr>().read()) };
    assert_eq!(total, testing::Value::Int(32));
}

#[test]
fn mistakes_in_the_subscripts() {
    let (v, a, b) = (numbers(&[2]), numbers(&[2, 2]), numbers(&[2, 3]));
    let more = "more operands provided to einstein sum function than specified in the subscripts \
                string";
    assert_eq!(message("i,i", &[&v]), more);
    assert_eq!(message("i", &[&v, &v]), more.replace("more", "fewer"));
    assert_eq!(
        message("ij", &[&v]),
        "einstein sum subscripts string contains too many subscripts for operand 0"
    );
    assert_eq!(
        message("i", &[&a]),
        "operand has more dimensions than subscripts given in einstein sum, but no '...' ellipsis \
         provided to broadcast the extra dimensions."
    );
    for (subscripts, place) in [
        ("i,.i", "in operand 1"),
        ("i,...i...", "in operand 1"),
        ("i,i..", "in operand 1"),
        ("i,i->..", "in the output"),
        ("i,i->......", "in the output"),
    ] {
        assert_eq!(
            message(subscripts, &[&v, &v]),
            format!(
                "einstein sum subscripts string contains a '.' that is not part of an ellipsis \
                 ('...') {place}"
            )
        );
    }
    assert_eq!(
        message("i%", &[&a]),
        "invalid subscript '%' in einstein sum subscripts string, subscripts must be letters"
    );
    assert_eq!(
        message("i\u{e9}", &[&a]),
        "character argument not in range(0x110000)"
    );
    assert_eq!(
        message("i-i", &[&v]),
        "einstein sum subscript string does not contain proper '->' output specified"
    );
    assert_eq!(
        message("ij->jij", &[&a]),
        "einstein sum subscripts string includes output subscript 'j' multiple times"
    );
    assert_eq!(
        message("ij->k", &[&a]),
        "einstein sum subscripts string included output subscript 'k' which never appeared in an \
         input"
    );
    assert_eq!(
        message("i...->i", &[&a]),
        "output has more dimensions than subscripts given in einstein sum, but no '...' ellipsis \
         provided to broadcast the extra dimensions."
    );
    assert_eq!(
        message("ii->i", &[&b]),
        "dimensions in single operand for collapsing index 'i' don't match (2 != 3)"
    );
    assert_eq!(
        message("ii->i", &[&numbers(&[0, 3])]),
        "dimensions in single operand for collapsing index 'i' don't match (0 != 3)"
    );
    assert_eq!(
        message("iii->i", &[&numbers(&[0, 1, 0])]),
        "dimensions in single operand for collapsing index 'i' don't match (1 != 0)"
    );
    assert_eq!(
        message("i,jj", &[&v, &b]),
        "dimensions in operand 1 for collapsing index 'j' don't match (2 != 3)"
    );
    assert_eq!(
        message("", &[]),
        "not enough operands provided to einstein sum function"
    );
    assert_eq!(
        message("", &[&v; 64]),
        "too many operands provided to einstein sum function"
    );
    let dates = Allocated::zeros(&[2], DType::parse("m8[s]").unwrap(), Order::C).unwrap();
    assert_eq!(message("i->", &[&dates]), "invalid data type for einsum");
}
