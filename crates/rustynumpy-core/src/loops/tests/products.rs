//! `matmul` and its relatives, and the inner products for other modules.

use super::{Array, Digest, Random, at_every_level, call, cases};
use crate::dtype::TypeNum;
use crate::loops::{DotFn, dot, dotc};
use crate::math::fpstatus::FpFlags;

/// A stack of two matrices in an array.
struct Stack {
    array: Array,
    /// The index of the first item.
    start: isize,
    /// The bytes from one matrix, row and column to the next.
    stack: isize,
    row: isize,
    column: isize,
}

impl Stack {
    /// Random numbers in one of four layouts, like `matrices` in `generate.py`.
    fn new(random: &mut Random, code: u8, rows: isize, columns: isize, layout: usize) -> Stack {
        let [row, column, start] = [
            [columns, 1, 0],
            [1, rows, 0],
            [2 * columns + 1, 2, 0],
            [-columns, -1, rows * columns - 1],
        ][layout];
        let stack = (2 * columns + 1) * rows + 1;
        let len = 2 * stack as usize;
        let array = if let b'f' | b'd' | b'F' | b'D' = code {
            let items: Vec<_> = (0..len).map(|_| random.small(code)).collect();
            Array::new(code, &items)
        } else {
            random.array(code, len, true)
        };
        let size = array.size;
        Stack {
            array,
            start,
            stack: stack * size,
            row: row * size,
            column: column * size,
        }
    }

    fn data(&mut self) -> *mut u8 {
        self.array.at(self.start)
    }
}

/// Calls a loop with one result of `len` items for each of the two matrices.
///
/// # Safety
/// As for the loop.
unsafe fn add_results(
    digest: &mut Digest,
    ufunc: &str,
    code: u8,
    operands: [(*mut u8, isize); 2],
    core_dims: &[isize],
    core_steps: &[isize],
    len: isize,
) {
    let types = format!("{0}{0}->{0}", code as char);
    let mut result = Array::zeros(code, 2 * len as usize + 1);
    let args = [operands[0].0, operands[1].0, result.at(0)];
    let dims = [&[2], core_dims].concat();
    let steps = [
        &[operands[0].1, operands[1].1, len * result.size],
        core_steps,
    ]
    .concat();
    // SAFETY: forwarded from the caller, and the result has as many items as needed.
    let flags = unsafe { call(ufunc, &types, &args, &dims, &steps) };
    digest.add_items(&mut result, 0..2 * len);
    digest.add_flags(flags);
}

#[test]
fn same_results_as_numpy() {
    at_every_level(compare);
}

fn compare() {
    let expected: Vec<_> = cases(include_str!("products.txt")).collect();
    let mut wrong = Vec::new();
    for expected in expected.chunks(6) {
        let code = expected[0][1].as_bytes()[0];
        let num = TypeNum::from_char(code).unwrap();
        let mut random = Random::new(&format!("products {}", code as char));
        // The signs of zeros depend on how BLAS arranges the operations.
        let inexact = matches!(code, b'f' | b'd' | b'F' | b'D');
        let mut digests = [(); 6].map(|()| Digest::new(inexact));
        for (m, n, p) in [
            (1, 1, 1),
            (3, 4, 5),
            (7, 3, 1),
            (1, 6, 4),
            (2, 0, 3),
            (9, 17, 12),
        ] {
            for layout in 0..4 {
                let mut stack =
                    |rows, columns, layout| Stack::new(&mut random, code, rows, columns, layout);
                let (mut a, mut b) = (stack(m, n, layout), stack(n, p, layout ^ 1));
                let (mut x, mut y) = (stack(n, 1, layout), stack(m, 1, layout));
                let size = a.array.size;
                let [matmul, matvec, vecmat, vecdot, plain, conjugate] = &mut digests;
                let (to_a, to_b) = ((a.data(), a.stack), (b.data(), b.stack));
                let (to_x, to_y) = ((x.data(), x.stack), (y.data(), y.stack));
                // SAFETY: the sizes and strides are those of the stacks.
                unsafe {
                    let steps = [a.row, a.column, b.row, b.column, p * size, size];
                    add_results(
                        matmul,
                        "matmul",
                        code,
                        [to_a, to_b],
                        &[m, n, p],
                        &steps,
                        m * p,
                    );
                    let steps = [a.row, a.column, x.row, size];
                    add_results(matvec, "matvec", code, [to_a, to_x], &[m, n], &steps, m);
                    let steps = [y.row, a.row, a.column, size];
                    add_results(vecmat, "vecmat", code, [to_y, to_a], &[m, n], &steps, n);
                    let steps = [x.row, a.column];
                    add_results(vecdot, "vecdot", code, [to_x, to_a], &[n], &steps, 1);
                    for (digest, dot) in [(plain, dot(num)), (conjugate, dotc(num))] {
                        let dot: DotFn = dot.unwrap();
                        let mut result = Array::zeros(code, 1);
                        dot(to_x.0, x.row, to_a.0, a.column, result.at(0), n as usize).unwrap();
                        digest.add_items(&mut result, 0..1);
                        digest.add_flags(FpFlags::NONE);
                    }
                }
            }
        }
        for (expected, digest) in expected.iter().zip(digests) {
            if digest.finish() != expected[2] {
                wrong.push(expected[..2].join(" "));
            }
        }
    }
    assert_eq!(wrong, [""; 0]);
}

/// BLAS would add up all products there.
#[test]
fn the_last_of_the_products_in_one_place_stays() {
    let mut matrix = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0_f64];
    let mut vector = [1.0, 1.0_f64];
    let mut result = 0.0_f64;
    let args = [
        matrix.as_mut_ptr().cast(),
        vector.as_mut_ptr().cast(),
        (&raw mut result).cast(),
    ];
    // SAFETY: a 3 x 2 matrix, a vector of 2 numbers, and room for one number.
    unsafe {
        let steps = [0, 0, 0, 16, 8, 8, 0];
        call("matvec", "dd->d", &args, &[1, 3, 2], &steps);
        assert_eq!(result, 11.0);
        let steps = [0, 0, 0, 8, 8, 16, 0];
        call(
            "vecmat",
            "dd->d",
            &[args[1], args[0], args[2]],
            &[1, 2, 3],
            &steps,
        );
        assert_eq!(result, 11.0);
    }
}

#[test]
fn types_with_inner_products() {
    use TypeNum::*;
    for num in [Bool, Half, LongDouble, CLongDouble, Object, Timedelta] {
        assert!(dot(num).is_some() && dotc(num).is_some(), "{num:?}");
    }
    for num in [String, Unicode, Void, Datetime, VString] {
        assert!(dot(num).is_none() && dotc(num).is_none(), "{num:?}");
    }
}
