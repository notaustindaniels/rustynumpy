//! Single steps of an optimized `einsum`. For two operands, they are products of matrices
//! (`bmm_einsum`).

use super::{Einsum, all_at_once};
use crate::args::{Call, Casting, Order};
use crate::ufunc::{MATMUL, MULTIPLY, UFunc};
use crate::{ArrayView, calls};
use rustynumpy_core::{self as engine, Result};

pub(super) fn contract<'a>(
    subscripts: &str,
    operands: &[ArrayView<'a>],
    options: &Einsum,
) -> Result<ArrayView<'a>> {
    match operands {
        [a, b] => contract_pair(subscripts, a, b, options),
        _ => all_at_once(subscripts, operands, options),
    }
}

fn contract_pair<'a>(
    subscripts: &str,
    a: &ArrayView<'a>,
    b: &ArrayView<'a>,
    options: &Einsum,
) -> Result<ArrayView<'a>> {
    let (terms, out) = subscripts.split_once("->").expect("there is an output");
    let (a_term, b_term) = terms.split_once(',').expect("there are two operands");
    let a = Term::new(a_term, a);
    let b = Term::new(b_term, b);
    let order = match options.order {
        Order::A if a.array.is_f_contiguous() && b.array.is_f_contiguous() => Order::F,
        Order::A => Order::C,
        order => order,
    };
    let parts = Parts::new(&a, &b, out);
    if parts.summed.is_empty() {
        let shaped = |term: &Term<'a>| -> Result<ArrayView<'a>> {
            let axes: String = out.chars().filter(|&c| term.has(c)).collect();
            let shape: Vec<_> = out.chars().map(|c| term.len(c).unwrap_or(1)).collect();
            Ok(term.arranged(&axes)?.reshape(shape)?)
        };
        return call(&MULTIPLY, shaped(&a)?, shaped(&b)?, options, order);
    }

    // `a` becomes a matrix with the axes that only `a` has as rows, and those of the sum as columns,
    // and `b` one the other way round. Axes that both have, and the result, are a stack of matrices.
    let Parts {
        stacked,
        rows,
        summed,
        columns,
        single,
    } = parts;
    let size = |letters: &str| -> usize {
        let lens = letters.chars().map(|c| a.larger(&b, c));
        lens.product()
    };
    let matrices = |term: &Term<'a>, first: &str, second: &str| -> Result<ArrayView<'a>> {
        let array = term.arranged(&[&stacked, first, second].concat())?;
        let mut shape = vec![size(first), size(second)];
        if !stacked.is_empty() {
            shape.insert(0, size(&stacked));
        }
        Ok(array.reshape(shape)?)
    };
    let a_matrices = matrices(&a, &rows, &summed)?;
    let b_matrices = matrices(&b, &summed, &columns)?;
    let product = call(&MATMUL, a_matrices, b_matrices, options, Order::K)?;

    let axes = [single, stacked, rows, columns].concat();
    let shape: Vec<_> = axes.chars().map(|c| a.larger(&b, c)).collect();
    let find = |c| axes.find(c).expect("all axes of the result are there");
    let places: Vec<usize> = out.chars().map(find).collect();
    let result = product.reshape(shape)?.transpose(places)?;
    match order {
        Order::C if !result.is_c_contiguous() => {
            Ok(calls::copy(&result, None, engine::Order::C)?.into())
        }
        Order::F if !result.is_f_contiguous() => {
            Ok(calls::copy(&result, None, engine::Order::F)?.into())
        }
        _ => Ok(result),
    }
}

fn call<'a>(
    ufunc: &UFunc<2, 1>,
    a: ArrayView<'a>,
    b: ArrayView<'a>,
    options: &Einsum,
    order: Order,
) -> Result<ArrayView<'a>> {
    let call = Call {
        dtype: options.dtype.clone(),
        casting: options.casting.unwrap_or(Casting::SameKind),
        order,
        ..Call::default()
    };
    Ok(ufunc.call((a, b), call)?.into())
}

/// An operand with the letters of its axes.
struct Term<'a> {
    letters: String,
    array: ArrayView<'a>,
}

impl<'a> Term<'a> {
    fn new(letters: &str, array: &ArrayView<'a>) -> Term<'a> {
        Term {
            letters: letters.to_owned(),
            array: array.clone(),
        }
    }

    fn has(&self, letter: char) -> bool {
        self.letters.contains(letter)
    }

    /// If the letter is there twice, one of the lengths may be 1.
    fn len(&self, letter: char) -> Option<usize> {
        let axes = self.letters.match_indices(letter);
        axes.map(|(axis, _)| self.array.shape()[axis])
            .reduce(|a, b| if a == 1 { b } else { a })
    }

    /// Whether there is such an axis, which is not only there to be broadcast.
    fn is_long(&self, letter: char) -> bool {
        self.len(letter).is_some_and(|len| len != 1)
    }

    fn larger(&self, other: &Term<'_>, letter: char) -> usize {
        match self.len(letter) {
            None | Some(1) => other.len(letter).unwrap_or(1),
            Some(len) => len,
        }
    }

    /// Only these axes, in this order. The others are summed over.
    fn arranged(&self, axes: &str) -> Result<ArrayView<'a>> {
        if axes == self.letters {
            return Ok(self.array.clone());
        }
        let subscripts = format!("{}->{axes}", self.letters);
        let operand = std::slice::from_ref(&self.array);
        calls::einsum(
            &subscripts,
            operand,
            None,
            engine::Order::Keep,
            engine::Casting::Safe,
        )
    }
}

/// The axes of a product, by where they appear. Those with length 1 do not matter, except for the
/// shape of the result.
struct Parts {
    /// In both operands and the result.
    stacked: String,
    /// In both operands, but not in the result.
    summed: String,
    /// In the first operand and the result.
    rows: String,
    /// In the second operand and the result.
    columns: String,
    /// In the result, but with length 1.
    single: String,
}

impl Parts {
    fn new(a: &Term<'_>, b: &Term<'_>, out: &str) -> Parts {
        // Each letter only once.
        let long = |term: &Term<'_>| -> String {
            let letters = term.letters.char_indices();
            let letters =
                letters.filter(|&(i, c)| term.letters.find(c) == Some(i) && term.is_long(c));
            letters.map(|(_, c)| c).collect()
        };
        let in_out = |c: &char| out.contains(*c);
        let (shared, only_a): (String, String) = long(a).chars().partition(|&c| b.is_long(c));
        let (stacked, summed) = shared.chars().partition(in_out);
        let only_b = long(b);
        let only_b = only_b.chars().filter(|&c| !a.is_long(c));
        Parts {
            stacked,
            summed,
            rows: only_a.chars().filter(in_out).collect(),
            columns: only_b.filter(in_out).collect(),
            single: out
                .chars()
                .filter(|&c| !a.is_long(c) && !b.is_long(c))
                .collect(),
        }
    }
}
