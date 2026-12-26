//! Sums of products of two operands with `matmul` or `multiply` (`bmm_einsum` of
//! `_core/einsumfunc.py`).

use super::path::term_error;
use super::{EinsumOpts, c_einsum};
use crate::args::{Axis, Dims, Order};
use crate::array::NdArray;
use crate::bail;
use crate::error::Result;
use crate::ufunc::{UFunc, UFuncOpts};
use crate::ufuncs;

/// How to calculate the result with one ufunc.
#[derive(Default)]
struct Recipe {
    /// Diagonals, sums over axes that only one operand has, and the order of the axes.
    prepare: [Option<String>; 2],
    /// New shapes of the operands and of the product.
    shapes: [Option<Dims>; 2],
    product_shape: Option<Dims>,
    product_axes: Option<Vec<isize>>,
    /// `multiply` instead of `matmul`.
    multiplies: bool,
}

/// `term->wanted`, unless they are equal.
fn preparation(term: &str, wanted: &[u8]) -> Option<String> {
    let wanted: String = wanted.iter().map(|c| *c as char).collect();
    (term != wanted).then(|| format!("{term}->{wanted}"))
}

/// Nothing is summed over both operands: they only need axes of length 1 in the right places
/// (`_parse_eq_to_pure_multiplication`).
fn multiplication(terms: [&str; 2], shapes: [&[usize]; 2], output: &str) -> Recipe {
    let mut recipe = Recipe { multiplies: true, ..Recipe::default() };
    for (i, (term, shape)) in terms.into_iter().zip(shapes).enumerate() {
        let mut wanted = vec![];
        let new_shape = output.bytes().map(|c| match term.bytes().position(|d| d == c) {
            Some(axis) => {
                wanted.push(c);
                shape[axis]
            }
            None => 1,
        });
        recipe.shapes[i] = Some(new_shape.collect());
        recipe.prepare[i] = preparation(term, &wanted);
    }
    recipe
}

/// `_parse_eq_to_batch_matmul`
fn recipe(equation: &str, a: &[usize], b: &[usize]) -> Result<Recipe> {
    let (inputs, output) = equation.split_once("->").expect("the output is given");
    let (a_term, b_term) = inputs.split_once(',').expect("there are two operands");
    for (term, shape) in [(a_term, a), (b_term, b)] {
        if term.len() != shape.len() {
            return Err(term_error(term, shape));
        }
    }
    let mut sizes = [None; 128];
    let mut check = |c: u8, n: usize| {
        let known = *sizes[c as usize].get_or_insert(n);
        if known != n {
            bail!(Value, "Index {} has mismatched sizes {known} and {n}.", c as char);
        }
        Ok(())
    };
    // Letters of axes that are longer than 1, each once. The others only matter in the output.
    let mut single = [false; 128];
    let (mut left, mut right) = (vec![], vec![]);
    for (c, &n) in a_term.bytes().zip(a) {
        if n == 1 {
            single[c as usize] = true;
            continue;
        }
        check(c, n)?;
        if !left.contains(&c) {
            left.push(c);
        }
    }
    for (c, &n) in b_term.bytes().zip(b) {
        if n == 1 {
            single[c as usize] |= !left.contains(&c);
            continue;
        }
        single[c as usize] = false;
        check(c, n)?;
        if !right.contains(&c) {
            right.push(c);
        }
    }

    let kept = |c: &u8| output.as_bytes().contains(c);
    let select = |letters: &[u8], other: &[u8], shared: bool, keep: bool| -> Vec<u8> {
        let wanted = |c: &&u8| other.contains(c) == shared && kept(c) == keep;
        letters.iter().filter(wanted).copied().collect()
    };
    let batch = select(&left, &right, true, true);
    let summed = select(&left, &right, true, false);
    let a_kept = select(&left, &right, false, true);
    let b_kept = select(&right, &left, false, true);
    if summed.is_empty() {
        return Ok(multiplication([a_term, b_term], [a, b], output));
    }
    let single: Vec<u8> = output.bytes().filter(|c| single[*c as usize]).collect();

    let size = |c: &u8| sizes[*c as usize].expect("the axis is longer than 1");
    // Neither operand gets a batch axis if there is nothing to put into it.
    let first = batch.is_empty() as usize;
    let fused = |groups: [&[u8]; 3]| {
        let groups = &groups[first..];
        let fuses = groups.iter().any(|g| g.len() != 1);
        fuses.then(|| groups.iter().map(|g| g.iter().map(size).product()).collect())
    };
    let produced = [&single[..], &batch, &a_kept, &b_kept].concat();
    let groups = [&batch, &a_kept, &b_kept];
    let splits = !single.is_empty() || groups[first..].iter().any(|g| g.len() != 1);
    let product_shape = splits.then(|| {
        let ones = single.iter().map(|_| 1);
        ones.chain(groups.iter().flat_map(|g| g.iter().map(size))).collect()
    });
    // Steps that do not fit together, from a path with negative numbers, can lack a letter.
    let position = |c: u8| match produced.iter().position(|d| *d == c) {
        Some(at) => Ok(at as isize),
        None => bail!(Value, "substring not found"),
    };
    let product_axes = match produced == output.as_bytes() {
        true => None,
        false => Some(output.bytes().map(position).collect::<Result<_>>()?),
    };
    Ok(Recipe {
        prepare: [
            preparation(a_term, &[&batch[..], &a_kept, &summed].concat()),
            preparation(b_term, &[&batch[..], &summed, &b_kept].concat()),
        ],
        shapes: [fused([&batch, &a_kept, &summed]), fused([&batch, &summed, &b_kept])],
        product_shape,
        product_axes,
        multiplies: false,
    })
}

/// Call `matmul` or `multiply` with the options of `einsum`.
fn call(
    ufunc: &UFunc,
    a: NdArray,
    b: NdArray,
    out: Option<&NdArray>,
    order: Order,
    opts: &EinsumOpts,
) -> Result<NdArray> {
    let mut ufunc_opts = UFuncOpts { order, ..UFuncOpts::default() };
    ufunc_opts.out.extend(out.map(|out| Some(out.clone())));
    if let Some(casting) = opts.casting {
        ufunc_opts.casting = casting;
    }
    if let Some(dtype) = &opts.dtype {
        ufunc_opts.signature = ufunc.signature_from_dtype(dtype.clone())?;
    }
    let mut results = ufunc.call_with(&[a.into(), b.into()], &ufunc_opts)?;
    Ok(results.pop().expect("there is one output"))
}

/// The sum of the products of two operands. `out` is the array for the result if this is the last
/// step.
pub(super) fn contract(
    equation: &str,
    mut a: NdArray,
    mut b: NdArray,
    out: Option<&NdArray>,
    opts: &EinsumOpts,
) -> Result<NdArray> {
    let recipe = recipe(equation, a.shape(), b.shape())?;
    let order = match opts.order {
        Order::A if a.is_f_contiguous() && b.is_f_contiguous() => Order::F,
        Order::A => Order::C,
        order => order,
    };
    for (i, operand) in [&mut a, &mut b].into_iter().enumerate() {
        if let Some(equation) = &recipe.prepare[i] {
            *operand = c_einsum(&equation[..], [&*operand])?;
        }
        if let Some(shape) = &recipe.shapes[i] {
            *operand = operand.reshape(shape)?;
        }
    }
    if recipe.multiplies {
        return call(&ufuncs::MULTIPLY, a, b, out, order, opts);
    }

    let direct = recipe.product_shape.is_none() && recipe.product_axes.is_none();
    let target = out.filter(|_| direct);
    let mut product = call(&ufuncs::MATMUL, a, b, target, Order::K, opts)?;
    if let Some(shape) = recipe.product_shape {
        product = product.reshape(&shape)?;
    }
    if let Some(axes) = recipe.product_axes {
        product = product.transpose(Axis::Many(axes.into()))?;
    }
    match out {
        Some(out) if !direct => {
            out.assign(&product)?;
            Ok(out.clone())
        }
        _ => match order {
            Order::C if !product.is_c_contiguous() => product.copy_order(Order::C),
            Order::F if !product.is_f_contiguous() => product.copy_order(Order::F),
            _ => Ok(product),
        },
    }
}
