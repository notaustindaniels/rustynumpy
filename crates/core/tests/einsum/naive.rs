//! All kinds of loops on few elements, against a sum that is written down as it is defined. This is
//! for Miri: `cargo +nightly miri test -p rustynumpy-core --test einsum naive`.

use rustynumpy_core::index::{Index, Slice};
use rustynumpy_core::linear::einsum::{EinsumOpts, einsum_with};
use rustynumpy_core::{DType, NdArray};

const TEXTS: &[&str] = &[
    "i->",
    "i->i",
    "ij->i",
    "ij->j",
    "ij->ji",
    "ii->",
    "iij->j",
    "i,i->",
    "i,i->i",
    "i,->i",
    ",i->",
    "i,j->ji",
    "ij,jk->ik",
    "ij,kj->ki",
    "ij,ij->",
    "i,ij,j->",
    "ij,j,j->ij",
    "i,j,k->kji",
    "ij,jk,kl->il",
    "i,i,i->i",
    "i,i,i,i->",
    "a,ab,b,ab->b",
];

fn length(label: u8) -> usize {
    [3, 5, 2, 9][label as usize % 4]
}

/// The elements of operand number `k`: small numbers.
fn element(k: usize, i: usize) -> i64 {
    ((i * 7 + k * 5) % 4) as i64
}

fn position(term: &[u8], labels: &[u8], index: &[usize]) -> usize {
    term.iter().fold(0, |at, c| {
        let axis = labels.iter().position(|d| d == c).unwrap();
        at * length(*c) + index[axis]
    })
}

fn naive(text: &str) -> Vec<i64> {
    let (inputs, output) = text.split_once("->").unwrap();
    let terms: Vec<&[u8]> = inputs.split(',').map(str::as_bytes).collect();
    let mut labels: Vec<u8> = terms.concat();
    labels.sort_unstable();
    labels.dedup();
    let mut sums = vec![0; output.bytes().map(length).product()];
    for mut n in 0..labels.iter().map(|c| length(*c)).product() {
        let mut index = vec![];
        for c in &labels {
            index.push(n % length(*c));
            n /= length(*c);
        }
        let factor = |(k, term): (usize, &&[u8])| element(k, position(term, &labels, &index));
        sums[position(output.as_bytes(), &labels, &index)] +=
            terms.iter().enumerate().map(factor).product::<i64>();
    }
    sums
}

/// The same elements in another memory layout.
fn laid_out(a: &NdArray, layout: usize) -> NdArray {
    match layout {
        1 => a.t().copy().unwrap().t(),
        2 => {
            let index = vec![Index::from(Slice::from(..).by(-1)); a.ndim()];
            a.index(&index).unwrap().copy().unwrap().index(&index).unwrap()
        }
        _ => a.clone(),
    }
}

#[test]
fn naive_sums() {
    let widest = DType::from_text("G", false).unwrap();
    for (t, text) in TEXTS.iter().enumerate() {
        let expected = naive(text);
        let inputs = text.split("->").next().unwrap();
        for (n, char) in "?bhilefdgFD".chars().enumerate() {
            let dtype = DType::from_text(&char.to_string(), false).unwrap();
            for layout in 0..3 {
                if cfg!(miri) && (t + n + layout) % 7 != 0 {
                    continue;
                }
                let operands: Vec<NdArray> = (inputs.split(',').enumerate())
                    .map(|(k, term)| {
                        let shape: Vec<usize> = term.bytes().map(length).collect();
                        let size = shape.iter().product();
                        let x: Vec<i64> = (0..size).map(|i| element(k, i)).collect();
                        let a = NdArray::from_shape_vec(shape, x).unwrap().astype(&dtype).unwrap();
                        laid_out(&a, layout)
                    })
                    .collect();
                // Calculating in another type needs buffers. It would count true elements.
                for other in [Some(widest.clone()), None].into_iter().skip((char == '?') as usize) {
                    let opts = EinsumOpts { dtype: other, ..Default::default() };
                    let result = einsum_with(*text, &operands, &opts).unwrap();
                    // Bytes overflow, and all numbers but 0 are true. Views keep their dtype.
                    let expected =
                        NdArray::from_vec(expected.clone()).astype(result.dtype()).unwrap();
                    let numbers =
                        |a: &NdArray| a.astype(DType::I64).unwrap().to_vec::<i64>().unwrap();
                    assert_eq!(numbers(&result), numbers(&expected), "{text} {char} {layout}");
                }
            }
        }
    }
}
