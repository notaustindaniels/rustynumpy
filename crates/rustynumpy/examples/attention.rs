// The attention of a transformer with several heads. In Python:
//
//     import numpy as np
//
//     def softmax(x):
//         e = np.exp(x - x.max(axis=-1, keepdims=True))
//         return e / e.sum(axis=-1, keepdims=True)
//
//     def split_heads(x, heads):
//         batch, time, size = x.shape
//         return x.reshape(batch, time, heads, size // heads).transpose(0, 2, 1, 3)
//
//     def attention(q, k, v, mask):
//         scores = np.einsum("bhqd,bhkd->bhqk", q, k) / np.sqrt(q.shape[-1])
//         weights = softmax(np.where(mask, scores, -np.inf))
//         return np.einsum("bhqk,bhkd->bhqd", weights, v), weights
//
//     rng = np.random.default_rng(13)
//     batch, time, size, heads = 2, 5, 8, 2
//     x = rng.standard_normal((batch, time, size))
//     q, k, v = (split_heads(x @ rng.standard_normal((size, size)), heads) for _ in range(3))
//     mask = np.tril(np.ones((time, time), dtype=bool))
//     out, weights = attention(q, k, v, mask)
//     out = out.swapaxes(1, 2).reshape(batch, time, size)
//     print(out.shape, out.sum().round(3))
//     print(weights[0, 0].round(2))

use rustynumpy as np;
use rustynumpy::prelude::*;

fn softmax(x: &Array) -> np::Result<Array> {
    let last = np::axis(-1).keepdims(true);
    let e = np::exp(x - x.max(last.clone())?)?;
    Ok(&e / e.sum(last)?)
}

fn split_heads(x: &Array, heads: usize) -> np::Result<ArrayView<'static>> {
    let [batch, time, size] = x.dims()?;
    x.reshape((batch, time, heads, size / heads))?
        .transpose((0, 2, 1, 3))
}

fn attention(
    q: &ArrayView<'_>,
    k: &ArrayView<'_>,
    v: &ArrayView<'_>,
    mask: &Array,
) -> np::Result<(Array, Array)> {
    let size = q.shape()[3] as f64;
    let scores = np::einsum("bhqd,bhkd->bhqk", (q, k), ())? / size.sqrt();
    let weights = softmax(&np::where_(mask, scores, -np::inf)?)?;
    Ok((np::einsum("bhqk,bhkd->bhqd", (&weights, v), ())?, weights))
}

fn main() -> np::Result<()> {
    let mut rng = np::random::default_rng(13)?;
    let (batch, time, size, heads) = (2, 5, 8, 2);
    let x = rng.standard_normal((batch, time, size))?;
    let mut project = || split_heads(&x.matmul(rng.standard_normal((size, size))?), heads);
    let (q, k, v) = (project()?, project()?, project()?);
    let mask = np::tril(np::ones((time, time), np::bool_)?, ())?;
    let (out, weights) = attention(&q, &k, &v, &mask)?;
    let out = out.swapaxes(1, 2)?.reshape((batch, time, size))?;
    println!("({batch}, {time}, {size}) {}", out.sum(())?.round(3)?);
    println!("{}", weights.get((0, 0))?.round(2)?);
    Ok(())
}
