// The loss of a classifier and its gradient, also for large numbers. In Python:
//
//     import numpy as np
//
//     def logsumexp(a, axis):
//         largest = a.max(axis=axis, keepdims=True)
//         return largest + np.log(np.exp(a - largest).sum(axis=axis, keepdims=True))
//
//     def cross_entropy(logits, targets):
//         rows = np.arange(len(targets))
//         log_probabilities = logits - logsumexp(logits, axis=-1)
//         gradient = np.exp(log_probabilities)
//         gradient[rows, targets] -= 1
//         return -log_probabilities[rows, targets].mean(), gradient / len(targets)
//
//     logits = np.array([[1000, 1001, 1002], [-1, 0, 3], [0, 0, 0]], dtype=np.float32)
//     loss, gradient = cross_entropy(logits, np.array([2, 2, 0]))
//     print(loss, gradient.dtype)
//     print(gradient.round(4))
//     print(np.logaddexp.reduce(logits, axis=1))

use np::ufunc::LOGADDEXP;
use rustynumpy as np;
use rustynumpy::prelude::*;

fn logsumexp(a: &Array, axis: isize) -> np::Result<Array> {
    let options = np::axis(axis).keepdims(true);
    let largest = a.max(options.clone())?;
    let sum = np::exp(a - &largest)?.sum(options)?;
    Ok(largest + np::log(sum)?)
}

fn cross_entropy(logits: &Array, targets: &Array) -> np::Result<(Array, Array)> {
    let rows = np::arange(targets.size())?;
    let log_probabilities = logits - logsumexp(logits, -1)?;
    let mut gradient = np::exp(&log_probabilities)?;
    gradient.update((&rows, targets), |probability| probability - 1)?;
    let loss = -log_probabilities.get((&rows, targets))?.mean(())?;
    Ok((loss, gradient / targets.size()))
}

fn main() -> np::Result<()> {
    let logits = np::array([[1000, 1001, 1002], [-1, 0, 3], [0, 0, 0]]).astype(np::float32)?;
    let (loss, gradient) = cross_entropy(&logits, &np::array([2, 2, 0]))?;
    println!("{loss} {}", gradient.dtype());
    println!("{}", gradient.round(4)?);
    println!("{}", LOGADDEXP.reduce(&logits, 1)?);
    Ok(())
}
