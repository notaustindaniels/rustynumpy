//! `det`, `inv`, `solve`, `eigh`, `svd`, `qr`, `lstsq` and friends.

use super::{Documented, types_of};
use crate::error::{Error, Result};
use crate::ufunc::{LoopCtx, LoopFn, Ufunc};
use rnp_linalg::umath::{GUFUNCS, Gufunc, TypedLoop, take_memory_error};
use std::sync::{Arc, LazyLock};

pub use rnp_linalg::umath::{ILP64, VERSION};

/// Runs the kernel in the method's data.
///
/// Matrices that cannot be worked on, such as singular ones, set the invalid flag.
unsafe fn run(ctx: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
    let data = ctx
        .method
        .data
        .as_ref()
        .and_then(|data| data.downcast_ref::<TypedLoop>());
    // SAFETY: the kernels have the conventions of ufunc loops.
    unsafe { (data.expect("set together with the loop").run)(args, dims, steps) };
    if take_memory_error() {
        Err(Error::memory(""))
    } else {
        Ok(())
    }
}

fn descriptor(name: &str) -> &'static Gufunc {
    GUFUNCS
        .iter()
        .find(|gufunc| gufunc.name == name)
        .expect("a ufunc of this module")
}

fn build(gufunc: &'static Gufunc) -> Ufunc {
    let ufunc = Ufunc::new(gufunc.name, gufunc.nin, gufunc.nout);
    let mut ufunc = ufunc
        .and_then(|ufunc| ufunc.with_signature(gufunc.signature))
        .expect("a valid signature");
    if gufunc.min_dim.is_some() {
        ufunc.process_core_dims = Some(|ufunc, dims| {
            descriptor(&ufunc.name)
                .process_core_dims(dims)
                .map_err(Error::value)
        });
    }
    for typed in gufunc.loops {
        let (types, data) = (types_of(typed.types), Arc::new(*typed));
        // SAFETY: `run` calls the kernel in the data, which is for these types.
        unsafe { ufunc.add_loop(&types, LoopFn::Strided(run), Some(data)) };
    }
    ufunc
}

/// The ufuncs of `numpy.linalg._umath_linalg`.
pub fn all() -> &'static [Documented] {
    static ALL: LazyLock<Vec<Documented>> = LazyLock::new(|| {
        let documented = |gufunc: &'static Gufunc| Documented {
            ufunc: Arc::new(build(gufunc)),
            doc: gufunc.doc,
        };
        GUFUNCS.iter().map(documented).collect()
    });
    &ALL
}

/// The ufunc of this name.
pub fn get(name: &str) -> Option<&'static Arc<Ufunc>> {
    all()
        .iter()
        .map(|entry| &entry.ufunc)
        .find(|ufunc| ufunc.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::Allocated;
    use crate::dtype::DType;
    use crate::flags::Order;
    use crate::ufunc::exec::{CallArgs, Input, prepare};

    fn matrix(shape: &[isize], values: &[f64]) -> Allocated {
        let array = Allocated::zeros(shape, DType::of::<f64>(), Order::C).unwrap();
        // SAFETY: there is one element per value.
        unsafe {
            array
                .raw()
                .data
                .cast::<f64>()
                .copy_from_nonoverlapping(values.as_ptr(), values.len())
        };
        array
    }

    fn call(name: &str, inputs: &[&Allocated]) -> Result<Vec<(Vec<isize>, Vec<f64>)>> {
        let ufunc = get(name).unwrap();
        let inputs: Vec<Input> = inputs
            .iter()
            .map(|array| Input::Array(array.raw()))
            .collect();
        let prepared = prepare(ufunc, &CallArgs::new(&inputs))?;
        // SAFETY: the arrays are alive.
        let outputs = unsafe { prepared.run()? };
        Ok(outputs
            .into_iter()
            .map(|output| {
                let array = output.unwrap();
                let raw = array.raw();
                // SAFETY: new arrays are contiguous.
                let values =
                    unsafe { std::slice::from_raw_parts(raw.data.cast::<f64>(), raw.size()) };
                (raw.shape.to_vec(), values.to_vec())
            })
            .collect())
    }

    #[test]
    fn stacked_matrices() {
        let a = matrix(&[2, 2, 2], &[1., 2., 3., 4., 2., 0., 0., 5.]);
        let det = call("det", &[&a]).unwrap();
        assert_eq!(det[0].0, [2]);
        assert!((det[0].1[0] + 2.).abs() < 1e-12 && (det[0].1[1] - 10.).abs() < 1e-12);
        let b = matrix(&[2], &[2., 5.]);
        let x = call("solve1", &[&a, &b]).unwrap();
        assert_eq!(x[0].0, [2, 2]);
        assert_eq!(x[0].1[2..], [1., 1.]);
    }

    #[test]
    fn smaller_dimension() {
        let a = matrix(&[2, 3], &[3., 0., 0., 0., 4., 0.]);
        let svd = call("svd_s", &[&a]).unwrap();
        let shapes: Vec<&[isize]> = svd.iter().map(|(shape, _)| &shape[..]).collect();
        assert_eq!(shapes, [&[2, 2][..], &[2], &[2, 3]]);
        assert_eq!(svd[1].1, [4., 3.]);
    }
}
