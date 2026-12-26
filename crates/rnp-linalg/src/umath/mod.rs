//! The generalized ufuncs of `numpy.linalg._umath_linalg`, ported from
//! `numpy/linalg/umath_linalg.cpp`.
//!
//! [`GUFUNCS`] lists them with everything that is needed to register them. The inner
//! loops follow NumPy's convention: `args` has one pointer per operand, `dims` the
//! number of iterations followed by the core dimensions in the order in which they
//! first appear in the signature, and `steps` the outer step of each operand followed
//! by the core steps of all operands, in bytes.
//!
//! Every loop copies matrices to and from packed buffers in column-major order. Where
//! LAPACK reports a failure, the outputs are filled with NaN. All loops but [`det`] and
//! [`slogdet`] use the floating point flags for nothing but this: they leave the invalid
//! flag set if there was a failure, or if it was set before, and all flags clear
//! otherwise. The Python layer turns the flag into a `LinAlgError`.

mod det;
mod eig;
mod layout;
mod qr;
mod solve;
mod svd;

pub use det::{det, slogdet};
pub use eig::{eig, eigh_lo, eigh_up, eigvals, eigvalsh_lo, eigvalsh_up};
pub use qr::{qr_complete, qr_r_raw, qr_reduced};
pub use solve::{cholesky_lo, cholesky_up, inv, solve, solve1};
pub use svd::{lstsq, svd, svd_f, svd_s};

use core::cell::Cell;
use rnp_math::fpstatus::{self, FpFlags};
use rnp_math::{c64, c128};

/// `__version__` of the extension module.
pub const VERSION: &str = "0.1.5";

/// `_ilp64` of the extension module: whether dimensions beyond 32 bits work.
pub const ILP64: bool = usize::BITS == 64;

/// An inner loop: `(args, dims, steps)`.
pub type Loop = unsafe fn(args: &[*mut u8], dims: &[isize], steps: &[isize]);

/// A loop for certain types.
#[derive(Clone, Copy, Debug)]
pub struct TypedLoop {
    /// NumPy's type characters of the inputs and outputs, such as `"FfF"`.
    pub types: &'static str,
    /// The loop itself.
    pub run: Loop,
}

/// Everything about a generalized ufunc, like `GUFUNC_DESCRIPTOR_t`.
#[derive(Clone, Copy, Debug)]
pub struct Gufunc {
    /// Name in the module.
    pub name: &'static str,
    /// Core signature.
    pub signature: &'static str,
    /// Docstring.
    pub doc: &'static str,
    /// Number of inputs.
    pub nin: usize,
    /// Number of outputs.
    pub nout: usize,
    /// Loops in the order in which they are tried.
    pub loops: &'static [TypedLoop],
    /// Index of the core dimension `p` that must be the smaller one of the first two,
    /// see [`Gufunc::process_core_dims`]. The loops rely on it.
    pub min_dim: Option<usize>,
}

impl Gufunc {
    /// Checks the core dimension `p = min(m, n)`, or sets it if it is -1, which means
    /// that no operand determines it (`process_core_dims_func`).
    ///
    /// # Errors
    /// The message of the `ValueError` to raise if the dimension has another size.
    pub fn process_core_dims(&self, core_dims: &mut [isize]) -> Result<(), String> {
        let Some(index) = self.min_dim else { return Ok(()) };
        let (m, n, p) = (core_dims[0], core_dims[1], core_dims[index]);
        let required = m.min(n);
        if p == -1 {
            core_dims[index] = required;
        } else if p != required {
            return Err(format!(
                "core output dimension p must be min(m, n), where m and n are the core \
                 dimensions of the inputs.  Got m={m} and n={n}, so p must be {required}, \
                 but got p={p}."
            ));
        }
        Ok(())
    }
}

/// The loops of a generic function for the types of NumPy's tables, in their order.
macro_rules! loops {
    ($name:ident: $($t:ty => $types:literal),+) => {
        &[$(TypedLoop { types: $types, run: $name::<$t> }),+]
    };
}

/// All generalized ufuncs of the module.
pub static GUFUNCS: [Gufunc; 20] = [
    Gufunc {
        name: "slogdet",
        signature: "(m,m)->(),()",
        doc: "slogdet on the last two dimensions and broadcast on the rest. \n\
              Results in two arrays, one with sign and the other with log of the \
              determinants. \n    \"(m,m)->(),()\" \n",
        nin: 1,
        nout: 2,
        loops: loops!(slogdet: f32 => "fff", f64 => "ddd", c64 => "FFf", c128 => "DDd"),
        min_dim: None,
    },
    Gufunc {
        name: "det",
        signature: "(m,m)->()",
        doc: "det of the last two dimensions and broadcast on the rest. \n    \
              \"(m,m)->()\" \n",
        nin: 1,
        nout: 1,
        loops: loops!(det: f32 => "ff", f64 => "dd", c64 => "FF", c128 => "DD"),
        min_dim: None,
    },
    Gufunc {
        name: "eigh_lo",
        signature: "(m,m)->(m),(m,m)",
        doc: "eigh on the last two dimension and broadcast to the rest, using lower \
              triangle \nResults in a vector of eigenvalues and a matrix with the\
              eigenvectors. \n    \"(m,m)->(m),(m,m)\" \n",
        nin: 1,
        nout: 2,
        loops: loops!(eigh_lo: f32 => "fff", f64 => "ddd", c64 => "FfF", c128 => "DdD"),
        min_dim: None,
    },
    Gufunc {
        name: "eigh_up",
        signature: "(m,m)->(m),(m,m)",
        doc: "eigh on the last two dimension and broadcast to the rest, using upper \
              triangle. \nResults in a vector of eigenvalues and a matrix with the \
              eigenvectors. \n    \"(m,m)->(m),(m,m)\" \n",
        nin: 1,
        nout: 2,
        loops: loops!(eigh_up: f32 => "fff", f64 => "ddd", c64 => "FfF", c128 => "DdD"),
        min_dim: None,
    },
    Gufunc {
        name: "eigvalsh_lo",
        signature: "(m,m)->(m)",
        doc: "eigh on the last two dimension and broadcast to the rest, using lower \
              triangle. \nResults in a vector of eigenvalues and a matrix with the\
              eigenvectors. \n    \"(m,m)->(m)\" \n",
        nin: 1,
        nout: 1,
        loops: loops!(eigvalsh_lo: f32 => "ff", f64 => "dd", c64 => "Ff", c128 => "Dd"),
        min_dim: None,
    },
    Gufunc {
        name: "eigvalsh_up",
        signature: "(m,m)->(m)",
        doc: "eigvalsh on the last two dimension and broadcast to the rest, using upper \
              triangle. \nResults in a vector of eigenvalues and a matrix with the\
              eigenvectors.\n    \"(m,m)->(m)\" \n",
        nin: 1,
        nout: 1,
        loops: loops!(eigvalsh_up: f32 => "ff", f64 => "dd", c64 => "Ff", c128 => "Dd"),
        min_dim: None,
    },
    Gufunc {
        name: "solve",
        signature: "(m,m),(m,n)->(m,n)",
        doc: "solve the system a x = b, on the last two dimensions, broadcast to the \
              rest. \nResults in a matrices with the solutions. \n    \
              \"(m,m),(m,n)->(m,n)\" \n",
        nin: 2,
        nout: 1,
        loops: loops!(solve: f32 => "fff", f64 => "ddd", c64 => "FFF", c128 => "DDD"),
        min_dim: None,
    },
    Gufunc {
        name: "solve1",
        signature: "(m,m),(m)->(m)",
        doc: "solve the system a x = b, for b being a vector, broadcast in the outer \
              dimensions. \nResults in vectors with the solutions. \n    \
              \"(m,m),(m)->(m)\" \n",
        nin: 2,
        nout: 1,
        loops: loops!(solve1: f32 => "fff", f64 => "ddd", c64 => "FFF", c128 => "DDD"),
        min_dim: None,
    },
    Gufunc {
        name: "inv",
        signature: "(m, m)->(m, m)",
        doc: "compute the inverse of the last two dimensions and broadcast to the rest. \n\
              Results in the inverse matrices. \n    \"(m,m)->(m,m)\" \n",
        nin: 1,
        nout: 1,
        loops: loops!(inv: f32 => "ff", f64 => "dd", c64 => "FF", c128 => "DD"),
        min_dim: None,
    },
    Gufunc {
        name: "cholesky_lo",
        signature: "(m,m)->(m,m)",
        doc: "cholesky decomposition of hermitian positive-definite matrices,\n\
              using lower triangle. Broadcast to all outer dimensions.\n    \
              \"(m,m)->(m,m)\"\n",
        nin: 1,
        nout: 1,
        loops: loops!(cholesky_lo: f32 => "ff", f64 => "dd", c64 => "FF", c128 => "DD"),
        min_dim: None,
    },
    Gufunc {
        name: "cholesky_up",
        signature: "(m,m)->(m,m)",
        doc: "cholesky decomposition of hermitian positive-definite matrices,\n\
              using upper triangle. Broadcast to all outer dimensions.\n    \
              \"(m,m)->(m,m)\"\n",
        nin: 1,
        nout: 1,
        loops: loops!(cholesky_up: f32 => "ff", f64 => "dd", c64 => "FF", c128 => "DD"),
        min_dim: None,
    },
    Gufunc {
        name: "svd",
        signature: "(m,n)->(p)",
        doc: "Singular values of array with shape (m, n).\n\
              Return value is 1-d array with shape (min(m, n),).",
        nin: 1,
        nout: 1,
        loops: loops!(svd: f32 => "ff", f64 => "dd", c64 => "Ff", c128 => "Dd"),
        min_dim: Some(2),
    },
    Gufunc {
        name: "svd_s",
        signature: "(m,n)->(m,p),(p),(p,n)",
        doc: "svd (full_matrices=False)",
        nin: 1,
        nout: 3,
        loops: loops!(svd_s: f32 => "ffff", f64 => "dddd", c64 => "FFfF", c128 => "DDdD"),
        min_dim: Some(2),
    },
    Gufunc {
        name: "svd_f",
        signature: "(m,n)->(m,m),(p),(n,n)",
        doc: "svd (full_matrices=True)",
        nin: 1,
        nout: 3,
        loops: loops!(svd_f: f32 => "ffff", f64 => "dddd", c64 => "FFfF", c128 => "DDdD"),
        min_dim: Some(2),
    },
    Gufunc {
        name: "eig",
        signature: "(m,m)->(m),(m,m)",
        doc: "eig on the last two dimension and broadcast to the rest. \n\
              Results in a vector with the  eigenvalues and a matrix with the \
              eigenvectors. \n    \"(m,m)->(m),(m,m)\" \n",
        nin: 1,
        nout: 2,
        loops: loops!(eig: f32 => "fFF", f64 => "dDD", c128 => "DDD"),
        min_dim: None,
    },
    Gufunc {
        name: "eigvals",
        signature: "(m,m)->(m)",
        doc: "eigvals on the last two dimension and broadcast to the rest. \n\
              Results in a vector of eigenvalues. \n",
        nin: 1,
        nout: 1,
        loops: loops!(eigvals: f32 => "fF", f64 => "dD", c128 => "DD"),
        min_dim: None,
    },
    Gufunc {
        name: "qr_r_raw",
        signature: "(m,n)->(p)",
        doc: "Compute TAU vector for the last two dimensions \n\
              and broadcast to the rest. \n",
        nin: 1,
        nout: 1,
        loops: loops!(qr_r_raw: f64 => "dd", c128 => "DD"),
        min_dim: Some(2),
    },
    Gufunc {
        name: "qr_reduced",
        signature: "(m,n),(k)->(m,k)",
        doc: "Compute Q matrix for the last two dimensions \n\
              and broadcast to the rest. \n",
        nin: 2,
        nout: 1,
        loops: loops!(qr_reduced: f64 => "ddd", c128 => "DDD"),
        min_dim: None,
    },
    Gufunc {
        name: "qr_complete",
        signature: "(m,n),(n)->(m,m)",
        doc: "Compute Q matrix for the last two dimensions \n\
              and broadcast to the rest. For m > n. \n",
        nin: 2,
        nout: 1,
        loops: loops!(qr_complete: f64 => "ddd", c128 => "DDD"),
        min_dim: None,
    },
    Gufunc {
        name: "lstsq",
        signature: "(m,n),(m,nrhs),()->(n,nrhs),(nrhs),(),(p)",
        doc: "least squares on the last two dimensions and broadcast to the rest.",
        nin: 3,
        nout: 4,
        loops: loops!(lstsq: f32 => "fffffif", f64 => "dddddid", c64 => "FFfFfif",
                      c128 => "DDdDdid"),
        min_dim: Some(3),
    },
];

thread_local! {
    static OUT_OF_MEMORY: Cell<bool> = const { Cell::new(false) };
}

/// Whether a loop has given up on this thread since the last call because its buffers
/// would not fit into memory. Its outputs have not been written then, and the caller
/// should raise `MemoryError` (`report_no_memory`).
pub fn take_memory_error() -> bool {
    OUT_OF_MEMORY.replace(false)
}

/// Finds out whether about `count` elements of type `T` can be allocated; if not, makes
/// a note for [`take_memory_error`]. `None` means a number that overflows.
fn have_memory<T>(count: Option<usize>) -> bool {
    // Small requests do not fail, because the system overcommits memory.
    const SMALL: usize = 1 << 24;
    let bytes = count.and_then(|n| n.checked_mul(size_of::<T>()));
    let available = match bytes {
        Some(0..SMALL) => true,
        Some(bytes) => Vec::<u8>::new().try_reserve_exact(bytes).is_ok(),
        None => false,
    };
    if !available {
        OUT_OF_MEMORY.set(true);
    }
    available
}

/// `a * b` elements several times over, for [`have_memory`].
fn elements(a: usize, b: usize, times: usize) -> Option<usize> {
    a.checked_mul(b)?.checked_mul(times)
}

/// Runs a loop that returns whether all went well, and signals it by the invalid flag
/// (`get_fp_invalid_and_clear`, `set_fp_invalid_or_clear`).
fn signal_failure(run: impl FnOnce() -> bool) {
    let earlier = fpstatus::take().contains(FpFlags::INVALID);
    let ok = run();
    if earlier || !ok {
        fpstatus::raise_invalid();
    } else {
        fpstatus::clear();
    }
}

/// Calls `f` with the operands of each of `count` iterations.
///
/// # Safety
/// None by itself, but `f` is going to rely on the pointers.
fn for_each<const N: usize>(
    args: &[*mut u8],
    count: isize,
    steps: &[isize],
    mut f: impl FnMut([*mut u8; N]),
) {
    let mut p: [*mut u8; N] = core::array::from_fn(|i| args[i]);
    for _ in 0..count {
        f(p);
        for (p, &step) in p.iter_mut().zip(steps) {
            *p = p.wrapping_offset(step);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptors_are_consistent() {
        for g in &GUFUNCS {
            let operands = g.signature.matches('(').count();
            assert_eq!(g.nin + g.nout, operands, "{}", g.name);
            let inputs = g.signature.split("->").next().unwrap().matches('(').count();
            assert_eq!(g.nin, inputs, "{}", g.name);
            for l in g.loops {
                assert_eq!(l.types.len(), operands, "{}", g.name);
            }
        }
    }

    #[test]
    fn core_dimension_p() {
        let svd = GUFUNCS.iter().find(|g| g.name == "svd").unwrap();
        let mut dims = [5, 3, -1];
        svd.process_core_dims(&mut dims).unwrap();
        assert_eq!(dims, [5, 3, 3]);
        svd.process_core_dims(&mut dims).unwrap();
        dims[2] = 4;
        assert_eq!(
            svd.process_core_dims(&mut dims).unwrap_err(),
            "core output dimension p must be min(m, n), where m and n are the core \
             dimensions of the inputs.  Got m=5 and n=3, so p must be 3, but got p=4."
        );
    }

    #[test]
    fn impossible_allocations_are_noticed() {
        assert!(!take_memory_error());
        assert!(!have_memory::<f64>(elements(usize::MAX, 2, 1)));
        assert!(take_memory_error() && !take_memory_error());
        assert!(!have_memory::<f64>(Some(usize::MAX / 16)));
        assert!(take_memory_error());
        assert!(have_memory::<f64>(elements(1000, 1000, 4)));
        assert!(!take_memory_error());
    }
}
