//! Loops of `matmul`, `vecdot`, `matvec` and `vecmat` (`umath/matmul.c.src`) and the `dot`
//! functions of the dtypes (`multiarray/arraytypes.c.src`), which work the same way.

mod blas;
mod object;
mod sums;

use crate::dtype::{DType, DTypeClass, DotKernels, TypeNum};
use crate::element::{c64, c128, f16};
use crate::error::Result;
use crate::loops::kernel::select;
use crate::ufunc::{LoopCtx, LoopData, LoopFn, UFuncBuilder};
use crate::ufuncs;

use sums::{Conjugate, ConjugateNarrow, Plain};

/// Rows of the numbers that BLAS does not know, all with sums in the order of the elements.
macro_rules! plain_rows {
    ($ufunc:ident, $b:ident: $($t:ty, $row:literal;)*) => {
        match $ufunc {
            "matmul" => { $($b.row($row, select::<sums::MatMul<$t, Plain>>());)* }
            "matvec" => { $($b.row($row, select::<sums::MatVec<$t, Plain>>());)* }
            "vecmat" => { $($b.row($row, select::<sums::VecMat<$t, Conjugate>>());)* }
            "vecdot" => { $($b.row($row, select::<sums::VecDot<$t, Conjugate>>());)* }
            _ => return,
        }
    };
}

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    // `longdouble` has the precision of `float64` here, but its loops are the simple ones.
    plain_rows!(ufunc, b:
        bool, "??->?";
        i8, "bb->b"; u8, "BB->B"; i16, "hh->h"; u16, "HH->H"; i32, "ii->i"; u32, "II->I";
        i64, "ll->l"; u64, "LL->L"; i64, "qq->q"; u64, "QQ->Q";
        f16, "ee->e"; f64, "gg->g"; c128, "GG->G";
    );
    macro_rules! blas_rows {
        ($($t:ty, $row:literal;)*) => {
            match ufunc {
                "matmul" => { $(b.row($row, blas::matmul::<$t>);)* }
                "matvec" => { $(b.row($row, blas::matvec::<$t>);)* }
                "vecmat" => { $(b.row($row, blas::vecmat::<$t>);)* }
                _ => { $(b.row($row, blas::vecdot::<$t, Conjugate>);)* }
            }
        };
    }
    blas_rows!(f32, "ff->f"; f64, "dd->d"; c64, "FF->F"; c128, "DD->D";);
    let func: LoopFn = match ufunc {
        "matmul" => object::matmul,
        "matvec" => object::matvec,
        "vecmat" => object::vecmat,
        _ => object::vecdot,
    };
    b.row("OO->O", func);
}

/// What `dot`, `vdot`, `inner` and `correlate` need of a dtype. All are loops of the shape of
/// a ufunc, but independent of any.
#[derive(Clone, Copy)]
pub(super) struct DotLoops {
    /// Sums of products, as in `vecdot` but without conjugation.
    pub dot: LoopFn,
    /// Sums of products with the first operand conjugated (`vdot`).
    pub vdot: LoopFn,
    /// `dot` of all rows of one matrix with all columns of another, as in `matmul`: every
    /// element is the sum of the products in their order.
    pub matrix: LoopFn,
    /// `dot` of a few elements with the parts of a longer operand that begin at successive
    /// elements: like `dot` with a step for the longer operand only, but quicker. The sums are in the
    /// order of the elements, as NumPy does it for up to 11 real numbers (`small_correlate`).
    pub correlate: LoopFn,
    /// For the types that BLAS knows.
    pub blas: Option<BlasLoops>,
}

/// Loops that `dot` leaves to BLAS.
#[derive(Clone, Copy)]
pub(super) struct BlasLoops {
    /// Like [`DotLoops::matrix`], for matrices that are not empty.
    pub matrix: LoopFn,
    /// Like [`DotLoops::matrix`] too, but with infinities and NaN where [`DotLoops::dot`] has them.
    pub dots: LoopFn,
    /// `(m,n),()->(m,n)`: a matrix times a number.
    pub scale: LoopFn,
}

/// The loops of a dtype, or `None` if it has no `dot`, like strings and `datetime64`.
pub(super) fn dot_loops(dtype: &DType) -> Option<DotLoops> {
    macro_rules! plain {
        ($t:ty) => {
            DotLoops {
                dot: select::<sums::VecDot<$t, Plain>>(),
                vdot: select::<sums::VecDot<$t, ConjugateNarrow>>(),
                matrix: select::<sums::MatMul<$t, Plain>>(),
                correlate: select::<sums::Correlate<$t>>(),
                blas: None,
            }
        };
    }
    macro_rules! blas {
        ($t:ty) => {
            DotLoops {
                dot: blas::vecdot::<$t, Plain>,
                vdot: blas::vecdot::<$t, ConjugateNarrow>,
                correlate: blas::correlate::<$t>,
                blas: Some(BlasLoops {
                    matrix: blas::matrix::<$t>,
                    dots: blas::dots::<$t>,
                    scale: blas::scale::<$t>,
                }),
                ..plain!($t)
            }
        };
    }
    if let DTypeClass::User(class) = dtype.class() {
        let DotKernels { dot, matrix } = class.get().dot()?;
        return Some(DotLoops { dot, vdot: dot, matrix, correlate: dot, blas: None });
    }
    Some(match dtype.num() {
        TypeNum::Bool => plain!(bool),
        TypeNum::Byte => plain!(i8),
        TypeNum::UByte => plain!(u8),
        TypeNum::Short => plain!(i16),
        TypeNum::UShort => plain!(u16),
        TypeNum::Int => plain!(i32),
        TypeNum::UInt => plain!(u32),
        TypeNum::Long | TypeNum::LongLong | TypeNum::TimeDelta => plain!(i64),
        TypeNum::ULong | TypeNum::ULongLong => plain!(u64),
        TypeNum::Half => plain!(f16),
        TypeNum::LongDouble => plain!(f64),
        TypeNum::CLongDouble => plain!(c128),
        TypeNum::Float => blas!(f32),
        TypeNum::Double => blas!(f64),
        TypeNum::CFloat => blas!(c64),
        TypeNum::CDouble => blas!(c128),
        TypeNum::Object => DotLoops {
            dot: object::dot,
            vdot: object::vdot,
            matrix: object::dot_matrix,
            correlate: object::dot,
            blas: None,
        },
        _ => return None,
    })
}

/// Run one of the loops of [`DotLoops`].
///
/// # Safety
/// As for [`LoopFn`].
pub(super) unsafe fn run(
    func: LoopFn,
    args: &[*mut u8; 3],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let static_data = &LoopData::None;
    let ctx = LoopCtx { ufunc: &ufuncs::VECDOT, dtypes: &[], static_data, data: None };
    unsafe { func(&ctx, args, dims, steps) }
}
