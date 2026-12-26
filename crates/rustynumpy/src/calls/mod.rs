//! What the engine does, as safe functions. Besides the modules of the array type, this is the
//! only one with `unsafe` code: everything else in the crate is built on these functions.
//!
//! They rely on the invariants of [`ArrayView`] and [`Elements`]: the memory of an array can be
//! read as long as it is borrowed, and nobody writes to it. Only one [`Elements`] can write to
//! its memory, which no array shares.

#![allow(unsafe_code)]

use crate::args::{Axes, Call, Index, Item, Number, Operand, Reduce, Single, Sort};
use crate::array::{check_shape, shape_of, with_axes_of};
use crate::{Array, ArrayView, DType, Elements, dtype};
use engine::alloc::Allocated;
use engine::datetime::busday::{BusdayCalendar, Roll};
use engine::datetime::error::TimeKind;
use engine::datetime::meta::DatetimeMetaData;
use engine::datetime::pyfields::{self, TimeObject};
use engine::datetimes::{TimeZone, busday};
use engine::dims::{self, Dims};
use engine::dtype::{ByteOrderChange, DTypeClass, DatetimeMeta, OpType};
use engine::environment::HostEnvironment;
use engine::error::{Error, Result};
use engine::flags::{Casting, ClipMode, CopyMode, CorrelateMode, Order, SearchSide, SortFlags};
use engine::index::{IndexBuilder, IndexItem, Subscript};
use engine::shape::Reshaped;
use engine::strings::{CaseMethod, CompareOp};
use engine::ufunc::accumulate::{AccumulateArgs, prepare_accumulate, prepare_reduceat};
use engine::ufunc::exec::{AxesList, CallArgs, CoreAxes, Input, Prepared, prepare};
use engine::ufunc::reduce::{Initial, ReduceArgs, prepare_reduce};
use engine::ufunc::reduction::ReduceAxes;
use engine::ufunc::{Literal, Ufunc};
use engine::{RawArray, TypeNum, transfer};
use rustynumpy_core as engine;
use smallvec::SmallVec;
use std::borrow::Cow;

mod comparisons;
mod compiled;
mod copies;
mod dates;
mod indexing;
mod linalg;
mod products;
mod shapes;
mod sorting;
#[cfg(test)]
mod tests;
mod text;
mod ufuncs;

pub use comparisons::*;
pub use compiled::*;
pub use copies::*;
pub use dates::*;
pub use indexing::*;
pub use linalg::*;
pub use products::*;
pub use shapes::*;
pub use sorting::*;
pub use text::*;
pub use ufuncs::*;

/// Wraps a new array.
///
/// # Safety
/// All elements must have been written.
unsafe fn wrap(array: Allocated) -> Result<Array> {
    if array.dtype.has_subarray() {
        return Err(Error::type_(
            "the elements of an array cannot be arrays; its shape should have their axes",
        ));
    }
    if array.dtype.needs_api() || array.dtype.num() == TypeNum::Object {
        dtype::check(&array.dtype)?;
    }
    if array.dtype.fields().is_some() {
        clear_gaps(&array);
    }
    // SAFETY: the caller says that all elements were written, and there is nothing in between.
    // The dtype was checked.
    Ok(unsafe { Array::from_engine(array) })
}

/// Structs may have bytes that belong to no field, which are not written if the fields are
/// copied one by one. Reading them would be undefined behaviour.
fn clear_gaps(array: &Allocated) {
    /// The bytes of an element that belong to a field.
    fn mark(dtype: &engine::DType, bytes: &mut [bool]) {
        if let Some((base, _)) = dtype.subarray_info() {
            if base.itemsize() > 0 {
                bytes
                    .chunks_mut(base.itemsize())
                    .for_each(|item| mark(base, item));
            }
        } else if let Some(fields) = dtype.fields() {
            for field in fields {
                mark(
                    &field.dtype,
                    &mut bytes[field.offset..][..field.dtype.itemsize()],
                );
            }
        } else {
            bytes.fill(true);
        }
    }
    let mut is_field = vec![false; array.itemsize()];
    mark(&array.dtype, &mut is_field);
    let gaps: Vec<isize> = (0..)
        .zip(&is_field)
        .filter(|(_, is_field)| !**is_field)
        .map(|(i, _)| i)
        .collect();
    if gaps.is_empty() {
        return;
    }
    let elements = engine::raw::StridedLoop::new(&array.shape, [(array.data, &array.strides[..])]);
    let result = elements.for_each(|[data], [stride], n| {
        for i in 0..n as isize {
            for &gap in &gaps {
                // SAFETY: a byte of an element of a new array.
                unsafe { data.offset(i * stride + gap).write(0) };
            }
        }
        Ok(())
    });
    debug_assert!(result.is_ok());
}

/// Refuses to calculate with elements that need Python.
fn check_dtypes(dtypes: &[engine::DType]) -> Result<()> {
    for dtype in dtypes {
        if dtype.needs_api() || dtype.num() == TypeNum::Object {
            dtype::check(dtype)?;
        }
    }
    Ok(())
}
