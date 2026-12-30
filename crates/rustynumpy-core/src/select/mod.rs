//! Selecting, sorting, searching and counting elements (`item_selection.c`,
//! `calculation.c`, `unique.cpp`).

mod argfunc;
mod compare;
pub(crate) mod convert;
mod extreme;
mod item;
pub(crate) mod lanes;
mod lexsort;
mod nonzero;
mod partition;
mod search;
mod sort;
mod sorter;
mod unique;

pub use argfunc::{argmax, argmin};
pub use compare::Comparator;
pub use convert::check_safe_cast;
pub use lexsort::lexsort;
pub use nonzero::{NonzeroTest, count_nonzero};
pub use partition::{argpartition, partition};
pub use search::{search_dtype, searchsorted};
pub use sort::{argsort, check_argsort, sort, with_field_order};
pub use sorter::try_quicksort;
pub use unique::unique_hash;

#[cfg(test)]
pub(crate) mod testing;
#[cfg(test)]
mod tests;
