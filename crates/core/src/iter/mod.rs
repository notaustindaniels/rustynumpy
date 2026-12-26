//! `nditer`, `nested_iters`, `broadcast`, `flatiter` and `Arrayterator`.
//!
//! [`NdIter`] is a port of NumPy's `NpyIter` with all of its options. Loops inside of this crate
//! use the lighter [`LoopNest`](crate::strided::LoopNest) where they can.

mod arrayterator;
mod broadcast;
mod buffer;
mod construct;
mod core;
mod debug;
mod flags;
mod flat;
mod nditer;
mod neighborhood;
mod nested;

pub use self::core::OpOrigin;
pub use arrayterator::{Arrayterator, BlockSlices, Blocks};
pub use broadcast::{Broadcast, BroadcastArgs};
pub use flags::{
    IntoIterOperands, IterFlags, IterOperand, NEW_AXIS, NdIterOpts, OpFlags, reduction_axis,
};
pub use flat::FlatIter;
pub use nditer::{MultiIndex, NdIter};
pub use neighborhood::{NeighborhoodIter, Padding};
pub use nested::nested_iters;
