//! `diff`, `gradient`, `trapezoid`, `unwrap`, `piecewise`, `select`, `sinc`, `i0`, windows, ...
//! (`lib/_function_base_impl.py`, `lib/_ufunclike_impl.py`)

mod difference;
mod gradient;
mod pieces;
mod special;
mod ufunclike;

pub use difference::{
    DiffOpts, TrapezoidOpts, UnwrapOpts, diff, diff_with, trapezoid, trapezoid_with, unwrap,
    unwrap_with,
};
pub use gradient::{GradientOpts, gradient, gradient_with};
pub use pieces::{Piece, SelectOpts, piecewise, select, select_with};
pub use special::{
    AngleOpts, angle, angle_with, bartlett, blackman, hamming, hanning, i0, kaiser, sinc,
};
pub use ufunclike::{OutOpts, fix, fix_with, isneginf, isneginf_with, isposinf, isposinf_with};
