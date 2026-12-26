//! Replays what NumPy computed (`tools/golden/gen_math.py`) for the scalar mathematics:
//! half precision, real and complex functions, and the floating point error flags.

#[path = "f_math/common.rs"]
mod common;
#[path = "f_math/complex.rs"]
mod complex;
#[path = "f_math/fallback.rs"]
mod fallback;
#[path = "f_math/flags.rs"]
mod flags;
#[path = "f_math/half.rs"]
mod half;
#[path = "f_math/integer.rs"]
mod integer;
#[path = "f_math/real.rs"]
mod real;
