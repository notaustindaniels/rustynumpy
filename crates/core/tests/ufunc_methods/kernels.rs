//! Plain loops for ufuncs of the tests.

use std::sync::LazyLock;

use rustynumpy_core::dtype::{ClassPattern, DTypeClass, TypeNum};
use rustynumpy_core::element::{Element, c64, c128, f16};
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{
    Identity, LoopCtx, LoopDef, LoopFlags, LoopFn, UFunc, logical_promoter, table,
};
use rustynumpy_math::fpe;

/// Read element `i` of operand `k`.
///
/// # Safety
/// `i` must be less than the length of the loop.
pub unsafe fn at<T: Element>(args: &[*mut u8], steps: &[isize], k: usize, i: usize) -> T {
    // SAFETY: the element is part of the operand.
    unsafe { T::read(args[k].wrapping_offset(steps[k] * i as isize)) }
}

/// Write element `i` of operand `k`.
///
/// # Safety
/// As for [`at`].
pub unsafe fn put<T: Element>(args: &[*mut u8], steps: &[isize], k: usize, i: usize, v: T) {
    // SAFETY: the element is part of the operand.
    unsafe { T::write(args[k].wrapping_offset(steps[k] * i as isize), v) }
}

pub fn types(text: &str) -> Vec<DTypeClass> {
    text.chars().map(|c| DTypeClass::Concrete(TypeNum::from_char(c).unwrap())).collect()
}

/// `max` and `min`, of which the first NaN is the result.
trait Extreme: Element {
    fn extreme(self, other: Self, max: bool) -> Self;
}
macro_rules! extreme {
    ($($t:ty: $nan:expr;)*) => {$(
        impl Extreme for $t {
            fn extreme(self, other: $t, max: bool) -> $t {
                let nan: fn($t) -> bool = $nan;
                let keep = if max { self >= other } else { self <= other };
                if keep || nan(self) { self } else { other }
            }
        }
    )*};
}
extreme! {
    bool: |_| false; i8: |_| false; u8: |_| false; i16: |_| false; u16: |_| false;
    i32: |_| false; u32: |_| false; i64: |_| false; u64: |_| false;
    f16: |x| x.is_nan(); f32: |x| x.is_nan(); f64: |x| x.is_nan();
}
macro_rules! extreme_complex {
    ($($t:ty)*) => {$(
        impl Extreme for $t {
            fn extreme(self, other: $t, max: bool) -> $t {
                if self.re.is_nan() || self.im.is_nan() {
                    return self;
                }
                let number = !other.im.is_nan();
                let above =
                    self.re > other.re && number || self.re == other.re && self.im >= other.im;
                let below =
                    self.re < other.re && number || self.re == other.re && self.im <= other.im;
                if if max { above } else { below } { self } else { other }
            }
        }
    )*};
}
extreme_complex!(c64 c128);

unsafe fn extreme<T: Extreme, const MAX: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    for i in 0..dims[0] {
        unsafe {
            let (a, b): (T, T) = (at(args, steps, 0, i), at(args, steps, 1, i));
            put(args, steps, 2, i, a.extreme(b, MAX));
        }
    }
    // NumPy does this, which also forgets errors of the casts to the buffer.
    if T::NUM.is_complex() || T::NUM.is_float() && T::NUM != TypeNum::Half {
        fpe::clear();
    }
    Ok(())
}

/// Operations of two elements that need no more than their type.
macro_rules! binary {
    ($t:ty, $f:expr) => {{
        unsafe fn run(
            _: &LoopCtx,
            args: &[*mut u8],
            dims: &[usize],
            steps: &[isize],
        ) -> Result<()> {
            let f: fn($t, $t) -> $t = $f;
            for i in 0..dims[0] {
                unsafe { put(args, steps, 2, i, f(at(args, steps, 0, i), at(args, steps, 1, i))) };
            }
            Ok(())
        }
        run as LoopFn
    }};
}

macro_rules! rows {
    ($macro:ident; $($c:literal $t:ty),*) => {
        vec![$(LoopDef::new(types($c), $macro!($t))),*]
    };
}

fn stand_in(name: &str, identity: Identity, rows: Vec<LoopDef>) -> UFunc {
    UFunc::new(name, 2, 1, identity, None, rows).unwrap()
}

macro_rules! extremes {
    ($max:literal) => {{
        macro_rules! kernel {
            ($t:ty) => {
                extreme::<$t, $max>
            };
        }
        let mut rows = rows!(kernel; "???" bool, "bbb" i8, "BBB" u8, "hhh" i16, "HHH" u16, "iii" i32,
            "III" u32, "lll" i64, "LLL" u64, "qqq" i64, "QQQ" u64);
        rows.extend(rows!(kernel; "eee" f16, "fff" f32, "ddd" f64, "ggg" f64, "FFF" c64, "DDD" c128,
            "GGG" c128));
        rows.iter_mut().for_each(|row| row.flags |= LoopFlags::NO_FPE);
        rows
    }};
}

macro_rules! bitwise {
    ($op:tt) => {{
        macro_rules! kernel {
            ($t:ty) => {
                binary!($t, |x, y| x $op y)
            };
        }
        rows!(kernel; "???" bool, "bbb" i8, "BBB" u8, "hhh" i16, "HHH" u16, "iii" i32, "III" u32,
            "lll" i64, "LLL" u64, "qqq" i64, "QQQ" u64)
    }};
}

fn logical(name: &str, identity: Identity, f: LoopFn) -> UFunc {
    let flags = LoopFlags::NO_FPE | LoopFlags::FORCE_CAST_INPUTS;
    let ufunc = stand_in(name, identity, vec![LoopDef::new(types("???"), f).flags(flags)]);
    ufunc.add_promoter([ClassPattern::Any; 3], logical_promoter).unwrap();
    ufunc
}

macro_rules! logaddexp {
    ($t:ident) => {
        |x: $t, y: $t| {
            if x == y {
                return x + std::$t::consts::LN_2;
            }
            let d = x - y;
            if d > 0.0 {
                x + (-d).exp().ln_1p()
            } else if d <= 0.0 {
                y + d.exp().ln_1p()
            } else {
                d
            }
        }
    };
}

static STAND_INS: LazyLock<Vec<UFunc>> = LazyLock::new(|| {
    vec![
        stand_in("maximum", Identity::Reorderable, extremes!(true)),
        stand_in("minimum", Identity::Reorderable, extremes!(false)),
        stand_in("bitwise_and", Identity::MinusOne, bitwise!(&)),
        stand_in("bitwise_or", Identity::Zero, bitwise!(|)),
        logical("logical_and", Identity::True, binary!(bool, |x, y| x & y)),
        logical("logical_or", Identity::False, binary!(bool, |x, y| x | y)),
        stand_in(
            "logaddexp",
            Identity::MinusInfinity,
            vec![
                LoopDef::new(
                    types("eee"),
                    binary!(f16, |x, y| { f16::from_f32(logaddexp!(f32)(x.to_f32(), y.to_f32())) }),
                ),
                LoopDef::new(types("fff"), binary!(f32, logaddexp!(f32))),
                LoopDef::new(types("ddd"), binary!(f64, logaddexp!(f64))),
                LoopDef::new(types("ggg"), binary!(f64, logaddexp!(f64))),
            ],
        ),
    ]
});

/// The ufunc of the package.
pub fn real(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|u| u.name() == name).expect("a ufunc of the table")
}

/// The ufunc of that name. If nobody has written its kernels yet, one with simple loops.
pub fn ufunc(name: &str) -> &'static UFunc {
    let real = real(name);
    match STAND_INS.iter().find(|u| u.name() == name) {
        Some(stand_in) if !has_kernels(real) => stand_in,
        _ => real,
    }
}

fn has_kernels(ufunc: &UFunc) -> bool {
    use rustynumpy_core::NdArray;
    let x = NdArray::from_elem(1i8);
    let result = ufunc.call([(&x).into(), (&x).into()]);
    fpe::clear();
    !matches!(result, Err(e) if e.kind() == rustynumpy_core::error::ErrorKind::NotImplemented)
}
