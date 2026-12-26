//! Reads the reference data in `tests/data` and compares functions with it.
//!
//! `data/generate.py` wrote the files with NumPy. They consist of blocks, each of which
//! begins with a line of text: a name, NumPy's type character for every column, and the
//! number of rows. The columns follow one after the other in little-endian order.

// Not every test uses everything.
#![allow(dead_code)]

use rnp_math::fpstatus::{self, FpFlags};
use rnp_math::{Complex, Float, c64, c128, f16};
use std::collections::HashMap;
use std::fmt::{Debug, Write};
use std::hint::black_box;

/// A type of the columns.
pub trait Element: Copy + Debug {
    const CODE: char;
    const SIZE: usize;
    fn from_le(bytes: &[u8]) -> Self;
    /// Whether the bits are equal, except those of a NaN.
    fn same(self, expected: Self) -> bool;
    /// Whether a function of the C library may have returned this instead of
    /// `expected`: a zero, an infinity or a NaN must be the same, other numbers have to
    /// have the same sign and to agree to within `ulps` units in the last place.
    fn close(self, expected: Self, ulps: u32) -> bool {
        let _ = ulps;
        self.same(expected)
    }
    /// The same, but without what C leaves open: the signs of zeros, and which part is an
    /// infinity or a NaN.
    fn close_enough(self, expected: Self, ulps: u32) -> bool {
        self.close(expected, ulps)
    }
    fn has_nan(self) -> bool {
        false
    }
}

macro_rules! implement_integer {
    ($($t:ident $code:literal;)*) => {$(
        impl Element for $t {
            const CODE: char = $code;
            const SIZE: usize = size_of::<$t>();
            fn from_le(bytes: &[u8]) -> $t {
                $t::from_le_bytes(bytes.try_into().unwrap())
            }
            fn same(self, expected: $t) -> bool {
                self == expected
            }
        }
    )*};
}
implement_integer! { i8 'b'; u8 'B'; i32 'i'; u32 'I'; i64 'q'; u64 'Q'; }

impl Element for bool {
    const CODE: char = '?';
    const SIZE: usize = 1;
    fn from_le(bytes: &[u8]) -> bool {
        bytes[0] != 0
    }
    fn same(self, expected: bool) -> bool {
        self == expected
    }
}

/// The real types.
pub trait Real: Element + Float {
    /// The number of steps from one number to the other. Zeros are equal, as are NaNs.
    fn ulps_from(self, other: Self) -> u64;
}

macro_rules! implement_float {
    ($($t:ident $code:literal, $bits:ident, $complex:ident $complex_code:literal;)*) => {$(
        impl Element for $t {
            const CODE: char = $code;
            const SIZE: usize = size_of::<$t>();
            fn from_le(bytes: &[u8]) -> $t {
                $t::from_bits($bits::from_le_bytes(bytes.try_into().unwrap()))
            }
            fn same(self, expected: $t) -> bool {
                self.to_bits() == expected.to_bits() || self.is_nan() && expected.is_nan()
            }
            fn has_nan(self) -> bool {
                self.is_nan()
            }
            fn close(self, expected: $t, ulps: u32) -> bool {
                self.same(expected)
                    || self.is_finite()
                        && expected.is_finite()
                        && expected != 0.0
                        && self.is_sign_negative() == expected.is_sign_negative()
                        && self.ulps_from(expected) <= ulps as u64
            }
        }

        impl Real for $t {
            fn ulps_from(self, other: $t) -> u64 {
                let (a, b) = (self.abs().to_bits() as u64, other.abs().to_bits() as u64);
                if self.is_nan() && other.is_nan() {
                    0
                } else if self.is_sign_negative() == other.is_sign_negative() {
                    a.abs_diff(b)
                } else {
                    a + b
                }
            }
        }

        impl Element for $complex {
            const CODE: char = $complex_code;
            const SIZE: usize = size_of::<$complex>();
            fn from_le(bytes: &[u8]) -> $complex {
                let (re, im) = bytes.split_at(size_of::<$t>());
                Complex::new($t::from_le(re), $t::from_le(im))
            }
            fn same(self, expected: $complex) -> bool {
                self.re.same(expected.re) && self.im.same(expected.im)
            }
            fn has_nan(self) -> bool {
                self.re.is_nan() || self.im.is_nan()
            }
            fn close(self, expected: $complex, ulps: u32) -> bool {
                // Libraries only promise accuracy relative to the larger part.
                let largest = expected.re.abs().max(expected.im.abs());
                let tolerance = ulps as $t * $t::EPSILON * largest;
                let part_is_close = |x: $t, y: $t| {
                    x.close(y, ulps) || largest.is_finite() && (x - y).abs() <= tolerance
                };
                part_is_close(self.re, expected.re) && part_is_close(self.im, expected.im)
            }
            fn close_enough(self, expected: $complex, ulps: u32) -> bool {
                let is_finite = |z: $complex| z.re.is_finite() && z.im.is_finite();
                if !is_finite(expected) {
                    return !is_finite(self);
                }
                // Adding zero makes a negative one positive.
                Complex::new(self.re + 0.0, self.im + 0.0)
                    .close(Complex::new(expected.re + 0.0, expected.im + 0.0), ulps)
            }
        }
    )*};
}
implement_float! {
    f32 'f', u32, c64 'F';
    f64 'd', u64, c128 'D';
}

impl Element for f16 {
    const CODE: char = 'e';
    const SIZE: usize = 2;
    fn from_le(bytes: &[u8]) -> f16 {
        f16::from_bits(u16::from_le_bytes(bytes.try_into().unwrap()))
    }
    fn same(self, expected: f16) -> bool {
        self.to_f32().same(expected.to_f32())
    }
    fn has_nan(self) -> bool {
        self.is_nan()
    }
    fn close(self, expected: f16, _ulps: u32) -> bool {
        // Errors of an f32 rarely survive the conversion, and then change the last bit.
        self.same(expected)
            || self.to_bits().abs_diff(expected.to_bits()) == 1 && !expected.to_f32().is_nan()
    }
}

/// What a function returns: a number, or two.
pub trait Outcome: Copy + Debug {
    const COLUMNS: usize;
    fn read(block: &Block, column: usize, row: usize) -> Self;
    fn equals(self, expected: Self) -> bool;
    fn approximates(self, expected: Self, ulps: u32) -> bool;
    fn roughly_approximates(self, expected: Self, ulps: u32) -> bool {
        self.approximates(expected, ulps)
    }
    fn has_nan(self) -> bool;
}

impl<T: Element> Outcome for T {
    const COLUMNS: usize = 1;
    fn read(block: &Block, column: usize, row: usize) -> T {
        block.get(column, row)
    }
    fn equals(self, expected: T) -> bool {
        self.same(expected)
    }
    fn approximates(self, expected: T, ulps: u32) -> bool {
        self.close(expected, ulps)
    }
    fn roughly_approximates(self, expected: T, ulps: u32) -> bool {
        self.close_enough(expected, ulps)
    }
    fn has_nan(self) -> bool {
        Element::has_nan(self)
    }
}

impl<A: Element, B: Element> Outcome for (A, B) {
    const COLUMNS: usize = 2;
    fn read(block: &Block, column: usize, row: usize) -> (A, B) {
        (block.get(column, row), block.get(column + 1, row))
    }
    fn equals(self, expected: (A, B)) -> bool {
        self.0.same(expected.0) && self.1.same(expected.1)
    }
    fn approximates(self, expected: (A, B), ulps: u32) -> bool {
        self.0.close(expected.0, ulps) && self.1.close(expected.1, ulps)
    }
    fn has_nan(self) -> bool {
        self.0.has_nan() || self.1.has_nan()
    }
}

/// A table of numbers.
#[derive(Clone, Copy)]
pub struct Block<'a> {
    types: &'a str,
    pub rows: usize,
    data: &'a [u8],
}

fn size_of_code(code: char) -> usize {
    match code {
        'b' | 'B' | '?' => 1,
        'e' => 2,
        'i' | 'I' | 'f' => 4,
        'q' | 'Q' | 'd' | 'F' => 8,
        'D' => 16,
        _ => panic!("unknown type {code}"),
    }
}

impl Block<'_> {
    pub fn get<T: Element>(&self, column: usize, row: usize) -> T {
        assert_eq!(
            self.types.chars().nth(column),
            Some(T::CODE),
            "column {column}"
        );
        assert!(row < self.rows);
        let start: usize = self.types.chars().take(column).map(size_of_code).sum();
        let start = start * self.rows + row * T::SIZE;
        T::from_le(&self.data[start..start + T::SIZE])
    }

    pub fn column<T: Element>(&self, column: usize) -> Vec<T> {
        (0..self.rows).map(|row| self.get(column, row)).collect()
    }
}

/// How exactly a function has to agree with the reference.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Accuracy {
    /// The bits and the flags are equal.
    Exact,
    /// The bits are equal. NumPy's loop discards the flags.
    Quiet,
    /// The function comes from the C library, of which there are many versions. Results
    /// may differ by the given number of units in the last place, and `underflow` is not
    /// compared.
    Library(u32),
    /// Like `Library`, but NumPy's loop discards the flags.
    QuietLibrary(u32),
    /// Like `Library`, but the function certainly comes from another library than
    /// NumPy's. C leaves it to the library which flags a NaN raises.
    OtherLibrary(u32),
    /// A function of complex numbers from the C library of macOS, as in NumPy. What has to be
    /// checked is that it is the right one: neither the flags nor what C leaves open.
    Foreign(u32),
}

/// Whether the C library is glibc, as it was for the reference data.
pub const HAS_GLIBC: bool = cfg!(all(target_os = "linux", target_env = "gnu"));

/// The accuracy of a function that comes from the C library.
pub fn library(ulps: u32) -> Accuracy {
    if HAS_GLIBC {
        Accuracy::Library(ulps)
    } else {
        Accuracy::OtherLibrary(ulps)
    }
}

/// Whether the C library of macOS does something else that C allows: complex functions of a
/// NaN, and a division by zero that `0 ** -inf` reports.
fn is_open_on_macos(name: &str, arguments: &str) -> bool {
    name.ends_with(['F', 'D']) && arguments.contains("NaN")
        || name.contains("power") && arguments.ends_with("0.0, -inf)")
}

/// The same for functions of complex numbers. On Windows, they are our own ones.
pub fn complex_library(ulps: u32) -> Accuracy {
    if cfg!(target_vendor = "apple") {
        Accuracy::Foreign(ulps)
    } else {
        library(ulps)
    }
}

/// The same for a function that has the same results with all of them.
pub fn exact_library() -> Accuracy {
    if HAS_GLIBC {
        Accuracy::Exact
    } else {
        Accuracy::OtherLibrary(0)
    }
}

/// A file of reference data, and the disagreements found so far.
pub struct Reference {
    blocks: HashMap<&'static str, Block<'static>>,
    failures: usize,
    report: String,
    checked: usize,
}

impl Reference {
    pub fn new(mut file: &'static [u8]) -> Reference {
        let mut blocks = HashMap::new();
        while !file.is_empty() {
            let end = file.iter().position(|&byte| byte == b'\n').unwrap();
            let mut header = std::str::from_utf8(&file[..end]).unwrap().split(' ');
            let mut name = header.next().unwrap();
            let types = header.next().unwrap();
            let rows: usize = header.next().unwrap().parse().unwrap();
            let size: usize = types.chars().map(size_of_code).sum();
            let (data, rest) = file[end + 1..].split_at(size * rows);
            if ["unary", "binary", "ternary"].contains(&name) {
                // The arguments of functions of so many variables of this type.
                name = String::leak(format!("{name}/{types}"));
            }
            let previous = blocks.insert(name, Block { types, rows, data });
            assert!(previous.is_none(), "{name} occurs twice");
            file = rest;
        }
        Reference {
            blocks,
            failures: 0,
            report: String::new(),
            checked: 0,
        }
    }

    pub fn block(&self, name: &str) -> Block<'static> {
        *self
            .blocks
            .get(name)
            .unwrap_or_else(|| panic!("no data for {name}"))
    }

    /// All combinations of `count` arguments, the last of which varies fastest.
    pub fn combinations<T: Element>(&self, count: usize) -> Vec<Vec<T>> {
        let kind = ["unary", "binary", "ternary"][count - 1];
        let some = self.block(&format!("{kind}/{}", T::CODE)).column::<T>(0);
        let mut all = vec![vec![]];
        for _ in 0..count {
            all = all
                .iter()
                .flat_map(|head| some.iter().map(move |&last| [&head[..], &[last]].concat()))
                .collect();
        }
        all
    }

    /// Calls `f` with every element of `arguments` and compares results and flags with
    /// the block `name`, starting at column `first`.
    pub fn check<A: Copy + Debug, R: Outcome>(
        &mut self,
        name: &str,
        first: usize,
        accuracy: Accuracy,
        arguments: &[A],
        f: &dyn Fn(A) -> R,
    ) {
        let block = self.block(name);
        assert_eq!(block.rows, arguments.len(), "{name}");
        for (row, &x) in arguments.iter().enumerate() {
            let expected = R::read(&block, first, row);
            let expected_flags = FpFlags(block.get::<u8>(first + R::COLUMNS, row) as u32);
            let (result, flags) = fpstatus::capture(|| f(black_box(x)));
            let (ulps, ignored) = match accuracy {
                Accuracy::Exact => (0, FpFlags::NONE),
                Accuracy::Quiet => (0, FpFlags::ALL),
                Accuracy::QuietLibrary(ulps) | Accuracy::Foreign(ulps) => (ulps, FpFlags::ALL),
                Accuracy::OtherLibrary(ulps) if expected.has_nan() => (
                    ulps,
                    FpFlags::UNDERFLOW | FpFlags::OVERFLOW | FpFlags::INVALID,
                ),
                Accuracy::Library(ulps) | Accuracy::OtherLibrary(ulps) => {
                    (ulps, FpFlags::UNDERFLOW)
                }
            };
            if cfg!(target_vendor = "apple") && is_open_on_macos(name, &format!("{x:?}")) {
                continue;
            }
            let quiet = matches!(accuracy, Accuracy::Quiet | Accuracy::QuietLibrary(_));
            assert!(
                !quiet || expected_flags.is_empty(),
                "{name}({x:?}) is not quiet"
            );
            let agrees = match accuracy {
                Accuracy::Foreign(_) => result.roughly_approximates(expected, ulps),
                _ if ulps == 0 => result.equals(expected),
                _ => result.approximates(expected, ulps),
            };
            let agrees = agrees && flags.0 & !ignored.0 == expected_flags.0 & !ignored.0;
            self.checked += 1;
            if !agrees {
                self.failures += 1;
                if self.failures <= 40 {
                    writeln!(
                        self.report,
                        "{name}({x:?}) = {result:?} with {flags:?}, NumPy: {expected:?} with \
                         {expected_flags:?}"
                    )
                    .unwrap();
                }
            }
        }
    }

    /// Panics if there was any disagreement.
    pub fn finish(&self) {
        assert!(self.checked > 0);
        assert!(
            self.failures == 0,
            "{} of {} results differ:\n{}",
            self.failures,
            self.checked,
            self.report
        );
    }
}
