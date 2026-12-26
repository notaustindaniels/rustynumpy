//! Tests of the loops as callers see them, against results of NumPy 2.5.3.
//!
//! `generate.py` wrote the reference data. It makes up the same numbers as [`Random`]
//! here, and the tests compare hashes of the results, except for functions whose last
//! digits depend on the machine.

mod elementwise;
mod objects;
mod products;

use super::get;
use crate::dtype::TypeNum;
use crate::error::Result;
use crate::math::f16;
use crate::math::fpstatus::{self, FpFlags};
use crate::math::simd::{Level, level, limit_level};
use crate::ufunc::definitions::DEFINITIONS;
use crate::ufunc::{ArrayMethod, LoopCtx, LoopFlags, LoopFn};
use std::sync::{Mutex, PoisonError};

fn fnv1a(bytes: &[u8], state: u64) -> u64 {
    let step = |state: u64, &byte| (state ^ byte as u64).wrapping_mul(0x100000001b3);
    bytes.iter().fold(state, step)
}

const EMPTY: u64 = 0xcbf29ce484222325;

/// SplitMix64, started with the hash of a text.
struct Random(u64);

impl Random {
    fn new(text: &str) -> Random {
        Random(fnv1a(text.as_bytes(), EMPTY))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = self.0;
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// The next number of a type; some of them are special ones, if wanted.
    fn number(&mut self, code: u8, special: bool) -> Item {
        let r = self.next();
        let is_special = special && r & 3 == 0;
        match code {
            b'?' => Item::from_bits(code, r >> 8 & 1),
            b'F' | b'D' => {
                let (mut parts, part) = (Random(r), code.to_ascii_lowercase());
                let re = parts.number(part, special);
                Item::complex(re, parts.number(part, special))
            }
            b'e' | b'f' | b'd' => {
                let [max, tiny, smallest] = match code {
                    b'e' => [65504.0, 2f64.powi(-14), 2f64.powi(-24)],
                    b'f' => [f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)].map(f64::from),
                    _ => [f64::MAX, f64::MIN_POSITIVE, f64::from_bits(1)],
                };
                let numbers = [
                    0.0,
                    1.0,
                    0.5,
                    2.0,
                    1.5,
                    2.5,
                    3.0,
                    f64::INFINITY,
                    max,
                    tiny,
                    smallest,
                ];
                let choice = (r >> 2) as usize % (2 * numbers.len() + 1);
                Item::from_f64(
                    code,
                    if !is_special {
                        ((r >> 11) as f64 * 2f64.powi(-53) - 0.5) * 200.0
                    } else if choice == 2 * numbers.len() {
                        f64::NAN
                    } else if choice % 2 == 1 {
                        -numbers[choice / 2]
                    } else {
                        numbers[choice / 2]
                    },
                )
            }
            _ => {
                let num = TypeNum::from_char(code).unwrap();
                let bits = 8 * num.itemsize() as u32;
                let (max, min) = if num.is_signed() {
                    (u64::MAX >> (65 - bits), 1 << (bits - 1))
                } else {
                    (u64::MAX >> (64 - bits), 0)
                };
                let choice = (r >> 2) as usize % 8;
                let special = [0, 1, 2, 3, max, min, u64::MAX, u64::MAX - 1][choice];
                Item::from_bits(code, if is_special { special } else { r >> 8 })
            }
        }
    }

    /// A small integer, for sums that are the same in any order.
    fn small(&mut self, code: u8) -> Item {
        let r = self.next() >> 8;
        let (re, im) = ((r % 9) as f64 - 4.0, (r / 9 % 9) as f64 - 4.0);
        match code {
            b'F' => Item::complex(Item::from_f64(b'f', re), Item::from_f64(b'f', im)),
            b'D' => Item::complex(Item::from_f64(b'd', re), Item::from_f64(b'd', im)),
            _ => Item::from_f64(code, re),
        }
    }

    fn array(&mut self, code: u8, len: usize, special: bool) -> Array {
        let items: Vec<Item> = (0..len).map(|_| self.number(code, special)).collect();
        Array::new(code, &items)
    }
}

/// The bytes of one number.
#[derive(Clone, Copy)]
struct Item {
    bytes: [u8; 16],
    size: usize,
}

impl Item {
    fn new<const N: usize>(value: [u8; N]) -> Item {
        let mut bytes = [0; 16];
        bytes[..N].copy_from_slice(&value);
        Item { bytes, size: N }
    }

    /// An integer or boolean, of which only the lowest bits count.
    fn from_bits(code: u8, bits: u64) -> Item {
        match TypeNum::from_char(code).unwrap().itemsize() {
            1 => Item::new((bits as u8).to_ne_bytes()),
            2 => Item::new((bits as u16).to_ne_bytes()),
            4 => Item::new((bits as u32).to_ne_bytes()),
            _ => Item::new(bits.to_ne_bytes()),
        }
    }

    fn from_f64(code: u8, x: f64) -> Item {
        match code {
            b'e' => Item::new(f16::from_f64(x).to_bits().to_ne_bytes()),
            b'f' => Item::new((x as f32).to_ne_bytes()),
            _ => Item::new(x.to_ne_bytes()),
        }
    }

    fn complex(re: Item, im: Item) -> Item {
        let mut bytes = re.bytes;
        bytes[re.size..2 * re.size].copy_from_slice(&im.bytes[..re.size]);
        Item {
            bytes,
            size: 2 * re.size,
        }
    }
}

/// Items of one type.
#[derive(Clone)]
struct Array {
    /// Aligned for all types.
    data: Vec<u64>,
    code: u8,
    size: isize,
}

impl Array {
    fn new(code: u8, items: &[Item]) -> Array {
        let mut array = Array::zeros(code, items.len());
        for (i, item) in items.iter().enumerate() {
            assert_eq!(item.size as isize, array.size);
            // SAFETY: the array has room for as many items of this size.
            unsafe {
                array
                    .at(i as isize)
                    .copy_from(item.bytes.as_ptr(), item.size)
            };
        }
        array
    }

    fn zeros(code: u8, len: usize) -> Array {
        let size = TypeNum::from_char(code).unwrap().itemsize();
        Array {
            data: vec![0; (len * size).div_ceil(8)],
            code,
            size: size as isize,
        }
    }

    /// The position of an item, which may be outside of the array.
    fn at(&mut self, index: isize) -> *mut u8 {
        self.data
            .as_mut_ptr()
            .cast::<u8>()
            .wrapping_offset(index * self.size)
    }
}

/// The hash of the results of several calls, and of the floating point errors.
struct Digest {
    state: u64,
    /// Whether zeros of both signs count as the same.
    unsigned_zeros: bool,
}

impl Digest {
    fn new(unsigned_zeros: bool) -> Digest {
        let state = EMPTY;
        Digest {
            state,
            unsigned_zeros,
        }
    }

    /// For the results of a ufunc that treats every element on its own.
    fn elementwise(ufunc: &str) -> Digest {
        // NumPy's `fmax` and `fmin` choose between zeros by their position.
        Digest::new(matches!(ufunc, "fmax" | "fmin"))
    }

    fn add(&mut self, bytes: &[u8]) {
        self.state = fnv1a(bytes, self.state);
    }

    /// Adds some items of an array. All NaNs count as the same.
    fn add_items(&mut self, array: &mut Array, indices: impl Iterator<Item = isize>) {
        for index in indices {
            let item = array.at(index);
            // SAFETY: the caller chooses indices of items.
            unsafe {
                match array.code {
                    b'e' => self.add_real(b'e', item.cast::<f16>().read().to_f64()),
                    b'f' => self.add_real(b'f', item.cast::<f32>().read() as f64),
                    b'd' => self.add_real(b'd', item.cast::<f64>().read()),
                    b'F' => {
                        let [re, im] = item.cast::<[f32; 2]>().read();
                        self.add_real(b'f', re as f64);
                        self.add_real(b'f', im as f64);
                    }
                    b'D' => {
                        let [re, im] = item.cast::<[f64; 2]>().read();
                        self.add_real(b'd', re);
                        self.add_real(b'd', im);
                    }
                    _ => self.add(std::slice::from_raw_parts(item, array.size as usize)),
                }
            }
        }
    }

    fn add_real(&mut self, code: u8, x: f64) {
        let x = if x.is_nan() { f64::NAN } else { x };
        let x = if self.unsigned_zeros && x == 0.0 {
            0.0
        } else {
            x
        };
        let item = Item::from_f64(code, x);
        self.add(&item.bytes[..item.size]);
    }

    fn add_flags(&mut self, flags: FpFlags) {
        self.add(&[flags.0 as u8]);
    }

    fn finish(self) -> String {
        format!("{:08x}", (self.state ^ self.state >> 32) as u32)
    }
}

/// Calls a loop, and returns the floating point errors that NumPy would report.
///
/// # Safety
/// As for the loop.
unsafe fn call(
    ufunc: &str,
    types: &str,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) -> FpFlags {
    let func = get(ufunc, types).unwrap();
    // SAFETY: forwarded from the caller.
    let (result, flags) = fpstatus::capture(|| unsafe { run(func, args, dims, steps) });
    result.unwrap();
    reported(ufunc, flags)
}

/// # Safety
/// As for the loop.
unsafe fn run(func: LoopFn, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
    // SAFETY: forwarded from the caller.
    match func {
        LoopFn::Kernel(kernel) => unsafe { kernel(args, dims, steps) },
        LoopFn::Strided(strided) => {
            let method = ArrayMethod::new("test", 0, &[]);
            let ctx = LoopCtx {
                method: &method,
                dtypes: &[],
                data: None,
            };
            return unsafe { strided(&ctx, args, dims, steps) };
        }
    }
    Ok(())
}

/// The floating point errors that a ufunc cares for.
fn reported(ufunc: &str, flags: FpFlags) -> FpFlags {
    let definition = DEFINITIONS
        .iter()
        .find(|definition| definition.name == ufunc);
    if definition.unwrap().flags.contains(LoopFlags::NO_FP_ERRORS) {
        return FpFlags::NONE;
    }
    flags
}

/// Runs a test with the loops for every instruction set that the CPU has.
///
/// Tests that do not use this function may get these loops, too, if they run at the same
/// time. All those must use it that would notice when the loops change under way.
fn at_every_level(test: impl Fn()) {
    static LOCK: Mutex<()> = Mutex::new(());
    // It does not matter if another test has failed.
    let _guard = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    for level in [Level::Baseline, Level::X86V3, Level::X86V4] {
        eprintln!("{level:?}");
        limit_level(level);
        test();
    }
}

/// The lines of a file with reference data, split into words. Those for types that are
/// different on this machine are left out.
fn cases(text: &'static str) -> impl Iterator<Item = Vec<&'static str>> {
    text.lines()
        .map(|line| line.split(' ').collect::<Vec<_>>())
        .filter(|words| TypeNum::Long.itemsize() == 8 || !words[1].contains(['l', 'L']))
}

#[test]
fn copies_for_instruction_sets() {
    at_every_level(|| {
        let copies = super::probe();
        assert_eq!(copies.chosen, copies.usable[0]);
        if level() == Level::Baseline {
            assert_eq!(copies.usable, [None]);
        } else {
            assert_eq!(copies.usable, [Some("X86_V3"), None]);
        }
    });
}

#[test]
fn every_loop_exists() {
    for definition in DEFINITIONS {
        for types in definition.types.split_whitespace() {
            assert!(
                get(definition.name, types).is_some(),
                "{} {types}",
                definition.name
            );
        }
    }
    assert!(get("add", "SS->S").is_none());
    assert!(get("no such ufunc", "dd->d").is_none());
    assert!(get("bitwise_and", "dd->d").is_none());
    assert!(get("add", "").is_none());
}
