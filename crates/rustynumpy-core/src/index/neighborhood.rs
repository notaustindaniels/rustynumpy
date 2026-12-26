//! Iterating over the surroundings of elements, as filters and other operations
//! on neighbouring points do (`PyArray_NeighborhoodIterNew` in `iterators.c` and
//! `_neighborhood_iterator_imp.h`).
//!
//! A [`Neighborhood`] is a box of elements around the position of another
//! iterator, its centre. What is in the parts of the box that reach beyond the
//! edges of the array is a matter of [`Padding`]:
//!
//! ```text
//! let center = FlatIter::new(&image)?;
//! let bounds = [(-1, 1), (-1, 1)];
//! let mut iter = unsafe { Neighborhood::new(center, &bounds, Padding::Mirror)? };
//! for _ in 0..iter.center().size() {
//!     iter.reset();
//!     for _ in 0..iter.size() {
//!         ...                        // one of nine elements is at iter.data()
//!         iter.advance();
//!     }
//!     iter.center_mut().advance();
//! }
//! ```
//!
//! The centre can be a neighborhood itself, which pads the array before the
//! outer one looks at it. The outer padding only begins where both the array and
//! the box of the inner neighborhood end.

use super::copy::{CopyItem, Mover, with_mover};
use super::flat::FlatIter;
use crate::alloc::{Allocated, allocation_size};
use crate::dims::{Dims, checked_product};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::raw::RawArray;
use crate::transfer::cast_element;
use smallvec::SmallVec;

/// The first and the last coordinate along each axis.
type Bounds = SmallVec<[(isize, isize); 4]>;

/// What a neighborhood finds beyond the edges of an array
/// (`NPY_NEIGHBORHOOD_ITER_*_PADDING`), here one that holds `1 2 3`.
#[derive(Clone, Copy, Debug)]
pub enum Padding<'a> {
    /// The integer 0, converted to the dtype of the array: `0 0 | 1 2 3 | 0 0`.
    Zero,
    /// The integer 1, converted to the dtype of the array: `1 1 | 1 2 3 | 1 1`.
    One,
    /// The element of a 0-d array, converted to the dtype of the other array. The
    /// first element of any array will do if that dtype is `object`.
    Constant(&'a RawArray),
    /// The array over and over again: `2 3 | 1 2 3 | 1 2`.
    Circular,
    /// The array and its mirror image by turns: `2 1 | 1 2 3 | 3 2`.
    Mirror,
}

/// [`Padding`] with the constant made ready.
#[derive(Debug)]
enum Edges {
    Constant(Allocated),
    Circular,
    Mirror,
}

impl Edges {
    /// # Safety
    /// The array of [`Padding::Constant`] must be readable. Objects require the
    /// host's interpreter lock.
    unsafe fn new(padding: Padding<'_>, dtype: &DType) -> Result<Edges> {
        static NUMBERS: [i64; 2] = [0, 1];
        let integer = DType::of::<i64>();
        let (from, value) = match padding {
            Padding::Zero => (&integer, (&raw const NUMBERS[0]).cast()),
            Padding::One => (&integer, (&raw const NUMBERS[1]).cast()),
            Padding::Constant(array)
                if array.ndim() == 0 || dtype.num() == TypeNum::Object && array.size() > 0 =>
            {
                (&array.dtype, array.data.cast_const())
            }
            Padding::Constant(_) => {
                return Err(Error::value("setting an array element with a sequence."));
            }
            Padding::Circular => return Ok(Edges::Circular),
            Padding::Mirror => return Ok(Edges::Mirror),
        };
        let element = Allocated::with_strides(&[], &[], dtype.clone(), true)?;
        // SAFETY: both are single elements, and the new one is zeroed.
        unsafe { cast_element(from, value, &element.dtype, element.data)? };
        Ok(Edges::Constant(element))
    }
}

/// An iterator that a [`Neighborhood`] can have as its centre: a [`FlatIter`] or
/// another neighborhood.
pub trait Center: Locate {}

impl Center for FlatIter {}
impl<C: Center> Center for Neighborhood<C> {}

/// What a neighborhood has to know about its centre. Other modules cannot name
/// this trait, so no other type can have it.
pub trait Locate {
    /// The array that the elements come from.
    fn array(&self) -> &RawArray;

    /// The shape that the array is iterated over in.
    fn array_shape(&self) -> &[isize];

    /// The coordinates that lead to an element without any more padding. There
    /// are none along an axis whose last one comes before the first.
    fn limits(&self) -> Bounds;

    /// The coordinates of the current element.
    fn position(&self) -> Dims;

    /// The address of the element at coordinates within the limits.
    fn locate(&self, coordinates: &[isize]) -> *const u8;
}

impl Locate for FlatIter {
    fn array(&self) -> &RawArray {
        &self.array
    }

    fn array_shape(&self) -> &[isize] {
        &self.shape
    }

    fn limits(&self) -> Bounds {
        self.shape.iter().map(|&len| (0, len - 1)).collect()
    }

    fn position(&self) -> Dims {
        FlatIter::position(self)
    }

    fn locate(&self, coordinates: &[isize]) -> *const u8 {
        let offsets = coordinates.iter().zip(&self.strides);
        offsets.fold(self.array.data, |data, (&i, &stride)| {
            data.wrapping_offset(i * stride)
        })
    }
}

/// An iterator over a box of elements around the position of its centre
/// (`PyArrayNeighborhoodIterObject`).
#[derive(Debug)]
pub struct Neighborhood<C = FlatIter> {
    center: C,
    edges: Edges,
    /// The box as coordinates relative to the centre.
    bounds: Bounds,
    shape: Dims,
    size: isize,
    /// The limits of the centre, with the length in place of the last coordinate.
    limits: Bounds,
    /// The position of the centre at the last reset, counted from the first
    /// coordinate within its limits.
    origin: Dims,
    coordinates: Dims,
    data: *const u8,
}

impl<C: Center> Neighborhood<C> {
    /// Surrounds `center` with a box. `bounds` has the first and the last
    /// coordinate of the box along each axis, relative to the centre: with
    /// `(-1, 1)` it covers three elements, the one at the centre being in the
    /// middle.
    ///
    /// # Safety
    /// The array of [`Padding::Constant`] must be readable. If the centre goes
    /// through an array that holds objects, creating and dropping the iterator
    /// requires the host's interpreter lock.
    pub unsafe fn new(
        center: C,
        bounds: &[(isize, isize)],
        padding: Padding<'_>,
    ) -> Result<Neighborhood<C>> {
        let dtype = &center.array().dtype;
        let limits = center.limits();
        if bounds.len() != limits.len() {
            return Err(Error::value(format!(
                "a neighborhood in an array with {} dimensions cannot have bounds for {}",
                limits.len(),
                bounds.len()
            )));
        }
        let too_large = || Error::value("the bounds of the neighborhood are too large");
        let length = |(first, last): (isize, isize)| {
            let len = last.checked_sub(first).and_then(|len| len.checked_add(1));
            len.ok_or_else(too_large)
        };
        let shape = bounds
            .iter()
            .map(|&b| length(b))
            .collect::<Result<Dims>>()?;
        // Nobody could make an array of a larger neighborhood.
        allocation_size(&shape, dtype.itemsize())?;
        let size = checked_product(&shape).ok_or_else(too_large)?;
        // SAFETY: forwarded.
        let edges = unsafe { Edges::new(padding, dtype)? };
        let mut reach = Bounds::new();
        for (axis, (&(_, last), &limits)) in bounds.iter().zip(&limits).enumerate() {
            let len = length(limits)?;
            if len <= 0 && !matches!(edges, Edges::Constant(_)) {
                return Err(Error::value(format!(
                    "cannot pad axis {axis} with its own elements because it has none"
                )));
            }
            // No sum of coordinates will overflow then, because the centre is within
            // its limits, or at the end of them.
            len.checked_add(last).ok_or_else(too_large)?;
            reach.push((limits.0, len));
        }
        let mut this = Neighborhood {
            size,
            origin: Dims::new(),
            coordinates: Dims::new(),
            data: std::ptr::null(),
            bounds: Bounds::from_slice(bounds),
            limits: reach,
            center,
            edges,
            shape,
        };
        this.reset();
        Ok(this)
    }

    /// The iterator in the centre.
    pub fn center(&self) -> &C {
        &self.center
    }

    /// The iterator in the centre, to move it. The neighborhood follows at the
    /// next [`reset`](Self::reset).
    pub fn center_mut(&mut self) -> &mut C {
        &mut self.center
    }

    /// How many elements the neighborhood has, those beyond the edges included.
    pub fn size(&self) -> isize {
        self.size
    }

    /// The size of the neighborhood along each axis.
    pub fn shape(&self) -> &[isize] {
        &self.shape
    }

    /// Where the current element is, relative to the centre.
    pub fn coordinates(&self) -> &[isize] {
        &self.coordinates
    }

    /// The address of the current element. That of a constant is the same
    /// wherever it stands for an element, so nothing should be written to it.
    pub fn data(&self) -> *const u8 {
        self.data
    }

    /// Goes to the first element of the neighborhood of where the centre is now
    /// (`PyArrayNeighborhoodIter_Reset`).
    pub fn reset(&mut self) {
        let position = self.center.position();
        let limits = self.limits.iter();
        self.origin = limits
            .zip(position)
            .map(|(&(first, _), i)| i - first)
            .collect();
        self.coordinates = self.bounds.iter().map(|&(first, _)| first).collect();
        self.data = self.locate(&self.coordinates);
    }

    /// Goes to the next element in C order. After the last one the first comes
    /// again (`PyArrayNeighborhoodIter_Next`).
    pub fn advance(&mut self) {
        for (coordinate, &(first, last)) in self.coordinates.iter_mut().zip(&self.bounds).rev() {
            if *coordinate < last {
                *coordinate += 1;
                break;
            }
            *coordinate = first;
        }
        self.data = self.locate(&self.coordinates);
    }

    /// Copies the neighborhood of where the centre is now into a new array. This
    /// starts with a [`reset`](Self::reset).
    ///
    /// # Safety
    /// The array that the centre goes through must be readable. If it holds
    /// objects, this requires the host's interpreter lock.
    pub unsafe fn to_array(&mut self) -> Result<Allocated> {
        let array = self.center.array();
        let out = Allocated::uninit(&self.shape, array.dtype.clone(), Order::C)?;
        let mover = Mover::new(&array.dtype, &out.dtype, array.is_aligned(), true)?;
        let itemsize = out.itemsize();
        let mut to = out.data;
        self.reset();
        with_mover!(&mover, item => for _ in 0..self.size {
            // SAFETY: the current element is one of the array or the constant, and
            // there is room for each of them.
            unsafe { item.copy(self.data, to)? };
            to = to.wrapping_add(itemsize);
            self.advance();
        });
        Ok(out)
    }
}

impl<C: Center> Locate for Neighborhood<C> {
    fn array(&self) -> &RawArray {
        self.center.array()
    }

    fn array_shape(&self) -> &[isize] {
        self.center.array_shape()
    }

    /// The box, and the array where that is larger. NumPy takes it that the centre
    /// is at the first element.
    fn limits(&self) -> Bounds {
        let bounds = self.bounds.iter().zip(self.array_shape());
        bounds
            .map(|(&(first, last), &len)| (first.min(0), last.max(len - 1)))
            .collect()
    }

    fn position(&self) -> Dims {
        self.coordinates.clone()
    }

    fn locate(&self, coordinates: &[isize]) -> *const u8 {
        let mut inside = Dims::with_capacity(coordinates.len());
        let axes = coordinates.iter().zip(&self.origin).zip(&self.limits);
        for ((&coordinate, &origin), &(first, len)) in axes {
            let i = origin + coordinate;
            let i = match &self.edges {
                Edges::Constant(element) if !(0..len).contains(&i) => return element.data,
                Edges::Constant(_) => i,
                Edges::Circular => i.rem_euclid(len),
                Edges::Mirror => {
                    // It looks the same on both sides of the first edge.
                    let i = if i < 0 { !i } else { i };
                    match i / len % 2 {
                        0 => i % len,
                        _ => len - 1 - i % len,
                    }
                }
            };
            inside.push(first + i);
        }
        self.center.locate(&inside)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::*;
    use super::*;
    use crate::error::ErrorKind;
    use crate::object::testing::{self as host, Value};
    use crate::transfer::to_new;

    const ZERO: Padding<'static> = Padding::Zero;
    const ONE: Padding<'static> = Padding::One;
    const CIRCULAR: Padding<'static> = Padding::Circular;
    const MIRROR: Padding<'static> = Padding::Mirror;

    /// The digits in a neighborhood.
    fn digits<C: Center>(iter: &mut Neighborhood<C>) -> String {
        // SAFETY: the tests only have valid arrays.
        let array = unsafe { iter.to_array().unwrap() };
        assert_eq!(
            (&array.shape[..], array.size()),
            (iter.shape(), iter.size() as usize)
        );
        values::<i64>(&array).iter().map(i64::to_string).collect()
    }

    /// The neighborhoods of all elements of an array of digits.
    fn around(array: &RawArray, bounds: &[(isize, isize)], padding: Padding<'_>) -> String {
        let center = FlatIter::new(array).unwrap();
        // SAFETY: as above.
        let mut iter = unsafe { Neighborhood::new(center, bounds, padding).unwrap() };
        let mut all = vec![];
        for _ in 0..iter.center().size() {
            all.push(digits(&mut iter));
            iter.center_mut().advance();
        }
        all.join(" ")
    }

    /// The neighborhoods of all elements in the neighborhood of the first element.
    fn nested(
        array: &RawArray,
        inner: (&[(isize, isize)], Padding<'_>),
        outer: (&[(isize, isize)], Padding<'_>),
    ) -> String {
        // SAFETY: as above.
        let mut iter = unsafe {
            let center = FlatIter::new(array).unwrap();
            let center = Neighborhood::new(center, inner.0, inner.1).unwrap();
            Neighborhood::new(center, outer.0, outer.1).unwrap()
        };
        let mut all = vec![];
        iter.center_mut().reset();
        for _ in 0..iter.center().size() {
            all.push(digits(&mut iter));
            iter.center_mut().advance();
        }
        all.join(" ")
    }

    /// Expected results come from `test_neighborhood_iterator` of NumPy's
    /// `_multiarray_tests`.
    #[test]
    fn every_padding() {
        let nine = [9.0];
        let nine = view(&nine, &[]);
        let digits = [1i64, 2, 3];
        let check = |bounds: (isize, isize), padding: Padding<'_>, expected: &str| {
            both_ways(&view(&digits, &[3]), |array| {
                assert_eq!(around(array, &[bounds], padding), expected);
            });
        };
        let wide = (-5, 4);
        check(wide, ZERO, "0000012300 0000123000 0001230000");
        check(wide, ONE, "1111112311 1111123111 1111231111");
        check(
            wide,
            Padding::Constant(&nine),
            "9999912399 9999123999 9991239999",
        );
        check(wide, CIRCULAR, "2312312312 3123123123 1231231231");
        check(wide, MIRROR, "2332112332 3321123321 3211233211");
        // Boxes that the centre is not in.
        check((2, 4), ZERO, "300 000 000");
        check((2, 4), CIRCULAR, "312 123 231");
        check((2, 4), MIRROR, "332 321 211");
        check((-7, -5), ZERO, "000 000 000");
        check((-7, -5), CIRCULAR, "312 123 231");
        check((-7, -5), MIRROR, "112 123 233");
        check((0, -1), MIRROR, "  ");
    }

    #[test]
    fn matrices() {
        let nine = [9i64];
        let nine = view(&nine, &[]);
        let digits = [1i64, 2, 3, 4, 5, 6];
        let check = |padding: Padding<'_>, expected: [&str; 6]| {
            both_ways(&view(&digits, &[2, 3]), |array| {
                let found = around(array, &[(-1, 1), (-2, 0)], padding);
                assert_eq!(found, expected.join(" "));
            });
        };
        check(
            ZERO,
            [
                "000001004",
                "000012045",
                "000123456",
                "001004000",
                "012045000",
                "123456000",
            ],
        );
        check(
            ONE,
            [
                "111111114",
                "111112145",
                "111123456",
                "111114111",
                "112145111",
                "123456111",
            ],
        );
        check(
            Padding::Constant(&nine),
            [
                "999991994",
                "999912945",
                "999123456",
                "991994999",
                "912945999",
                "123456999",
            ],
        );
        check(
            CIRCULAR,
            [
                "564231564",
                "645312645",
                "456123456",
                "231564231",
                "312645312",
                "123456123",
            ],
        );
        check(
            MIRROR,
            [
                "211211544",
                "112112445",
                "123123456",
                "211544544",
                "112445445",
                "123456456",
            ],
        );
    }

    /// Expected results come from `test_neighborhood_iterator_oob` of NumPy's
    /// `_multiarray_tests`.
    #[test]
    fn neighborhoods_of_neighborhoods() {
        let digits = [1i64, 2, 3];
        let array = view(&digits, &[3]);
        let check = |inner: Padding<'_>, outer: Padding<'_>, expected: [&str; 3]| {
            // The inner box is larger than the array, within it, or beyond it.
            let boxes = [((-2, 2), (-2, 2)), ((0, 1), (-3, 3)), ((4, 5), (-6, -3))];
            for ((a, b), expected) in boxes.into_iter().zip(expected) {
                assert_eq!(nested(&array, (&[a], inner), (&[b], outer)), expected);
            }
        };
        const WIDE: &str = "00001 00012 00123 01230 12300";
        check(ZERO, ZERO, [WIDE, "0001230 0012300", "0012 0123"]);
        check(
            ZERO,
            ONE,
            [
                "11001 10012 00123 01231 12311",
                "1111231 1112311",
                "1112 1123",
            ],
        );
        check(
            ZERO,
            CIRCULAR,
            [
                "23001 30012 00123 01230 12300",
                "1231231 2312312",
                "0012 0123",
            ],
        );
        check(
            ZERO,
            MIRROR,
            [
                "00001 00012 00123 01233 12332",
                "3211233 2112332",
                "2112 1123",
            ],
        );
        check(
            CIRCULAR,
            ZERO,
            [
                "00231 02312 23123 31230 12300",
                "0001230 0012300",
                "0012 0123",
            ],
        );
        check(
            CIRCULAR,
            CIRCULAR,
            [
                "23231 32312 23123 31232 12323",
                "1231231 2312312",
                "2312 3123",
            ],
        );
        check(
            CIRCULAR,
            MIRROR,
            [
                "32231 22312 23123 31233 12332",
                "3211233 2112332",
                "2112 1123",
            ],
        );
        check(
            MIRROR,
            ONE,
            [
                "11211 12112 21123 11231 12311",
                "1111231 1112311",
                "1112 1123",
            ],
        );
        check(
            MIRROR,
            CIRCULAR,
            [
                "23211 32112 21123 11232 12321",
                "1231231 2312312",
                "2112 1123",
            ],
        );
        check(
            MIRROR,
            MIRROR,
            [
                "12211 22112 21123 11233 12332",
                "3211233 2112332",
                "2112 1123",
            ],
        );

        let digits = [1i64, 2, 3, 4];
        let array = view(&digits, &[2, 2]);
        let check = |inner: Padding<'_>, outer: Padding<'_>, expected: &str| {
            let (a, b) = ([(-1, 0), (-1, 1)], [(0, 1), (-1, 1)]);
            assert_eq!(nested(&array, (&a, inner), (&b, outer)), expected);
        };
        check(ZERO, ONE, "100101 000012 001121 101103 012034 121341");
        check(
            CIRCULAR,
            CIRCULAR,
            "443221 434212 344122 221443 212434 122344",
        );
        check(
            MIRROR,
            CIRCULAR,
            "211211 112112 121121 211433 112334 121343",
        );
    }

    /// NumPy forgets to move the neighborhood along after `PyArray_ITER_GOTO1D` in an
    /// array with one dimension.
    #[test]
    fn any_element_can_be_the_centre() {
        let digits = [1i64, 2, 3, 4, 5, 6];
        for shape in [&[6][..], &[2, 3], &[3, 1, 2]] {
            both_ways(&view(&digits, shape), |array| {
                let bounds = vec![(0, 0); array.ndim()];
                let center = FlatIter::new(array).unwrap();
                // SAFETY: a valid array.
                let mut iter = unsafe { Neighborhood::new(center, &bounds, ZERO).unwrap() };
                for (index, expected) in [(4, "5"), (0, "1"), (-1, "6"), (-6, "1"), (3, "4")] {
                    iter.center_mut().seek(index).unwrap();
                    assert_eq!(super::tests::digits(&mut iter), expected);
                }
                let center = iter.center_mut();
                assert_eq!(center.index(), 3);
                let error = message(center.seek(6)).1;
                assert_eq!(error, "index 6 is out of bounds for size 6");
                assert_eq!(center.index(), 3);
            });
        }
    }

    #[test]
    fn walking_by_hand() {
        let digits = [1i64, 2, 3, 4];
        let array = view(&digits, &[2, 2]);
        let center = FlatIter::new(&array).unwrap();
        // SAFETY: a valid array.
        let mut iter =
            unsafe { Neighborhood::new(center, &[(-1, 0), (0, 1)], Padding::Zero).unwrap() };
        assert_eq!((iter.size(), iter.shape()), (4, &[2, 2][..]));
        let current = |iter: &Neighborhood| {
            // SAFETY: an element of the array or the constant.
            let value = unsafe { iter.data().cast::<i64>().read() };
            (iter.coordinates().to_vec(), value)
        };
        let mut seen = vec![];
        for _ in 0..5 {
            seen.push(current(&iter));
            iter.advance();
        }
        // It starts again after the last element.
        let expected = [
            (vec![-1, 0], 0),
            (vec![-1, 1], 0),
            (vec![0, 0], 1),
            (vec![0, 1], 2),
            (vec![-1, 0], 0),
        ];
        assert_eq!(seen, expected);
        // The centre can move without the neighborhood.
        iter.center_mut().seek(3).unwrap();
        iter.advance();
        assert_eq!(current(&iter), (vec![0, 0], 1));
        iter.reset();
        assert_eq!(current(&iter), (vec![-1, 0], 2));
    }

    #[test]
    fn arrays_of_unusual_shapes() {
        let digits = [7i64, 8];
        assert_eq!(around(&view(&digits[..1], &[]), &[], CIRCULAR), "7");
        assert_eq!(around(&view(&digits[..0], &[2, 0]), &[(0, 0); 2], ZERO), "");
        // There are elements around the end of an empty array, too.
        let empty = view(&digits[..0], &[0]);
        // SAFETY: a valid array.
        let mut iter =
            unsafe { Neighborhood::new(FlatIter::new(&empty).unwrap(), &[(0, 2)], ONE).unwrap() };
        assert_eq!(super::tests::digits(&mut iter), "111");
        // An array that has been broadcast.
        let center = FlatIter::broadcast(&view(&digits, &[2, 1]), &[2, 2, 2]).unwrap();
        // SAFETY: a valid array.
        let mut iter =
            unsafe { Neighborhood::new(center, &[(0, 0), (-1, 1), (0, 2)], ZERO).unwrap() };
        assert_eq!(super::tests::digits(&mut iter), "000770880");
        iter.center_mut().seek(-1).unwrap();
        assert_eq!(super::tests::digits(&mut iter), "700800000");
    }

    #[test]
    fn constants_have_the_dtype_of_the_array() {
        let half = [2.5];
        let half = view(&half, &[]);
        let numbers = [5i64];
        for (dtype, expected) in [
            ("<i2", [0, 1, 2]),
            (">i2", [0, 1, 2]),
            (">c16", [0, 1, 2]),
            ("?", [0, 1, 1]),
            ("<M8[s]", [0, 1, 2]),
            ("T", [0, 1, 2]),
        ] {
            let dtype: DType = dtype.parse().unwrap();
            // SAFETY: valid arrays.
            unsafe {
                let array = to_new(&view(&numbers, &[1]), &dtype, Order::C).unwrap();
                let paddings = [ZERO, ONE, Padding::Constant(&half)];
                for (padding, expected) in paddings.into_iter().zip(expected) {
                    if matches!((padding, dtype.kind()), (Padding::Constant(_), b'M' | b'T')) {
                        continue;
                    }
                    let center = FlatIter::new(&array).unwrap();
                    let mut iter = Neighborhood::new(center, &[(-1, 0)], padding).unwrap();
                    let found = iter.to_array().unwrap();
                    assert_eq!(found.dtype, dtype);
                    let element = values::<i64>(&array)[0];
                    assert_eq!(values::<i64>(&found), [expected, element], "{dtype:?}");
                }
            }
        }
    }

    #[test]
    fn objects() {
        let _host = host::install();
        let integers = |array: &RawArray| -> Vec<Value> {
            let objects = array.data.cast::<crate::object::ObjPtr>();
            // SAFETY: a contiguous array of objects.
            (0..array.size())
                .map(|i| unsafe { host::value(*objects.add(i)) })
                .collect()
        };
        let numbers = [3i64, 4];
        let nine = [9i64];
        let object: DType = "O".parse().unwrap();
        // SAFETY: valid arrays, and the host is installed.
        unsafe {
            let array = to_new(&view(&numbers, &[2]), &object, Order::C).unwrap();
            let nine = to_new(&view(&nine, &[]), &object, Order::C).unwrap();
            for (padding, expected) in [
                (ZERO, [0, 3, 4, 0]),
                (ONE, [1, 3, 4, 1]),
                (Padding::Constant(&nine), [9, 3, 4, 9]),
                (Padding::Constant(&array), [3, 3, 4, 3]),
                (CIRCULAR, [4, 3, 4, 3]),
            ] {
                let center = FlatIter::new(&array).unwrap();
                let mut iter = Neighborhood::new(center, &[(-1, 2)], padding).unwrap();
                let found = iter.to_array().unwrap();
                assert_eq!(integers(&found), expected.map(Value::Int));
            }
        }
    }

    #[test]
    fn unusable_bounds() {
        const MAX: isize = isize::MAX;
        const MIN: isize = isize::MIN;
        let digits = [1i64, 2, 3];
        let matrix = view(&digits, &[1, 3]);
        let empty = view(&digits[..0], &[3, 0]);
        let error = |array: &RawArray, bounds: &[(isize, isize)], padding: Padding<'_>| {
            let center = FlatIter::new(array).unwrap();
            // SAFETY: valid arrays.
            let (kind, text) = message(unsafe { Neighborhood::new(center, bounds, padding) });
            assert_eq!(kind, ErrorKind::Value);
            text
        };
        assert_eq!(
            error(&matrix, &[(0, 0)], ZERO),
            "a neighborhood in an array with 2 dimensions cannot have bounds for 1"
        );
        assert_eq!(
            error(&matrix, &[(0, 0), (0, -2)], ZERO),
            "negative dimensions are not allowed"
        );
        let too_big = "array is too big; `arr.size * arr.dtype.itemsize` is larger than the \
                       maximum possible size.";
        assert_eq!(error(&matrix, &[(0, 0), (1, MAX)], ZERO), too_big);
        let too_large = "the bounds of the neighborhood are too large";
        assert_eq!(error(&matrix, &[(0, 0), (MIN, MAX)], ZERO), too_large);
        assert_eq!(error(&matrix, &[(0, 0), (MAX, MAX)], ZERO), too_large);
        assert_eq!(
            error(&empty, &[(0, 0), (0, 0)], MIRROR),
            "cannot pad axis 1 with its own elements because it has none"
        );
        assert_eq!(
            error(&matrix, &[(0, 0); 2], Padding::Constant(&matrix)),
            "setting an array element with a sequence."
        );
        // The most remote places that there can be.
        assert_eq!(around(&matrix, &[(MIN, MIN), (MIN, MIN)], ZERO), "0 0 0");
        assert_eq!(
            around(&matrix, &[(MIN, MIN), (MIN, MIN)], CIRCULAR),
            "2 3 1"
        );
        assert_eq!(
            around(&matrix, &[(0, 0), (MAX - 3, MAX - 3)], CIRCULAR),
            "2 3 1"
        );

        // The same for the box of an inner neighborhood.
        let center = FlatIter::new(&matrix).unwrap();
        // SAFETY: valid arrays.
        unsafe {
            let inner = Neighborhood::new(center, &[(0, 0), (MIN, MIN)], ZERO).unwrap();
            let outer = Neighborhood::new(inner, &[(0, 0), (0, 0)], ZERO);
            assert_eq!(message(outer).1, too_large);
        }
    }
}
