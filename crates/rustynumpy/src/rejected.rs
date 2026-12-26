//! Programs that the compiler must refuse. `cargo +nightly test --doc` also compares the numbers
//! of the errors.
//!
//! # Memory
//!
//! A borrowed element, while the array changes:
//! ```compile_fail,E0502
//! # use rustynumpy as np;
//! let mut a = np::array([1.0, 2.0]);
//! let view = a.typed::<f64>().unwrap();
//! a.typed_mut::<f64>().unwrap()[0] = 2.0;
//! println!("{}", view[0]);
//! ```
//! A slice that outlives its array, though another one keeps the memory alive:
//! ```compile_fail,E0505
//! # use rustynumpy as np;
//! let a = np::array([1.0, 2.0]);
//! let mut b = a.clone();
//! let slice = a.typed::<f64>().unwrap().as_slice().unwrap();
//! drop(a);
//! b.typed_mut::<f64>().unwrap()[0] = 2.0;
//! println!("{slice:?}");
//! ```
//! A slice of an array that will not live long enough:
//! ```compile_fail,E0716
//! # use rustynumpy as np;
//! let slice = np::array([1.0, 2.0]).typed::<f64>().unwrap().as_slice().unwrap();
//! println!("{slice:?}");
//! ```
//! An array that outlives the slice it borrows:
//! ```compile_fail,E0597
//! # use rustynumpy as np;
//! let a = {
//!     let data = vec![1.0];
//!     np::asarray(&data)
//! };
//! println!("{:?}", a.shape());
//! ```
//! A part of such an array, which borrows the slice, too:
//! ```compile_fail,E0597
//! # use rustynumpy as np;
//! let last = {
//!     let data = vec![1.0, 2.0];
//!     np::asarray(&data).get(-1).unwrap()
//! };
//! println!("{last}");
//! ```
//! Reading elements that are borrowed for changes, by a view and a copy of that view:
//! ```compile_fail,E0502
//! # use rustynumpy as np;
//! let mut data = [0.0; 2];
//! let mut whole = np::ArrayViewMut::new(&mut data, 2).unwrap();
//! let view = whole.view().clone();
//! whole.assign([1.0, 2.0]).unwrap();
//! println!("{view}");
//! ```
//! The array, while a part is borrowed:
//! ```compile_fail,E0502
//! # use rustynumpy as np;
//! let mut a = np::array([1.0, 2.0]);
//! let mut part = a.slice_mut(0).unwrap();
//! let copy = a.clone();
//! part.assign(&copy).unwrap();
//! ```
//! Two mutable views of the same elements:
//! ```compile_fail,E0499
//! # use rustynumpy as np;
//! let mut a = np::zeros(3, ()).unwrap();
//! let mut first = a.slice_mut(..2).unwrap();
//! let last = a.slice_mut(1..).unwrap();
//! first += last;
//! ```
//! ```compile_fail,E0499
//! # use rustynumpy as np;
//! let mut data = [0.0; 2];
//! let mut whole = np::ArrayViewMut::new(&mut data, 2).unwrap();
//! let mut a = whole.view_mut();
//! let b = whole.view_mut();
//! a.assign(b.view()).unwrap();
//! ```
//! ```compile_fail,E0599
//! # use rustynumpy as np;
//! let mut data = [0.0; 2];
//! let whole = np::ArrayViewMut::new(&mut data, 2).unwrap();
//! let twice = whole.clone();
//! ```
//! A mutable element that outlives the borrow it was made by:
//! ```compile_fail,E0499
//! # use rustynumpy as np;
//! let mut a = np::array([1.0, 2.0]);
//! let mut view = a.typed_mut::<f64>().unwrap();
//! let first = view.iter_mut().next().unwrap();
//! let again = view.iter_mut().next().unwrap();
//! std::mem::swap(first, again);
//! ```
//! The output as an input (there is [`UFunc::update`](crate::UFunc::update) for this):
//! ```compile_fail,E0502
//! # use rustynumpy as np;
//! let mut a = np::array([1.0, 2.0]);
//! np::ufunc::ADD.call_into((&a, &a), &mut a, ()).unwrap();
//! ```
//! Booleans in a slice, which a function could give the value 2:
//! ```compile_fail,E0277
//! # use rustynumpy as np;
//! np::ArrayViewMut::new(&mut [true, false], 2).unwrap();
//! ```
//! An owner that belongs to a thread:
//! ```compile_fail,E0277
//! # use rustynumpy as np;
//! struct Data(std::rc::Rc<Vec<f64>>);
//! impl AsRef<[f64]> for Data {
//!     fn as_ref(&self) -> &[f64] {
//!         &self.0
//!     }
//! }
//! let a = np::Array::from_owner::<f64, _>(Data(Default::default()));
//! ```
//! An index that lies about the place of its element:
//! ```compile_fail,E0050
//! # use rustynumpy as np;
//! struct Anywhere;
//! impl<'a> np::IntoIndex<'a> for Anywhere {
//!     fn into_index(self) -> np::Index<'a> {
//!         np::s![0]
//!     }
//!     fn offset(&self, _: &[isize], _: &[isize]) -> Option<isize> {
//!         Some(1 << 40)
//!     }
//! }
//! ```
//! A type of elements that is none:
//! ```compile_fail,E0277
//! # use rustynumpy as np;
//! #[derive(Clone, Copy, Default, PartialEq, Debug)]
//! struct Pointer(usize);
//! impl np::Element for Pointer {}
//! ```
//!
//! # Mistakes that would have surprising results
//!
//! `true` as an index, or as an operand: what NumPy does with these is hardly ever meant.
//! ```compile_fail,E0277
//! # use rustynumpy as np;
//! np::array([1, 2]).get(true);
//! ```
//! ```compile_fail,E0277
//! # use rustynumpy as np;
//! np::array([1, 2]) + true;
//! ```
//! ```compile_fail,E0277
//! # use rustynumpy as np;
//! np::sum(true, ());
//! ```
//! A notation of slices that `cargo fmt` would change:
//! ```compile_fail
//! # use rustynumpy as np;
//! let (i, step) = (1, 2);
//! np::arange(9).unwrap().get(np::s![i::(step)]);
//! ```
//! An array as a condition:
//! ```compile_fail,E0308
//! # use rustynumpy as np;
//! let (a, b) = (np::array([1, 2]), np::array([1, 2]));
//! if a.equal(&b) {}
//! ```
//! The options of another function:
//! ```compile_fail,E0277
//! # use rustynumpy as np;
//! np::sort(np::array([1, 2]), np::Reduce::new().keepdims(true));
//! ```
//! Changes of something that is only borrowed:
//! ```compile_fail,E0596
//! # use rustynumpy as np;
//! let a = np::array([1, 2]);
//! a.set(0, 5);
//! ```
//! ```compile_fail,E0599
//! # use rustynumpy as np;
//! let a = np::array([1, 2]);
//! let mut part = a.get(1..).unwrap();
//! part.set(0, 5);
//! ```
//!
//! # And these must be accepted
//!
//! ```
//! # use rustynumpy as np;
//! # use rustynumpy::prelude::*;
//! fn shorter<'a>(array: &'a Array) -> &'a ArrayView<'a> {
//!     array
//! }
//! fn shorter_mut<'a>(view: ArrayViewMut<'static>) -> ArrayViewMut<'a> {
//!     view
//! }
//! fn longest<'a>(a: &ArrayView<'a>, b: &ArrayView<'a>) -> ArrayView<'a> {
//!     if a.size() >= b.size() { a.clone() } else { b.clone() }
//! }
//! let data = [1.0, 2.0];
//! let owned = np::array([3.0]);
//! let longest = longest(&owned, &np::asarray(&data));
//! assert_eq!(longest, data);
//!
//! // The parts of a borrowed slice live as long as the slice, not as long as the view.
//! fn halves(data: &mut [f64]) -> [&mut f64; 2] {
//!     let len = data.len();
//!     let (a, b) = ArrayViewMut::new(data, len).unwrap().split_at(1, 0).unwrap();
//!     [a, b].map(|part| part.into_typed().unwrap().into_iter().next().unwrap())
//! }
//! let mut data = [1.0, 2.0];
//! let [a, b] = halves(&mut data);
//! std::mem::swap(a, b);
//! assert_eq!(data, [2.0, 1.0]);
//!
//! // A view that is not used anymore does not borrow anything, though it is dropped later.
//! // This would stop working if `ArrayView` or `ArrayViewMut` implemented `Drop`.
//! let mut data = vec![1.0];
//! let view = np::asarray(&data);
//! data.push(view.size() as f64);
//! let view = ArrayViewMut::new(&mut data, 2).unwrap();
//! data.push(3.0);
//!
//! fn threads<T: Send + Sync>() {}
//! threads::<(Array, ArrayView<'_>, ArrayViewMut<'_>)>();
//! threads::<(np::TypedView<'_, f64>, np::TypedViewMut<'_, f64>, np::DType, np::Error)>();
//! ```
